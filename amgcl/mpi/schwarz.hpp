#ifndef AMGCL_MPI_SCHWARZ_HPP
#define AMGCL_MPI_SCHWARZ_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/relaxation/ilu0.hpp>

namespace amgcl { namespace mpi {

/// One-layer additive or restricted additive Schwarz with local ILU(0).
/// The restricted variant is generally nonsymmetric. Use GMRES or BiCGStab.
template<class Backend>
class schwarz {
    public:
        using backend_type = Backend;
        using backend_params = typename Backend::params;
        using value_type = typename Backend::value_type;
        using matrix = distributed_matrix<Backend>;
        using local_solver = amgcl::relaxation::ilu0<Backend>;
        using local_matrix = backend::crs<value_type>;
        static_assert(std::is_floating_point<value_type>::value &&
                std::is_same<Backend,backend::builtin<value_type,
                    typename Backend::col_type,typename Backend::ptr_type>>::value,
                "MPI Schwarz requires a real scalar builtin backend");

        struct params {
            bool overlap = true;
            bool restricted = true;
            // Fraction of the strongest off-diagonal in each owned row.
            double strength = 0;
            typename local_solver::params local;

            params() = default;
#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, overlap),
                  AMGCL_PARAMS_IMPORT_VALUE(p, restricted),
                  AMGCL_PARAMS_IMPORT_VALUE(p, strength),
                  AMGCL_PARAMS_IMPORT_CHILD(p, local)
            {
                check_params(p, {"overlap","restricted","strength","local"});
            }
            void get(boost::property_tree::ptree &p, const std::string &path = "") const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, overlap);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, restricted);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, strength);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, local);
            }
#endif
        };

        template<class Matrix>
        schwarz(communicator comm, const Matrix &M, const params &prm=params(),
                const backend_params &bprm=backend_params())
            : schwarz(comm,std::make_shared<matrix>(comm,M,backend::rows(M)),prm,bprm)
        {}

        schwarz(communicator comm, std::shared_ptr<matrix> M, const params &prm=params(),
                const backend_params &bprm=backend_params())
            : A(M), restricted(prm.restricted)
        {
            comm.check(A && A->local() && A->remote() && A->loc_rows()==A->loc_cols() &&
                    prm.strength>=0 && prm.strength<=1,
                    "Schwarz needs a square host matrix and strength in [0,1]");
            const int count = comm.reduce(MPI_SUM,int(restricted));
            precondition(count==0 || count==comm.size,"inconsistent Schwarz restriction");
            n=A->loc_rows();
            const ptrdiff_t beg=A->loc_col_shift();
            const auto &L=*A->local();
            const auto &R=*A->remote();
            std::vector<ptrdiff_t> selected;
            if (prm.overlap) {
                for (ptrdiff_t i=0;i<n;++i) {
                    if (R.ptr[i]==R.ptr[i+1]) continue;
                    value_type strongest=0;
                    if (prm.strength>0) {
                        for (auto j=L.ptr[i];j<L.ptr[i+1];++j)
                            if (L.col[j]!=i) strongest=(std::max)(strongest,std::abs(L.val[j]));
                        for (auto j=R.ptr[i];j<R.ptr[i+1];++j)
                            strongest=(std::max)(strongest,std::abs(R.val[j]));
                    }
                    for (auto j=R.ptr[i];j<R.ptr[i+1];++j)
                        if (R.val[j]!=0 && std::abs(R.val[j])>=prm.strength*strongest)
                            selected.push_back(R.col[j]);
                }
            }

            // Build the smaller interface before importing rows. Reuse this
            // pattern for all subsequent right-hand sides and corrections.
            halo=std::make_shared<comm_pattern<Backend>>(comm,A->col_partition(),
                    selected.size(),selected.data());
            const auto &ghost=halo->remote_columns();
            const auto &send=halo->send;
            const ptrdiff_t m=ghost.size(), total=n+m;
            left=std::lower_bound(ghost.begin(),ghost.end(),beg)-ghost.begin();
            const auto max_count=(std::numeric_limits<int>::max)();
            bool fits=total<=(std::numeric_limits<typename Backend::col_type>::max)();
            for (size_t k=0;k<send.nbr.size();++k) {
                ptrdiff_t nnz=0;
                for (auto j=send.ptr[k];j<send.ptr[k+1];++j) {
                    auto i=send.col[j];
                    nnz+=L.ptr[i+1]-L.ptr[i]+R.ptr[i+1]-R.ptr[i];
                }
                fits= fits && nnz<=max_count;
            }
            comm.check(fits && m<=max_count,"Schwarz interface exceeds index limits");
            const auto rows=remote_rows(*halo,*A);
            // Preserve global order. The extended operator is the principal
            // submatrix on selected ghosts and owned degrees of freedom.
            auto index=[&](ptrdiff_t g) -> ptrdiff_t {
                if (g>=beg && g<beg+n) return left+(g-beg);
                auto it=std::lower_bound(ghost.begin(),ghost.end(),g);
                if (it==ghost.end() || *it!=g) return -1;
                return it-ghost.begin()+(g<beg ? 0 : n);
            };

            // Every owned-to-owned entry survives. Count only the two
            // interface blocks before allocating the final CSR once.
            size_t entries=L.ptr[n];
            if (m) {
                for (auto j=R.ptr[0];j<R.ptr[n];++j)
                    entries+=index(R.col[j])>=0;
                for (auto j=rows->ptr[0];j<rows->ptr[m];++j)
                    entries+=index(rows->col[j])>=0;
            }
            comm.check(entries<=size_t((std::numeric_limits<typename Backend::ptr_type>::max)()) &&
                    entries<=size_t((std::numeric_limits<ptrdiff_t>::max)()),
                    "Schwarz local matrix exceeds pointer limits");
            local=std::make_shared<local_matrix>();
            local->set_size(total,total);
            local->set_nonzeros(entries);
            ptrdiff_t pos=0;
            local->ptr[0]=0;
            auto add=[&](ptrdiff_t j, value_type a) {
                if (j<0) return;
                local->col[pos]=j;
                local->val[pos++]=a;
            };
            for (ptrdiff_t i=0;i<total;++i) {
                if (i>=left && i<left+n) {
                    const ptrdiff_t row=i-left;
                    for (auto j=L.ptr[row];j<L.ptr[row+1];++j) add(left+L.col[j],L.val[j]);
                    for (auto j=R.ptr[row];j<R.ptr[row+1];++j) add(index(R.col[j]),R.val[j]);
                } else {
                    const auto row=i<left ? i : i-n;
                    for (auto j=rows->ptr[row];j<rows->ptr[row+1];++j)
                        add(index(rows->col[j]),rows->val[j]);
                }
                local->ptr[i+1]=pos;
            }
            backend::sort_rows(*local);
            if (total) {
                try {
                    inverse=std::make_shared<local_solver>(*local,prm.local,bprm);
                } catch (const std::runtime_error&) {
                    // Report factorization failures on every rank.
                }
            }
            comm.check(!total || inverse,"Schwarz ILU(0) setup failed");
            outgoing.resize(send.count());
            incoming.resize(m);
            rhs.resize(total);
            correction.resize(total);
            A->move_to_backend(bprm);
        }

        template<class Vec1, class Vec2>
        void apply(const Vec1 &f, Vec2 &&x) const {
            const auto &send=halo->send.col;
            for (size_t i=0;i<send.size();++i) outgoing[i]=f[send[i]];
            halo->exchange(outgoing.data(),incoming.data());
            for (ptrdiff_t i=0;i<n;++i) rhs[left+i]=f[i];
            for (ptrdiff_t i=0;i<ptrdiff_t(incoming.size());++i)
                rhs[i<left ? i : i+n]=incoming[i];
            if (inverse) inverse->apply(*local,rhs,correction);
            for (ptrdiff_t i=0;i<n;++i) x[i]=correction[left+i];
            if (!restricted) {
                for (ptrdiff_t i=0;i<ptrdiff_t(incoming.size());++i)
                    incoming[i]=correction[i<left ? i : i+n];
                halo->reverse_exchange(incoming.data(),outgoing.data());
                for (size_t i=0;i<send.size();++i) x[send[i]]+=outgoing[i];
            }
        }

        const matrix& system_matrix() const { return *A; }
        std::shared_ptr<matrix> system_matrix_ptr() const { return A; }
        size_t ghost_rows() const { return incoming.size(); }

    private:
        std::shared_ptr<matrix> A;
        bool restricted;
        ptrdiff_t n, left;
        std::shared_ptr<comm_pattern<Backend>> halo;
        std::shared_ptr<local_matrix> local;
        std::shared_ptr<local_solver> inverse;
        mutable std::vector<value_type> outgoing,incoming,rhs,correction;
};

}} // namespace amgcl::mpi
#endif
