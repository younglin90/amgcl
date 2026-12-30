#ifndef AMGCL_MPI_DISTRIBUTED_MATRIX_HPP
#define AMGCL_MPI_DISTRIBUTED_MATRIX_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include <vector>
#include <limits>
#include <algorithm>

#include <memory>
#include <random>

#include <mpi.h>
#if defined(AMGCL_GPU_AWARE_MPI) && defined(__CUDACC__) && defined(OPEN_MPI)
#  include <mpi-ext.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/relaxation/detail/l1_diagonal.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/detail/column_index.hpp>
#ifdef AMGCL_MPI_SHARED_HALO
#  include <amgcl/mpi/detail/shared_halo.hpp>
#endif

/**
 * \file   amgcl/mpi/distributed_matrix.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Distributed matrix implementation.
 */

namespace amgcl {
namespace mpi {

namespace detail {

/// Persistent requests for the exchange of the ghost values.
/**
 * The requests are bound to the buffers of the owner, so a copy starts empty.
 */
struct persistent_requests {
    std::vector<MPI_Request> req;
    bool ready = false;
#ifdef AMGCL_MPI_NEIGHBOR_HALO
    MPI_Comm graph = MPI_COMM_NULL;
    MPI_Request exchange = MPI_REQUEST_NULL;
    std::vector<int> sc,sd,rc,rd;
    void *source=nullptr,*target=nullptr;
    MPI_Datatype data_type=MPI_DATATYPE_NULL;
    template<class Pattern>
    static void offsets(const Pattern &p,std::vector<int> &counts,std::vector<int> &starts) {
        for(size_t i=0;i<p.nbr.size();++i) {
            counts.push_back(static_cast<int>(p.ptr[i+1]-p.ptr[i]));
            starts.push_back(static_cast<int>(p.ptr[i]));
        }
    }
#endif

    persistent_requests() {}
    persistent_requests(const persistent_requests&) {}
    persistent_requests& operator=(const persistent_requests&) { return *this; }

    ~persistent_requests() {
        // The matrices may outlive the MPI environment.
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            for(MPI_Request &r : req) MPI_Request_free(&r);
#ifdef AMGCL_MPI_NEIGHBOR_HALO
            if (graph!=MPI_COMM_NULL) MPI_Comm_free(&graph);
#endif
        }
    }

    void start() {
#ifdef AMGCL_MPI_NEIGHBOR_HALO
        if (graph!=MPI_COMM_NULL) {
            MPI_Ineighbor_alltoallv(source,sc.data(),sd.data(),data_type,
                    target,rc.data(),rd.data(),data_type,graph,&exchange);
            return;
        }
#endif
        if (!req.empty())
            MPI_Startall(static_cast<int>(req.size()), req.data());
    }

    void wait() {
#ifdef AMGCL_MPI_NEIGHBOR_HALO
        if (graph!=MPI_COMM_NULL) { MPI_Wait(&exchange,MPI_STATUS_IGNORE); return; }
#endif
        if (!req.empty())
            MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
    }
};

/// Halo buffers in the host memory.
/**
 * The values are gathered to the host memory before they are sent, and are
 * copied to the backend after they are received.
 */
template <class Vector, class rhs_type, class Enable = void>
struct halo_buffers {
    template <class Backend, class Params>
    void init(size_t, size_t, const Params&) {}

    template <class Gather, class X>
    void pack(const Gather &gather, const X &x, std::vector<rhs_type> &val) {
        gather(x, val);
    }

    void unpack(const std::vector<rhs_type> &val, Vector &x) {
        backend::copy(val, x);
    }

    rhs_type* send_ptr(std::vector<rhs_type> &val) { return val.data(); }
    rhs_type* recv_ptr(std::vector<rhs_type> &val, Vector&) { return val.data(); }
};

#ifdef AMGCL_MPI_DIRECT_HOST_HALO
// Host vectors have a stable contiguous allocation. Bind the persistent
// receives to the ghost vector itself, avoiding an unpack and an OpenMP
// region on every distributed matrix-vector product.
template<class T>
struct halo_buffers<backend::numa_vector<T>, T, void> {
    template<class Backend, class Params>
    void init(size_t, size_t, const Params&) {}

    template<class Gather, class X>
    void pack(const Gather &gather, const X &x, std::vector<T> &val) {
        gather(x, val);
    }

    void unpack(const std::vector<T>&, backend::numa_vector<T>&) {}
    T* send_ptr(std::vector<T> &val) { return val.data(); }
    T* recv_ptr(std::vector<T>&, backend::numa_vector<T> &x) { return x.data(); }
};
#endif

#ifdef AMGCL_GPU_AWARE_MPI
// An explicit device-aware build can run with a CUDA-disabled Open MPI.
// Never present an inaccessible device address to MPI_Startall.
inline bool direct_halo_supported() {
#if defined(__CUDACC__) && defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    return MPIX_Query_cuda_support()!=0;
#else
    return true; // User-supplied GPU-aware MPI on other implementations.
#endif
}

/// Halo buffers in the device memory, needs a GPU-aware MPI library.
template <class Vector, class rhs_type>
struct halo_buffers<Vector, rhs_type,
    typename std::enable_if<backend::device_pointer<Vector>::value>::type
    >
{
    std::shared_ptr<Vector> buf;

    template <class Backend, class Params>
    void init(size_t send_size, size_t /*recv_size*/, const Params &prm) {
        if (direct_halo_supported()) buf = Backend::create_vector(send_size, prm);
    }

    template <class Gather, class X>
    void pack(const Gather &gather, const X &x, std::vector<rhs_type> &val) {
        if (buf) gather(x, *buf);
        else gather(x, val);
    }

    void unpack(const std::vector<rhs_type> &val, Vector &x) {
        if (!buf) backend::copy(val,x);
    }

    rhs_type* send_ptr(std::vector<rhs_type> &val) {
        if (!buf) return val.data();
        return reinterpret_cast<rhs_type*>(backend::device_pointer<Vector>::get(*buf));
    }

    rhs_type* recv_ptr(std::vector<rhs_type> &val, Vector &x) {
        if (!buf) return val.data();
        return reinterpret_cast<rhs_type*>(backend::device_pointer<Vector>::get(x));
    }
};
#endif

/// Adds the contribution of the ghost values: y += alpha * A_rem * x_rem.
template <class Matrix, class Enable = void>
struct remote_product {
    void init(const Matrix&) {}

    template <class Alpha, class VecX, class VecY>
    void operator()(Alpha alpha, const Matrix &A, const VecX &x, VecY &y) const {
        backend::spmv(alpha, A, x, math::identity<Alpha>(), y);
    }
};

/// Skips the empty rows of the remote part.
/**
 * Only the rows next to the domain boundary have remote columns, so a regular
 * matrix-vector product would mostly go over the empty rows.
 */
template <class Matrix>
struct remote_product<Matrix,
    typename std::enable_if<backend::detail::provides_rows<Matrix>::value>::type
    >
{
    typedef typename backend::value_type<Matrix>::type value_type;

    // Stays empty when most of the rows are not.
    std::vector<ptrdiff_t> rows;

    void init(const Matrix &A) {
        const ptrdiff_t n = backend::rows(A);

        ptrdiff_t m = 0;
        for(ptrdiff_t i = 0; i < n; ++i)
            if (backend::row_nonzeros(A, i)) ++m;

        rows.clear();
        if (2 * m > n) return;

        rows.reserve(m);
        for(ptrdiff_t i = 0; i < n; ++i)
            if (backend::row_nonzeros(A, i)) rows.push_back(i);
    }

    template <class Alpha, class VecX, class VecY>
    void operator()(Alpha alpha, const Matrix &A, const VecX &x, VecY &y) const {
        if (rows.empty())
            backend::spmv(alpha, A, x, math::identity<Alpha>(), y);
        else
            apply(alpha, A, x, y, same_block_size<VecX, VecY>());
    }

    private:
        template <class VecX, class VecY>
        struct same_block_size : std::integral_constant<bool,
            math::static_rows<value_type>::value == math::static_rows<typename backend::value_type<VecX>::type>::value &&
            math::static_rows<value_type>::value == math::static_rows<typename backend::value_type<VecY>::type>::value
            > {};

        template <class Alpha, class VecX, class VecY>
        void apply(Alpha alpha, const Matrix &A, const VecX &x, VecY &y, std::true_type) const {
            typedef typename backend::value_type<VecY>::type V;
            const ptrdiff_t m = rows.size();

#pragma omp parallel for
            for(ptrdiff_t k = 0; k < m; ++k) {
                const ptrdiff_t i = rows[k];

                V sum = math::zero<V>();
                for(auto a = backend::row_begin(A, i); a; ++a)
                    sum += a.value() * x[a.col()];
                y[i] += alpha * sum;
            }
        }

        // Mixed scalar and block types.
        template <class Alpha, class VecX, class VecY>
        void apply(Alpha alpha, const Matrix &A, const VecX &x, VecY &y, std::false_type) const {
            auto &&X = backend::reinterpret_as_rhs<value_type>(x);
            auto &&Y = backend::reinterpret_as_rhs<value_type>(y);
            apply(alpha, A, X, Y, std::true_type());
        }
};

} // namespace detail

/// Beginning of the range of rows or columns that belongs to each process.
/**
 * Has comm.size + 1 elements, the last one is the global size. Never changes, so
 * is shared between the matrices.
 */
typedef std::shared_ptr< const std::vector<ptrdiff_t> > partition_ptr;

/// Gathers the partition from the number of the local elements.
inline partition_ptr make_partition(communicator comm, ptrdiff_t n) {
    return std::make_shared< const std::vector<ptrdiff_t> >(comm.exclusive_sum(n));
}

template <class Backend>
class comm_pattern {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename backend::rhs_of<Backend>::type rhs_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename Backend::matrix matrix;
        typedef typename Backend::vector vector;
        typedef typename Backend::params backend_params;

        struct {
            std::vector<ptrdiff_t> nbr;
            std::vector<ptrdiff_t> ptr;
            std::vector<ptrdiff_t> col;

            size_t count() const {
                return col.size();
            }

            mutable std::vector<rhs_type>    val;
            mutable std::vector<MPI_Request> req;
        } send;

        struct {
            std::vector<ptrdiff_t> nbr;
            std::vector<ptrdiff_t> ptr;

            size_t count() const {
                return val.size();
            }

            mutable std::vector<rhs_type>    val;
            mutable std::vector<MPI_Request> req;
        } recv;

        std::shared_ptr<vector> x_rem;

        comm_pattern(
                communicator comm,
                ptrdiff_t n_loc_cols,
                size_t n_rem_cols, const ptrdiff_t *p_rem_cols
                ) : comm_pattern(comm, make_partition(comm, n_loc_cols), n_rem_cols, p_rem_cols)
        {}

        /// Use the known partition of the columns.
        /**
         * When total is set, it is replaced with its sum over the processes.
         * This does not need any extra messages.
         */
        comm_pattern(
                communicator comm, partition_ptr columns,
                size_t n_rem_cols, const ptrdiff_t *p_rem_cols,
                ptrdiff_t *total = nullptr
                ) : comm(comm), col_part(columns)
        {
            AMGCL_TIC("communication pattern");
            init_columns(n_rem_cols, p_rem_cols);

            const std::vector<ptrdiff_t> &rem_cols = idx->columns();

            {
                // How many values we need from each process, and the total.
                std::vector<ptrdiff_t> rcounts(2 * comm.size, 0);
                std::vector<ptrdiff_t> scounts(2 * comm.size);

                for(size_t i = 0; i < recv.nbr.size(); ++i)
                    rcounts[2 * recv.nbr[i]] = recv.ptr[i+1] - recv.ptr[i];

                if (total)
                    for(int d = 0; d < comm.size; ++d) rcounts[2 * d + 1] = *total;

                MPI_Alltoall(
                        rcounts.data(), 2, datatype<ptrdiff_t>(),
                        scounts.data(), 2, datatype<ptrdiff_t>(), comm);

                if (total) *total = 0;

                send.ptr.push_back(0);
                for(int d = 0; d < comm.size; ++d) {
                    if (total) *total += scounts[2 * d + 1];
                    if (scounts[2 * d]) {
                        send.nbr.push_back(d);
                        send.ptr.push_back(send.ptr.back() + scounts[2 * d]);
                    }
                }
                send.col.resize(send.ptr.back());
                init_send();
            }

            // What columns do you need from me?
            for(size_t i = 0; i < send.nbr.size(); ++i)
                MPI_Irecv(&send.col[send.ptr[i]], send.ptr[i+1] - send.ptr[i],
                        datatype<ptrdiff_t>(), send.nbr[i], tag_exc_cols, comm, &send.req[i]);

            // Here is what I need from you:
            for(size_t i = 0; i < recv.nbr.size(); ++i)
                MPI_Isend(const_cast<ptrdiff_t*>(&rem_cols[recv.ptr[i]]), recv.ptr[i+1] - recv.ptr[i],
                        datatype<ptrdiff_t>(), recv.nbr[i], tag_exc_cols, comm, &recv.req[i]);

            AMGCL_TIC("MPI Wait");
            MPI_Waitall(recv.req.size(), recv.req.data(), MPI_STATUSES_IGNORE);
            MPI_Waitall(send.req.size(), send.req.data(), MPI_STATUSES_IGNORE);
            AMGCL_TOC("MPI Wait");

            // Shift columns to send to local numbering:
            for(ptrdiff_t &c : send.col) c -= loc_beg;

            AMGCL_TOC("communication pattern");
        }

        /// Use the known partition of the columns, and the known list of the local columns to send.
        /**
         * Does not communicate. The columns for the process send_nbr[i] are in
         * send_col[send_ptr[i]:send_ptr[i+1]], sorted and without duplicates,
         * and have to match what that process expects.
         */
        comm_pattern(
                communicator comm, partition_ptr columns,
                size_t n_rem_cols, const ptrdiff_t *p_rem_cols,
                std::vector<ptrdiff_t> send_nbr,
                std::vector<ptrdiff_t> send_ptr,
                std::vector<ptrdiff_t> send_col
                ) : comm(comm), col_part(columns)
        {
            init_columns(n_rem_cols, p_rem_cols);

            send.nbr = std::move(send_nbr);
            send.ptr = std::move(send_ptr);
            send.col = std::move(send_col);
            init_send();
        }

        template <class OtherBackend>
        comm_pattern(const comm_pattern<OtherBackend> &C) :
            comm(C.comm),
            idx(C.idx),
            col_part(C.col_part),
            loc_beg(C.loc_beg),
            loc_cols(C.loc_cols),
            glob_cols(C.glob_cols)
        {
            send.nbr = C.send.nbr;
            send.ptr = C.send.ptr;
            send.col = C.send.col;
            send.val.resize(C.send.val.size());
            send.req.resize(C.send.req.size());

            recv.nbr = C.recv.nbr;
            recv.ptr = C.recv.ptr;
            recv.val.resize(C.recv.val.size());
            recv.req.resize(C.recv.req.size());
        }

        void move_to_backend(const backend_params &bprm = backend_params()) {
            if (!x_rem) {
                x_rem  = Backend::create_vector(recv.count(), bprm);
            }

            if (!gather) {
                gather = std::make_shared<Gather>(loc_cols, send.col, bprm);
                halo.template init<Backend>(send.count(), recv.count(), bprm);
            }
        }

#ifdef AMGCL_MPI_SHARED_HALO
        /// Collective, once after move_to_backend() and before starting exchanges.
        void enable_shared_halo(int limit=0,
                size_t byte_limit=(std::numeric_limits<size_t>::max)()) const {
            static_assert(shared_supported, "shared halos require built-in real scalar vectors");
            communicator c = comm;
            const int min_limit = c.reduce(MPI_MIN, limit);
            c.check(x_rem && !shared && limit>=0 && min_limit==limit,
                    "shared halo requires backend storage, a fresh pattern and consistent group limit");
            shared = std::make_shared<shared_type>(c, send, recv, limit, byte_limit);
        }

        size_t shared_send_count() const {
            return shared ? shared->shared_sends() : 0;
        }
#endif

        /// Position (in recv.nbr) of the process that owns the remote column.
        int domain(ptrdiff_t col) const {
            return neighbor(idx->at(col));
        }

        /// Position of the remote column among the received values.
        int local_index(ptrdiff_t col) const {
            return static_cast<int>(idx->at(col));
        }

        std::tuple<int, int> remote_info(ptrdiff_t col) const {
            const int i = local_index(col);
            return std::make_tuple(neighbor(i), i);
        }

        /// Global numbers of the remote columns in the order those are received.
        const std::vector<ptrdiff_t>& remote_columns() const {
            return idx->columns();
        }

        size_t renumber(size_t n, ptrdiff_t *col) const {
            for(size_t i = 0; i < n; ++i)
                col[i] = idx->at(col[i]);
            return recv.count();
        }

        bool needs_remote() const {
            return !recv.val.empty();
        }

#if defined(AMGCL_GPU_AWARE_MPI) && defined(AMGCL_CUDA_ASYNC_HALO)
        template<class G, class H, class X>
        static auto defer(G &g, H &h, const X &x, int)
            -> decltype(g.start_pack(x,*h.buf),bool()) {
            if (!h.buf) return false;
            g.start_pack(x,*h.buf);
            return true;
        }
        template<class G, class H, class X>
        static bool defer(G&, H&, const X&, long) { return false; }
        template<class G> static auto complete(G &g,int) -> decltype(g.finish_pack()) {
            g.finish_pack();
        }
        template<class G> static void complete(G&,long) {}
        mutable bool deferred = false;
#endif

        template <class Vector>
        void start_exchange(const Vector &x) const {
#ifdef AMGCL_MPI_SHARED_HALO
            if (shared) return shared->start(x);
#endif
            if (!requests.ready) init_requests();

#if defined(AMGCL_GPU_AWARE_MPI) && defined(AMGCL_CUDA_ASYNC_HALO)
            deferred = (!send.val.empty() || !recv.val.empty()) && defer(*gather,halo,x,0);
            if (deferred) return;
#endif
            // The data has to be ready before the sends are started.
            if (!send.val.empty()) halo.pack(*gather, x, send.val);

            requests.start();
        }

        void finish_exchange() const {
#ifdef AMGCL_MPI_SHARED_HALO
            if (shared) {
                AMGCL_TIC("MPI Wait");
                shared->finish(*x_rem);
                AMGCL_TOC("MPI Wait");
                return;
            }
#endif
            AMGCL_TIC("MPI Wait");
#if defined(AMGCL_GPU_AWARE_MPI) && defined(AMGCL_CUDA_ASYNC_HALO)
            if (deferred) {
                complete(*gather,0);
                requests.start();
                deferred = false;
            }
#endif
            requests.wait();
            AMGCL_TOC("MPI Wait");

            if (!recv.val.empty())
                halo.unpack(recv.val, *x_rem);
        }

        template <typename T>
        void exchange(const T *send_val, T *recv_val) const {
            for(size_t i = 0; i < recv.nbr.size(); ++i)
                MPI_Irecv(&recv_val[recv.ptr[i]], recv.ptr[i+1] - recv.ptr[i],
                        datatype<T>(), recv.nbr[i], tag_exc_vals, comm, &recv.req[i]);

            for(size_t i = 0; i < send.nbr.size(); ++i)
                MPI_Isend(const_cast<T*>(&send_val[send.ptr[i]]), send.ptr[i+1] - send.ptr[i],
                        datatype<T>(), send.nbr[i], tag_exc_vals, comm, &send.req[i]);

            AMGCL_TIC("MPI Wait");
            MPI_Waitall(recv.req.size(), recv.req.data(), MPI_STATUSES_IGNORE);
            MPI_Waitall(send.req.size(), send.req.data(), MPI_STATUSES_IGNORE);
            AMGCL_TOC("MPI Wait");
        }

        /// Exchange in the opposite direction: ghosts are sent to their owners.
        /**
         * Receives send.count() values corresponding to send.col.
         */
        template <typename T>
        void reverse_exchange(const T *ghost_val, T *owner_val) const {
            for(size_t i = 0; i < send.nbr.size(); ++i)
                MPI_Irecv(&owner_val[send.ptr[i]], send.ptr[i+1] - send.ptr[i],
                        datatype<T>(), send.nbr[i], tag_exc_vals, comm, &send.req[i]);

            for(size_t i = 0; i < recv.nbr.size(); ++i)
                MPI_Isend(const_cast<T*>(&ghost_val[recv.ptr[i]]), recv.ptr[i+1] - recv.ptr[i],
                        datatype<T>(), recv.nbr[i], tag_exc_vals, comm, &recv.req[i]);

            AMGCL_TIC("MPI Wait");
            MPI_Waitall(send.req.size(), send.req.data(), MPI_STATUSES_IGNORE);
            MPI_Waitall(recv.req.size(), recv.req.data(), MPI_STATUSES_IGNORE);
            AMGCL_TOC("MPI Wait");
        }

        communicator mpi_comm() const {
            return comm;
        }

        ptrdiff_t loc_col_shift() const {
            return loc_beg;
        }

        ptrdiff_t glob_col_count() const {
            return glob_cols;
        }

        /// Beginning of the column range of each process.
        partition_ptr col_partition() const {
            return col_part;
        }

    private:
#ifdef AMGCL_MPI_SHARED_HALO
        static constexpr bool shared_supported = std::is_floating_point<rhs_type>::value &&
            std::is_same<vector, backend::numa_vector<rhs_type>>::value;
        using shared_type = typename std::conditional<shared_supported,
              detail::shared_halo<rhs_type>, detail::no_shared_halo>::type;
        mutable std::shared_ptr<shared_type> shared;
#endif
        typedef typename Backend::gather Gather;

        static const int tag_set_comm = 1001;
        static const int tag_exc_cols = 1002;
        static const int tag_exc_vals = 1003;

        communicator comm;

        // The index does not change, and is shared between the copies.
        std::shared_ptr<const detail::column_index> idx;
        partition_ptr col_part;
        std::shared_ptr<Gather> gather;
        ptrdiff_t loc_beg, loc_cols, glob_cols;

        // Renumbers the remote columns, and finds who owns those.
        void init_columns(size_t n, const ptrdiff_t *col) {
            const std::vector<ptrdiff_t> &domain = *col_part;

            loc_beg   = domain[comm.rank];
            loc_cols  = domain[comm.rank + 1] - loc_beg;
            glob_cols = domain.back();

            auto index = std::make_shared<detail::column_index>();
            index->insert(n, col);
            index->finalize();
            idx = index;

            const std::vector<ptrdiff_t> &rem_cols = idx->columns();

            const ptrdiff_t m = rem_cols.size();
            recv.ptr.push_back(0);
            for(ptrdiff_t i = 0, d = 0; i < m; recv.ptr.push_back(i)) {
                while(rem_cols[i] >= domain[d + 1]) ++d;
                recv.nbr.push_back(d);
                while(i < m && rem_cols[i] < domain[d + 1]) ++i;
            }

            recv.val.resize(m);
            recv.req.resize(recv.nbr.size());
        }

        void init_send() {
            send.val.resize(send.col.size());
            send.req.resize(send.nbr.size());
        }

        int neighbor(ptrdiff_t i) const {
            return static_cast<int>(
                    std::upper_bound(recv.ptr.begin(), recv.ptr.end(), i) - recv.ptr.begin() - 1);
        }

        mutable detail::halo_buffers<vector, rhs_type> halo;
        mutable detail::persistent_requests requests;

        void post_chunks(bool sending,rhs_type *buf,ptrdiff_t beg,ptrdiff_t end,int rank) const {
            while(beg<end) {
                const int n=static_cast<int>((std::min)(end-beg,ptrdiff_t((std::numeric_limits<int>::max)())));
                MPI_Request r;
                if(sending) MPI_Send_init(buf+beg,n,datatype<rhs_type>(),rank,tag_exc_vals,comm,&r);
                else MPI_Recv_init(buf+beg,n,datatype<rhs_type>(),rank,tag_exc_vals,comm,&r);
                requests.req.push_back(r);
                beg+=n;
            }
        }

        void init_requests() const {
            rhs_type *recv_ptr = recv.val.empty() ? nullptr : halo.recv_ptr(recv.val, *x_rem);
            rhs_type *send_ptr = send.val.empty() ? nullptr : halo.send_ptr(send.val);

#ifdef AMGCL_MPI_NEIGHBOR_HALO
            // Collective first use, including ranks without neighbors.
            const auto limit=(std::numeric_limits<int>::max)();
            if (comm.reduce(MPI_MIN,int(send.ptr.back()<=limit && recv.ptr.back()<=limit))) {
                std::vector<int> from(recv.nbr.begin(),recv.nbr.end()), to(send.nbr.begin(),send.nbr.end());
                MPI_Dist_graph_create_adjacent(comm,from.size(),from.data(),MPI_UNWEIGHTED,
                        to.size(),to.data(),MPI_UNWEIGHTED,MPI_INFO_NULL,0,&requests.graph);
                requests.offsets(send,requests.sc,requests.sd);
                requests.offsets(recv,requests.rc,requests.rd);
                requests.source=send_ptr;
                requests.target=recv_ptr;
                requests.data_type=datatype<rhs_type>();
                requests.ready=true;
                return;
            }
#endif
            requests.req.reserve(recv.nbr.size() + send.nbr.size());
            // MPI-3 has signed int counts. Chunks use the same tag, so MPI
            // ordering preserves the layout on each peer.
            for(size_t i=0;i<recv.nbr.size();++i)
                post_chunks(false,recv_ptr,recv.ptr[i],recv.ptr[i+1],recv.nbr[i]);
            for(size_t i=0;i<send.nbr.size();++i)
                post_chunks(true,send_ptr,send.ptr[i],send.ptr[i+1],send.nbr[i]);

            requests.ready = true;
        }

        template <class B>
        friend class comm_pattern;
};

template <class Backend>
class distributed_matrix {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename backend::rhs_of<Backend>::type rhs_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename Backend::params backend_params;
        typedef typename Backend::matrix matrix;
        typedef comm_pattern<Backend> CommPattern;
        typedef backend::crs<value_type> build_matrix;

        distributed_matrix(
                communicator comm,
                std::shared_ptr<build_matrix> a_loc,
                std::shared_ptr<build_matrix> a_rem,
                std::shared_ptr<CommPattern>  c = std::shared_ptr<CommPattern>()
                )
            : a_loc(a_loc), a_rem(a_rem)
        {
            n_loc_rows     = a_loc->nrows;
            n_loc_cols     = a_loc->ncols;
            n_loc_nonzeros = a_loc->nnz + a_rem->nnz;

            partition_ptr cols;
            gather_sizes(comm, cols);

            C = c ? c : std::make_shared<CommPattern>(comm, cols, a_rem->nnz, a_rem->col);

            a_rem->ncols = C->recv.count();
            n_glob_cols  = C->glob_col_count();
        }

        /// Use the known partitions of the rows and the columns.
        /**
         * Needs a single collective operation.
         */
        distributed_matrix(
                communicator comm, partition_ptr rows, partition_ptr cols,
                std::shared_ptr<build_matrix> a_loc,
                std::shared_ptr<build_matrix> a_rem
                )
            : a_loc(a_loc), a_rem(a_rem), row_part(rows)
        {
            n_loc_rows      = a_loc->nrows;
            n_loc_cols      = a_loc->ncols;
            n_loc_nonzeros  = a_loc->nnz + a_rem->nnz;
            n_glob_rows     = rows->back();
            n_glob_cols     = cols->back();
            n_glob_nonzeros = n_loc_nonzeros;

            C = std::make_shared<CommPattern>(comm, cols, a_rem->nnz, a_rem->col, &n_glob_nonzeros);

            a_rem->ncols = C->recv.count();
        }

        /// Use the known communication pattern and the global number of nonzeros.
        /**
         * Does not communicate.
         */
        distributed_matrix(
                partition_ptr rows, std::shared_ptr<CommPattern> c, ptrdiff_t glob_nonzeros,
                std::shared_ptr<build_matrix> a_loc,
                std::shared_ptr<build_matrix> a_rem
                )
            : C(c), a_loc(a_loc), a_rem(a_rem), row_part(rows)
        {
            n_loc_rows      = a_loc->nrows;
            n_loc_cols      = a_loc->ncols;
            n_loc_nonzeros  = a_loc->nnz + a_rem->nnz;
            n_glob_rows     = rows->back();
            n_glob_cols     = C->glob_col_count();
            n_glob_nonzeros = glob_nonzeros;

            a_rem->ncols = C->recv.count();
        }

        // Copy the distributed_matrix from another backend
        template <class OtherBackend>
        distributed_matrix(const distributed_matrix<OtherBackend> &A)
            : a_loc(std::make_shared<build_matrix>(*A.local())),
              a_rem(std::make_shared<build_matrix>(*A.remote())),
              row_part(A.row_partition())
        {
            C = std::make_shared<CommPattern>(A.cpat());

            this->a_rem->ncols = C->recv.count();

            n_loc_rows      = A.loc_rows();
            n_loc_cols      = A.loc_cols();
            n_loc_nonzeros  = A.loc_nonzeros();
            n_glob_rows     = A.glob_rows();
            n_glob_cols     = A.glob_cols();
            n_glob_nonzeros = A.glob_nonzeros();
        }

        template <class Matrix>
        distributed_matrix(
                communicator comm,
                const Matrix &A,
                ptrdiff_t _n_loc_cols = -1)
            : n_loc_rows(backend::rows(A)),
              n_loc_cols(_n_loc_cols < 0 ? n_loc_rows : _n_loc_cols),
              n_loc_nonzeros(backend::nonzeros(A))
        {
            // Get sizes of each domain in comm.
            partition_ptr cols;
            gather_sizes(comm, cols);

            ptrdiff_t loc_beg = (*cols)[comm.rank];
            ptrdiff_t loc_end = (*cols)[comm.rank + 1];

            n_glob_cols = cols->back();

            // Split the matrix into local and remote parts.
            a_loc = std::make_shared<build_matrix>();
            a_rem = std::make_shared<build_matrix>();

            build_matrix &A_loc = *a_loc;
            build_matrix &A_rem = *a_rem;

            A_loc.set_size(n_loc_rows, n_loc_cols, true);
            A_rem.set_size(n_loc_rows, 0, true);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n_loc_rows; ++i) {
                for(auto a = backend::row_begin(A, i); a; ++a) {
                    ptrdiff_t c = a.col();

                    if (loc_beg <= c && c < loc_end)
                        ++A_loc.ptr[i + 1];
                    else
                        ++A_rem.ptr[i + 1];
                }
            }

            A_loc.set_nonzeros(A_loc.scan_row_sizes());
            A_rem.set_nonzeros(A_rem.scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n_loc_rows; ++i) {
                ptrdiff_t loc_head = A_loc.ptr[i];
                ptrdiff_t rem_head = A_rem.ptr[i];

                for(auto a = backend::row_begin(A, i); a; ++a) {
                    ptrdiff_t  c = a.col();
                    value_type v = a.value();

                    if (loc_beg <= c && c < loc_end) {
                        A_loc.col[loc_head] = c - loc_beg;
                        A_loc.val[loc_head] = v;
                        ++loc_head;
                    } else {
                        A_rem.col[rem_head] = c;
                        A_rem.val[rem_head] = v;
                        ++rem_head;
                    }
                }
            }

            C = std::make_shared<CommPattern>(comm, cols, a_rem->nnz, a_rem->col);
            a_rem->ncols = C->recv.count();
        }

        communicator comm() const {
            return C->mpi_comm();
        }

        std::shared_ptr<build_matrix> local() const {
            return a_loc;
        }

        std::shared_ptr<build_matrix> remote() const {
            return a_rem;
        }

        std::shared_ptr<matrix> local_backend() const {
            return A_loc;
        }

        std::shared_ptr<matrix> remote_backend() const {
            return A_rem;
        }

        ptrdiff_t loc_rows() const {
            return n_loc_rows;
        }

        ptrdiff_t loc_cols() const {
            return n_loc_cols;
        }

        ptrdiff_t loc_col_shift() const {
            return C->loc_col_shift();
        }

        ptrdiff_t loc_nonzeros() const {
            return n_loc_nonzeros;
        }

        ptrdiff_t glob_rows() const {
            return n_glob_rows;
        }

        ptrdiff_t glob_cols() const {
            return n_glob_cols;
        }

        ptrdiff_t glob_nonzeros() const {
            return n_glob_nonzeros;
        }

        const comm_pattern<Backend>& cpat() const {
            return *C;
        }

        /// Beginning of the row range of each process.
        partition_ptr row_partition() const {
            return row_part;
        }

        /// Beginning of the column range of each process.
        partition_ptr col_partition() const {
            return C->col_partition();
        }

        void set_local(std::shared_ptr<matrix> a) {
            A_loc = a;
        }

        void move_to_backend(const backend_params &bprm = backend_params(), bool keep_src = false) {
            AMGCL_TIC("move to backend");
            if (!A_loc) {
                A_loc = keep_src ? Backend::copy_matrix(a_loc, bprm)
                    : transfer_matrix(a_loc, bprm, static_cast<Backend*>(nullptr));
            }

            if (!A_rem && a_rem && a_rem->nnz > 0) {
                if (keep_src) {
                    auto rem_copy = std::make_shared<build_matrix>(*a_rem);
                    C->renumber(rem_copy->nnz, rem_copy->col);
                    A_rem = Backend::copy_matrix(rem_copy, bprm);
                } else {
                    C->renumber(a_rem->nnz, a_rem->col);
                    A_rem = transfer_matrix(a_rem, bprm, static_cast<Backend*>(nullptr));
                }

                add_remote.init(*A_rem);
            }

            C->move_to_backend(bprm);

            if (!keep_src) {
                a_loc.reset();
                a_rem.reset();
            }
            AMGCL_TOC("move to backend");
        }

        template <class A, class VecX, class B, class VecY>
        void mul(A alpha, const VecX &x, B beta, VecY &y) const {
            C->start_exchange(x);

            // Compute local part of the product.
            backend::spmv(alpha, *A_loc, x, beta, y);

            // Compute remote part of the product.
            C->finish_exchange();

            if (C->needs_remote())
                add_remote(alpha, *A_rem, *C->x_rem, y);
        }

        /// r = f - A_rem x: moves the known contributions of other processes to the right-hand side.
        template <class Vec1, class Vec2, class Vec3>
        void remote_residual(const Vec1 &f, const Vec2 &x, Vec3 &r) const {
            const auto one = math::identity<scalar_type>();

            C->start_exchange(x);
            backend::copy(f, r);
            C->finish_exchange();

            if (C->needs_remote())
                add_remote(-one, *A_rem, *C->x_rem, r);
        }

        template <class Vec1, class Vec2, class Vec3>
        void residual(const Vec1 &f, const Vec2 &x, Vec3 &r) const {
            const auto one = math::identity<scalar_type>();

            C->start_exchange(x);
            backend::residual(f, *A_loc, x, r);

            C->finish_exchange();

            if (C->needs_remote())
                add_remote(-one, *A_rem, *C->x_rem, r);
        }

    private:
        std::shared_ptr<CommPattern>  C;
        std::shared_ptr<matrix> A_loc, A_rem;
        static std::shared_ptr<matrix> transfer_matrix(
                std::shared_ptr<build_matrix> &A, const backend_params &p, ...) {
            return Backend::copy_matrix(A, p);
        }

        template<class V, class C, class P>
        static std::shared_ptr<matrix> transfer_matrix(
                std::shared_ptr<build_matrix> &A, const backend_params &p,
                backend::builtin<V,C,P>*) {
            return Backend::copy_matrix(std::move(A), p);
        }

        detail::remote_product<matrix> add_remote;
        std::shared_ptr<build_matrix> a_loc, a_rem;

        ptrdiff_t n_loc_rows, n_glob_rows;
        ptrdiff_t n_loc_cols, n_glob_cols;
        ptrdiff_t n_loc_nonzeros, n_glob_nonzeros;

        partition_ptr row_part;

        // Gets the partitions of the rows and the columns, and the global
        // numbers of rows and nonzeros with a single collective operation.
        void gather_sizes(communicator comm, partition_ptr &cols) {
            const ptrdiff_t n[] = {n_loc_rows, n_loc_cols, n_loc_nonzeros};
            std::vector<ptrdiff_t> s(3 * comm.size);
            MPI_Allgather(n, 3, datatype<ptrdiff_t>(), s.data(), 3, datatype<ptrdiff_t>(), comm);

            auto r = std::make_shared< std::vector<ptrdiff_t> >(comm.size + 1, 0);
            auto c = std::make_shared< std::vector<ptrdiff_t> >(comm.size + 1, 0);

            n_glob_nonzeros = 0;
            for(int i = 0; i < comm.size; ++i) {
                (*r)[i+1] = (*r)[i] + s[3 * i];
                (*c)[i+1] = (*c)[i] + s[3 * i + 1];
                n_glob_nonzeros += s[3 * i + 2];
            }

            n_glob_rows = r->back();
            row_part = r;
            cols = c;
        }
};

template <class Backend>
std::shared_ptr< distributed_matrix<Backend> >
transpose(const distributed_matrix<Backend> &A) {
    AMGCL_TIC("MPI Transpose");
    typedef typename Backend::value_type value_type;
    typedef comm_pattern<Backend>        CommPattern;
    typedef backend::crs<value_type>     build_matrix;

    static const int tag_cnt = 2001;
    static const int tag_col = 2002;
    static const int tag_val = 2003;

    communicator comm = A.comm();
    const CommPattern &C = A.cpat();

    build_matrix &A_loc = *A.local();
    build_matrix &A_rem = *A.remote();

    ptrdiff_t nrows = A_loc.ncols;

    std::vector<MPI_Request> recv_cnt_req(C.send.req.size());
    std::vector<MPI_Request> recv_col_req(C.send.req.size());
    std::vector<MPI_Request> recv_val_req(C.send.req.size());

    std::vector<MPI_Request> send_cnt_req(C.recv.req.size());
    std::vector<MPI_Request> send_col_req(C.recv.req.size());
    std::vector<MPI_Request> send_val_req(C.recv.req.size());

    // Our transposed remote part becomes remote part of someone else,
    // and the other way around.
    std::shared_ptr<build_matrix> t_ptr;
    {
        std::vector<ptrdiff_t> tmp_col(A_rem.col, A_rem.col + A_rem.nnz);
        C.renumber(tmp_col.size(), tmp_col.data());

        ptrdiff_t *a_rem_col = tmp_col.data();
        std::swap(a_rem_col, A_rem.col);

        t_ptr = backend::transpose(A_rem);

        std::swap(a_rem_col, A_rem.col);
    }
    build_matrix &t_rem = *t_ptr;

    // Shift to global numbering:
    ptrdiff_t loc_beg = (*A.row_partition())[comm.rank];

    // The processes that own our remote columns will need the rows where those
    // columns are used. So the communication pattern is already known.
    std::vector<ptrdiff_t> send_nbr, send_ptr(1, 0), send_col;
    for(size_t i = 0; i < C.recv.nbr.size(); ++i) {
        ptrdiff_t beg = t_rem.ptr[C.recv.ptr[i]];
        ptrdiff_t end = t_rem.ptr[C.recv.ptr[i + 1]];
        if (beg == end) continue;

        send_nbr.push_back(C.recv.nbr[i]);
        send_col.insert(send_col.end(), t_rem.col + beg, t_rem.col + end);

        auto first = send_col.begin() + send_ptr.back();
        std::sort(first, send_col.end());
        send_col.erase(std::unique(first, send_col.end()), send_col.end());
        send_ptr.push_back(send_col.size());
    }

    for(size_t i = 0; i < t_rem.nnz; ++i)
        t_rem.col[i] += loc_beg;

    // Shift from row pointers to row sizes:
    std::vector<ptrdiff_t> row_size(t_rem.nrows);
    for(size_t i = 0; i < t_rem.nrows; ++i)
        row_size[i] = t_rem.ptr[i+1] - t_rem.ptr[i];

    // Sizes of transposed remote blocks:
    // 1. Exchange rem_ptr
    std::vector<ptrdiff_t> rem_ptr(C.send.count() + 1); rem_ptr[0] = 0;

    for(size_t i = 0; i < C.send.nbr.size(); ++i) {
        ptrdiff_t beg = C.send.ptr[i];
        ptrdiff_t end = C.send.ptr[i + 1];

        MPI_Irecv(&rem_ptr[beg + 1], end - beg, datatype<ptrdiff_t>(),
                C.send.nbr[i], tag_cnt, comm, &recv_cnt_req[i]);
    }

    for(size_t i = 0; i < C.recv.nbr.size(); ++i) {
        ptrdiff_t beg = C.recv.ptr[i];
        ptrdiff_t end = C.recv.ptr[i + 1];

        MPI_Isend(&row_size[beg], end - beg, datatype<ptrdiff_t>(),
                C.recv.nbr[i], tag_cnt, comm, &send_cnt_req[i]);
    }

    AMGCL_TIC("MPI Wait");
    MPI_Waitall(recv_cnt_req.size(), recv_cnt_req.data(), MPI_STATUSES_IGNORE);
    AMGCL_TOC("MPI Wait");
    std::partial_sum(rem_ptr.begin(), rem_ptr.end(), rem_ptr.begin());

    // 2. Start exchange of rem_col, rem_val
    std::vector<ptrdiff_t>  rem_col(rem_ptr.back());
    std::vector<value_type> rem_val(rem_ptr.back());

    for(size_t i = 0; i < C.send.nbr.size(); ++i) {
        ptrdiff_t rbeg = C.send.ptr[i];
        ptrdiff_t rend = C.send.ptr[i + 1];

        ptrdiff_t cbeg = rem_ptr[rbeg];
        ptrdiff_t cend = rem_ptr[rend];

        MPI_Irecv(&rem_col[cbeg], cend - cbeg, datatype<ptrdiff_t>(),
                C.send.nbr[i], tag_col, comm, &recv_col_req[i]);

        MPI_Irecv(&rem_val[cbeg], cend - cbeg, datatype<value_type>(),
                C.send.nbr[i], tag_val, comm, &recv_val_req[i]);
    }

    for(size_t i = 0; i < C.recv.nbr.size(); ++i) {
        ptrdiff_t rbeg = C.recv.ptr[i];
        ptrdiff_t rend = C.recv.ptr[i + 1];

        ptrdiff_t cbeg = t_rem.ptr[rbeg];
        ptrdiff_t cend = t_rem.ptr[rend];

        MPI_Isend(&t_rem.col[cbeg], cend - cbeg, datatype<ptrdiff_t>(),
                C.recv.nbr[i], tag_col, comm, &send_col_req[i]);

        MPI_Isend(&t_rem.val[cbeg], cend - cbeg, datatype<value_type>(),
                C.recv.nbr[i], tag_val, comm, &send_val_req[i]);
    }

    // 3. While rem_col and rem_val are in flight,
    //    start constructing our remote part:
    auto T_ptr = std::make_shared<build_matrix>();
    build_matrix &T_rem = *T_ptr;
    T_rem.set_size(nrows, 0, true);

    for(size_t i = 0; i < C.send.count(); ++i)
        T_rem.ptr[1 + C.send.col[i]] += rem_ptr[i+1] - rem_ptr[i];

    T_rem.scan_row_sizes();
    T_rem.set_nonzeros();

    // 4. Finish rem_col and rem_val exchange, and
    //    finish contruction of our remote part.
    AMGCL_TIC("MPI Wait");
    MPI_Waitall(recv_col_req.size(), recv_col_req.data(), MPI_STATUSES_IGNORE);
    MPI_Waitall(recv_val_req.size(), recv_val_req.data(), MPI_STATUSES_IGNORE);
    AMGCL_TOC("MPI Wait");

    for(size_t i = 0; i < C.send.count(); ++i) {
        ptrdiff_t row  = C.send.col[i];
        ptrdiff_t head = T_rem.ptr[row];

        for(ptrdiff_t j = rem_ptr[i]; j < rem_ptr[i+1]; ++j, ++head) {
            T_rem.col[head] = rem_col[j];
            T_rem.val[head] = rem_val[j];
        }

        T_rem.ptr[row] = head;
    }

    std::rotate(T_rem.ptr, T_rem.ptr + nrows, T_rem.ptr + nrows + 1);
    T_rem.ptr[0] = 0;

    AMGCL_TIC("MPI Wait");
    MPI_Waitall(send_cnt_req.size(), send_cnt_req.data(), MPI_STATUSES_IGNORE);
    MPI_Waitall(send_col_req.size(), send_col_req.data(), MPI_STATUSES_IGNORE);
    MPI_Waitall(send_val_req.size(), send_val_req.data(), MPI_STATUSES_IGNORE);
    AMGCL_TOC("MPI Wait");

    AMGCL_TOC("MPI Transpose");

    auto T_pat = std::make_shared<CommPattern>(
            comm, A.row_partition(), T_rem.nnz, T_rem.col,
            std::move(send_nbr), std::move(send_ptr), std::move(send_col));

    return std::make_shared< distributed_matrix<Backend> >(
            A.col_partition(), T_pat, A.glob_nonzeros(),
            backend::transpose(A_loc), T_ptr);
}

template <class Backend>
std::shared_ptr< backend::crs<typename Backend::value_type> >
remote_rows(
        const comm_pattern<Backend> &C,
        const backend::crs<typename Backend::value_type> &B_loc,
        const backend::crs<typename Backend::value_type> &B_rem,
        ptrdiff_t B_beg, bool need_values = true
        )
{
    typedef typename Backend::value_type value_type;
    typedef backend::crs<value_type>     build_matrix;

    static const int tag_ptr = 3001;
    static const int tag_col = 3002;
    static const int tag_val = 3003;

    AMGCL_TIC("remote_rows");
    communicator comm = C.mpi_comm();

    size_t nrecv = C.recv.nbr.size();
    size_t nsend = C.send.nbr.size();

    // Create blocked matrix to send to each domain
    // that needs data from us:
    std::vector<MPI_Request> send_ptr_req(nsend);
    std::vector<MPI_Request> send_col_req(nsend);
    std::vector<MPI_Request> send_val_req(nsend);

    std::vector<build_matrix> send_rows(nsend);

    for(size_t k = 0; k < nsend; ++k) {
        ptrdiff_t beg = C.send.ptr[k];
        ptrdiff_t end = C.send.ptr[k + 1];

        build_matrix &m = send_rows[k];
        m.set_size(end - beg, 0, false);

        for(ptrdiff_t i = 0, ii = beg; ii < end; ++i, ++ii) {
            ptrdiff_t r = C.send.col[ii];

            ptrdiff_t w =
                (B_loc.ptr[r + 1] - B_loc.ptr[r]) +
                (B_rem.ptr[r + 1] - B_rem.ptr[r]);

            m.ptr[i] = w;
            m.nnz += w;
        }

        MPI_Isend(m.ptr, m.nrows, datatype<ptrdiff_t>(),
                C.send.nbr[k], tag_ptr, comm, &send_ptr_req[k]);

        m.set_nonzeros(m.nnz, need_values);

        for(ptrdiff_t i = 0, ii = beg, head = 0; ii < end; ++i, ++ii) {
            ptrdiff_t r = C.send.col[ii];

            // Contribution of the local part:
            for(ptrdiff_t j = B_loc.ptr[r]; j < B_loc.ptr[r+1]; ++j) {
                m.col[head] = B_loc.col[j] + B_beg;

                if (need_values) m.val[head] = B_loc.val[j];

                ++head;
            }

            // Contribution of the remote part:
            for(ptrdiff_t j = B_rem.ptr[r]; j < B_rem.ptr[r+1]; ++j) {
                m.col[head] = B_rem.col[j];

                if (need_values) m.val[head] = B_rem.val[j];

                ++head;
            }
        }

        MPI_Isend(m.col, m.nnz, datatype<ptrdiff_t>(),
                C.send.nbr[k], tag_col, comm, &send_col_req[k]);
        if (need_values)
            MPI_Isend(m.val, m.nnz, datatype<value_type>(),
                    C.send.nbr[k], tag_val, comm, &send_val_req[k]);
    }

    // Receive rows of B in block format from our neighbors:
    std::vector<MPI_Request> recv_ptr_req(nrecv);
    std::vector<MPI_Request> recv_col_req(nrecv);
    std::vector<MPI_Request> recv_val_req(nrecv);

    auto B_nbr = std::make_shared<build_matrix>();
    B_nbr->set_size(C.recv.count(), 0, false);
    B_nbr->ptr[0] = 0;

    for(size_t k = 0; k < nrecv; ++k) {
        ptrdiff_t beg = C.recv.ptr[k];
        ptrdiff_t end = C.recv.ptr[k + 1];

        MPI_Irecv(&B_nbr->ptr[beg + 1], end - beg, datatype<ptrdiff_t>(),
                C.recv.nbr[k], tag_ptr, comm, &recv_ptr_req[k]);
    }

    AMGCL_TIC("MPI Wait");
    MPI_Waitall(recv_ptr_req.size(), recv_ptr_req.data(), MPI_STATUSES_IGNORE);
    AMGCL_TOC("MPI Wait");

    B_nbr->set_nonzeros(B_nbr->scan_row_sizes(), need_values);

    for(size_t k = 0; k < nrecv; ++k) {
        ptrdiff_t rbeg = C.recv.ptr[k];
        ptrdiff_t rend = C.recv.ptr[k + 1];

        ptrdiff_t cbeg = B_nbr->ptr[rbeg];
        ptrdiff_t cend = B_nbr->ptr[rend];

        MPI_Irecv(&B_nbr->col[cbeg], cend - cbeg, datatype<ptrdiff_t>(),
                C.recv.nbr[k], tag_col, comm, &recv_col_req[k]);

        if (need_values)
            MPI_Irecv(&B_nbr->val[cbeg], cend - cbeg, datatype<value_type>(),
                    C.recv.nbr[k], tag_val, comm, &recv_val_req[k]);
    }

    AMGCL_TIC("MPI Wait");
    MPI_Waitall(send_ptr_req.size(), send_ptr_req.data(), MPI_STATUSES_IGNORE);
    MPI_Waitall(send_col_req.size(), send_col_req.data(), MPI_STATUSES_IGNORE);
    MPI_Waitall(recv_col_req.size(), recv_col_req.data(), MPI_STATUSES_IGNORE);

    if (need_values) {
        MPI_Waitall(send_val_req.size(), send_val_req.data(), MPI_STATUSES_IGNORE);
        MPI_Waitall(recv_val_req.size(), recv_val_req.data(), MPI_STATUSES_IGNORE);
    }
    AMGCL_TOC("MPI Wait");

    AMGCL_TOC("remote_rows");
    return B_nbr;
}

template <class Backend>
std::shared_ptr< backend::crs<typename Backend::value_type> >
remote_rows(
        const comm_pattern<Backend> &C,
        const distributed_matrix<Backend> &B,
        bool need_values = true
        )
{
    return remote_rows(C, *B.local(), *B.remote(), B.loc_col_shift(), need_values);
}

namespace detail {

/// Builds the local and the remote parts of a matrix in a single pass over its rows.
/**
 * The distributed version of backend::assemble_rows(). fill(i, loc, rem) adds
 * the entries of the i-th row to the both parts with add(column, value), and
 * width(i, w_loc, w_rem) sets upper bounds for the numbers of those. The sizes
 * of the matrices should already be set.
 */
template <class Matrix, class RowWidth, class RowFill>
void assemble_parts(Matrix &L, Matrix &R, ptrdiff_t n_rem_cols, const RowWidth &width, const RowFill &fill) {
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename backend::col_type<Matrix>::type   Col;
    typedef typename backend::ptr_type<Matrix>::type   Ptr;

    // Rows of one of the parts produced by a single thread. Those are kept in a
    // list of memory blocks, since the number of nonzeros is not known until
    // all of the rows are ready.
    struct part {
        struct block {
            std::unique_ptr<Col[]> col;
            std::unique_ptr<Val[]> val;
            ptrdiff_t size;
        };

        std::vector<block>     blocks;
        std::vector<ptrdiff_t> marker;
        ptrdiff_t base, last, head;

        part() : base(0), last(0), head(0) {}

        // Starts a row with at most w entries, rows_left includes this one.
        backend::row_accumulator<Col, Val> row(ptrdiff_t w, ptrdiff_t rows_left) {
            static const ptrdiff_t max_block = 1 << 16;

            w = std::min<ptrdiff_t>(w, marker.size());
            if (head + w > last) {
                close();

                const ptrdiff_t size = std::max(w, std::min(max_block, w * rows_left));

                blocks.emplace_back();
                blocks.back().col.reset(new Col[size]);
                blocks.back().val.reset(new Val[size]);

                base = head;
                last = head + size;
            }

            return backend::row_accumulator<Col, Val>(marker.data(),
                    blocks.empty() ? 0 : blocks.back().col.get(),
                    blocks.empty() ? 0 : blocks.back().val.get(), base, head);
        }

        void close() {
            if (!blocks.empty()) blocks.back().size = head - base;
        }

        void copy(Matrix &A, ptrdiff_t pos) {
            for(block &b : blocks) {
                std::copy(b.col.get(), b.col.get() + b.size, A.col + pos);
                std::copy(b.val.get(), b.val.get() + b.size, A.val + pos);
                pos += b.size;

                b.col.reset();
                b.val.reset();
            }
        }
    };

    const ptrdiff_t n = L.nrows;

#ifdef _OPENMP
    const int nt = static_cast<int>(std::max<ptrdiff_t>(1, std::min<ptrdiff_t>(n, omp_get_max_threads())));
#else
    const int nt = 1;
#endif

    std::vector<part> loc(nt), rem(nt);

    L.ptr[0] = 0;
    R.ptr[0] = 0;

#pragma omp parallel for schedule(static,1) num_threads(nt)
    for(int t = 0; t < nt; ++t) {
        const ptrdiff_t beg = n * t / nt;
        const ptrdiff_t end = n * (t + 1) / nt;

        // These are updated on each row, so should not share cache lines with
        // the ones of the other threads.
        part my_loc, my_rem;

        my_loc.marker.assign(L.ncols,    -1);
        my_rem.marker.assign(n_rem_cols, -1);

        for(ptrdiff_t i = beg; i < end; ++i) {
            ptrdiff_t w_loc = 0, w_rem = 0;
            width(i, w_loc, w_rem);

            auto l = my_loc.row(w_loc, end - i);
            auto r = my_rem.row(w_rem, end - i);
            fill(i, l, r);

            L.ptr[i + 1] = static_cast<Ptr>(l.end() - my_loc.head);
            R.ptr[i + 1] = static_cast<Ptr>(r.end() - my_rem.head);

            my_loc.head = l.end();
            my_rem.head = r.end();
        }

        my_loc.close();
        my_rem.close();

        std::vector<ptrdiff_t>().swap(my_loc.marker);
        std::vector<ptrdiff_t>().swap(my_rem.marker);

        loc[t] = std::move(my_loc);
        rem[t] = std::move(my_rem);
    }

    L.set_nonzeros(L.scan_row_sizes());
    R.set_nonzeros(R.scan_row_sizes());

#pragma omp parallel for schedule(static,1) num_threads(nt)
    for(int t = 0; t < nt; ++t) {
        const ptrdiff_t beg = n * t / nt;

        loc[t].copy(L, L.ptr[beg]);
        rem[t].copy(R, R.ptr[beg]);
    }
}

/// Local and remote parts of the product A * B.
/**
 * The second matrix is given by its local and remote parts, and by the global
 * number of its first local column, so its communication pattern is not needed.
 *
 * When ghosts is set, it is filled with the sorted global numbers of the remote
 * columns of the product.
 */
template <class Backend>
std::pair<
    std::shared_ptr< backend::crs<typename Backend::value_type> >,
    std::shared_ptr< backend::crs<typename Backend::value_type> >
    >
product_parts(
        const distributed_matrix<Backend> &A,
        const backend::crs<typename Backend::value_type> &B_loc,
        const backend::crs<typename Backend::value_type> &B_rem,
        ptrdiff_t B_beg, std::vector<ptrdiff_t> *ghosts = nullptr
        )
{
    typedef typename Backend::value_type value_type;
    typedef backend::crs<value_type>     build_matrix;
    typedef backend::row_accumulator<ptrdiff_t, value_type> accumulator;
    AMGCL_TIC("product");

    const comm_pattern<Backend> &Acp = A.cpat();

    const build_matrix &A_loc = *A.local();
    const build_matrix &A_rem = *A.remote();

    const ptrdiff_t A_rows = A.loc_rows();
    const ptrdiff_t B_cols = B_loc.ncols;
    const ptrdiff_t B_end  = B_beg + B_cols;

    auto b_nbr = remote_rows(Acp, B_loc, B_rem, B_beg);
    const build_matrix &B_nbr = *b_nbr;

    // Build mapping from global to local column numbers in the remote part of
    // the product matrix.
    column_index rem_idx;
    rem_idx.insert(B_rem.nnz, B_rem.col);
    rem_idx.insert(B_nbr.nnz, B_nbr.col, B_beg, B_end);
    rem_idx.finalize();

    const ptrdiff_t n_rem_cols = rem_idx.size();
    const std::vector<ptrdiff_t> &rem_cols = rem_idx.columns();

    // Each row of B is usually needed several times,
    // so renumber its columns beforehand.
    // Remote columns of B_nbr are shifted by B_cols.
    std::vector<ptrdiff_t> B_rem_col(B_rem.nnz);
    std::vector<ptrdiff_t> B_nbr_col(B_nbr.nnz);

#pragma omp parallel
    {
#pragma omp for nowait
        for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(B_rem.nnz); ++j)
            B_rem_col[j] = rem_idx.find(B_rem.col[j]);

#pragma omp for nowait
        for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(B_nbr.nnz); ++j) {
            const ptrdiff_t c = B_nbr.col[j];
            B_nbr_col[j] = (c >= B_beg && c < B_end) ? c - B_beg : B_cols + rem_idx.find(c);
        }
    }

    // Build the product.
    auto c_loc = std::make_shared<build_matrix>();
    auto c_rem = std::make_shared<build_matrix>();

    build_matrix &C_loc = *c_loc;
    build_matrix &C_rem = *c_rem;

    C_loc.set_size(A_rows, B_cols, false);
    C_rem.set_size(A_rows, 0,      false);

    AMGCL_TIC("compute");
    assemble_parts(C_loc, C_rem, n_rem_cols,
            [&](ptrdiff_t ia, ptrdiff_t &w_loc, ptrdiff_t &w_rem) {
                for(ptrdiff_t ja = A_loc.ptr[ia], ea = A_loc.ptr[ia + 1]; ja < ea; ++ja) {
                    const ptrdiff_t ca = A_loc.col[ja];
                    w_loc += B_loc.ptr[ca + 1] - B_loc.ptr[ca];
                    w_rem += B_rem.ptr[ca + 1] - B_rem.ptr[ca];
                }

                for(ptrdiff_t ja = A_rem.ptr[ia], ea = A_rem.ptr[ia + 1]; ja < ea; ++ja) {
                    const ptrdiff_t ca = Acp.local_index(A_rem.col[ja]);
                    const ptrdiff_t w  = B_nbr.ptr[ca + 1] - B_nbr.ptr[ca];
                    w_loc += w;
                    w_rem += w;
                }
            },
            [&](ptrdiff_t ia, accumulator &loc, accumulator &rem) {
                for(ptrdiff_t ja = A_loc.ptr[ia], ea = A_loc.ptr[ia + 1]; ja < ea; ++ja) {
                    const ptrdiff_t  ca = A_loc.col[ja];
                    const value_type va = A_loc.val[ja];

                    for(ptrdiff_t jb = B_loc.ptr[ca], eb = B_loc.ptr[ca+1]; jb < eb; ++jb)
                        loc.add(B_loc.col[jb], va * B_loc.val[jb]);

                    for(ptrdiff_t jb = B_rem.ptr[ca], eb = B_rem.ptr[ca+1]; jb < eb; ++jb)
                        rem.add(B_rem_col[jb], va * B_rem.val[jb]);
                }

                for(ptrdiff_t ja = A_rem.ptr[ia], ea = A_rem.ptr[ia + 1]; ja < ea; ++ja) {
                    const ptrdiff_t  ca = Acp.local_index(A_rem.col[ja]);
                    const value_type va = A_rem.val[ja];

                    for(ptrdiff_t jb = B_nbr.ptr[ca], eb = B_nbr.ptr[ca+1]; jb < eb; ++jb) {
                        const ptrdiff_t cb = B_nbr_col[jb];

                        if (cb < B_cols)
                            loc.add(cb, va * B_nbr.val[jb]);
                        else
                            rem.add(cb - B_cols, va * B_nbr.val[jb]);
                    }
                }
            });
    AMGCL_TOC("compute");

    // Switch to the global numbers of the remote columns.
    if (ghosts) {
        std::vector<char> used(n_rem_cols, 0);
        for(size_t j = 0; j < C_rem.nnz; ++j) used[C_rem.col[j]] = 1;

        ghosts->clear();
        for(ptrdiff_t j = 0; j < n_rem_cols; ++j)
            if (used[j]) ghosts->push_back(rem_cols[j]);
    }

#pragma omp parallel for
    for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(C_rem.nnz); ++j)
        C_rem.col[j] = rem_cols[C_rem.col[j]];
    AMGCL_TOC("product");

    return std::make_pair(c_loc, c_rem);
}

/// Distributed matrix with the known set of the remote columns.
template <class Backend>
std::shared_ptr< distributed_matrix<Backend> > from_parts(
        communicator comm, partition_ptr rows, partition_ptr cols,
        std::shared_ptr< backend::crs<typename Backend::value_type> > loc,
        std::shared_ptr< backend::crs<typename Backend::value_type> > rem,
        const std::vector<ptrdiff_t> &ghosts
        )
{
    ptrdiff_t nonzeros = loc->nnz + rem->nnz;
    auto pattern = std::make_shared< comm_pattern<Backend> >(
            comm, cols, ghosts.size(), ghosts.data(), &nonzeros);

    return std::make_shared< distributed_matrix<Backend> >(rows, pattern, nonzeros, loc, rem);
}

} // namespace detail

template <class Backend>
std::shared_ptr< distributed_matrix<Backend> >
product(const distributed_matrix<Backend> &A, const distributed_matrix<Backend> &B) {
    std::vector<ptrdiff_t> ghosts;
    auto c = detail::product_parts(A, *B.local(), *B.remote(), B.loc_col_shift(), &ghosts);

    return detail::from_parts<Backend>(
            A.comm(), A.row_partition(), B.col_partition(), c.first, c.second, ghosts);
}

/// Product of three matrices, A * (B * C).
/**
 * Same as product(A, *product(B, C)), but does not set up the communication
 * pattern for the intermediate matrix.
 */
template <class Backend>
std::shared_ptr< distributed_matrix<Backend> >
product(
        const distributed_matrix<Backend> &A,
        const distributed_matrix<Backend> &B,
        const distributed_matrix<Backend> &C
        )
{
    auto t = detail::product_parts(B, *C.local(), *C.remote(), C.loc_col_shift());

    std::vector<ptrdiff_t> ghosts;
    auto d = detail::product_parts(A, *t.first, *t.second, C.loc_col_shift(), &ghosts);

    return detail::from_parts<Backend>(
            A.comm(), A.row_partition(), C.col_partition(), d.first, d.second, ghosts);
}

template <class Backend, class T>
void scale(distributed_matrix<Backend> &A, T s) {
    typedef typename Backend::value_type value_type;
    typedef backend::crs<value_type> build_matrix;

    build_matrix &A_loc = *A.local();
    build_matrix &A_rem = *A.remote();

    ptrdiff_t n = A_loc.nrows;

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                A_loc.val[j] *= s;
            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                A_rem.val[j] *= s;
        }
}

template <class Backend>
void sort_rows(distributed_matrix<Backend> &A) {
    backend::sort_rows(*A.local());
    backend::sort_rows(*A.remote());
}

} // namespace mpi

namespace backend {

template <class Backend>
struct rows_impl< mpi::distributed_matrix<Backend> >
{
    static size_t get(const mpi::distributed_matrix<Backend> &A) {
        return A.loc_rows();
    }
};

template <class Backend, class Alpha, class Vec1, class Beta,  class Vec2>
struct spmv_impl<Alpha, mpi::distributed_matrix<Backend>, Vec1, Beta, Vec2>
{
    static void apply(
            Alpha alpha,
            const mpi::distributed_matrix<Backend> &A,
            const Vec1 &x, Beta beta, Vec2 &y)
    {
        A.mul(alpha, x, beta, y);
    }
};

template <class Backend, class Vec1, class Vec2, class Vec3>
struct residual_impl<mpi::distributed_matrix<Backend>, Vec1, Vec2, Vec3>
{
    static void apply(
            const Vec1 &rhs,
            const mpi::distributed_matrix<Backend> &A,
            const Vec2 &x, Vec3 &r)
    {
        A.residual(rhs, x, r);
    }
};

// Diagonal of the matrix
template <class Backend>
std::shared_ptr< numa_vector<typename Backend::value_type> >
diagonal(const mpi::distributed_matrix<Backend> &A, bool invert = false) {
    return diagonal(*A.local(), invert);
}

// Inverted diagonal of the l1-Jacobi method, see relaxation::l1_diagonal
template <class Backend>
std::shared_ptr< numa_vector<typename Backend::value_type> >
l1_diagonal(const mpi::distributed_matrix<Backend> &A) {
    typedef typename Backend::value_type               value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;

    const auto &A_loc = *A.local();
    const auto &A_rem = *A.remote();
    const ptrdiff_t n = A_loc.nrows;

    auto m = std::make_shared< numa_vector<value_type> >(n, false);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        value_type  dia = math::zero<value_type>();
        scalar_type sum = math::zero<scalar_type>();

        for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
            if (A_loc.col[j] == i)
                dia += A_loc.val[j];
            else
                sum += math::norm(A_loc.val[j]);
        }

        for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
            sum += math::norm(A_rem.val[j]);

        (*m)[i] = math::inverse(relaxation::detail::l1_value(dia, sum));
    }

    return m;
}

// Estimate spectral radius of the matrix.
template <bool scale, class Backend>
typename math::scalar_of<typename Backend::value_type>::type
spectral_radius(const mpi::distributed_matrix<Backend> &A, int power_iters = 0)
{
    AMGCL_TIC("spectral radius");
    typedef typename Backend::value_type               value_type;
    typedef typename math::rhs_of<value_type>::type    rhs_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef backend::crs<value_type>                   build_matrix;

    mpi::communicator comm = A.comm();

    const build_matrix &A_loc = *A.local();
    const build_matrix &A_rem = *A.remote();
    const mpi::comm_pattern<Backend> &C = A.cpat();

    const ptrdiff_t n = A_loc.nrows;
    scalar_type radius = 0;

    if (power_iters <= 0) {
#pragma omp parallel
        {
            scalar_type emax = 0;
            value_type  dia = math::identity<value_type>();

#pragma omp for nowait
            for(ptrdiff_t i = 0; i < n; ++i) {
                scalar_type s = 0;

                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                    ptrdiff_t  c = A_loc.col[j];
                    value_type v = A_loc.val[j];

                    s += math::norm(v);

                    if (scale && c == i) dia = v;
                }

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                    s += math::norm(A_rem.val[j]);

                if (scale) s *= math::norm(math::inverse(dia));

                emax = std::max(emax, s);
            }

#pragma omp critical
            radius = std::max(radius, emax);
        }
    } else {
        backend::numa_vector<rhs_type>   b0(n, false), b1(n, false);
        backend::numa_vector<ptrdiff_t>  rem_col(A_rem.nnz, false);

        // Fill the initial vector with random values.
        // Also extract the inverted matrix diagonal values.
        scalar_type b0_loc_norm = 0;

#pragma omp parallel
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nt  = omp_get_max_threads();
#else
            int tid = 0;
            int nt  = 1;
#endif
            std::mt19937 rng(comm.size * nt + tid);
            std::uniform_real_distribution<scalar_type> rnd(-1, 1);

            scalar_type t_norm = 0;

#pragma omp for nowait
            for(ptrdiff_t i = 0; i < n; ++i) {
                rhs_type v = math::constant<rhs_type>(rnd(rng));

                b0[i] = v;
                t_norm += math::norm(math::inner_product(v,v));

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                    rem_col[j] = C.local_index(A_rem.col[j]);
                }
            }

#pragma omp critical
            b0_loc_norm += t_norm;
        }

        scalar_type b0_norm = comm.reduce(MPI_SUM, b0_loc_norm);

        // Normalize b0
        b0_norm = 1 / sqrt(b0_norm);
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            b0[i] = b0_norm * b0[i];
        }

        std::vector<rhs_type> b0_send(C.send.count());
        std::vector<rhs_type> b0_recv(C.recv.count());

        for(size_t i = 0, m = C.send.count(); i < m; ++i)
            b0_send[i] = b0[C.send.col[i]];
        C.exchange(b0_send.data(), b0_recv.data());

        for(int iter = 0; iter < power_iters;) {
            // b1 = (D * A) * b0
            // b1_norm = ||b1||
            // radius = <b1,b0>
            scalar_type b1_loc_norm = 0;
            scalar_type loc_radius = 0;

#pragma omp parallel
            {
                scalar_type t_norm = 0;
                scalar_type t_radi = 0;
                value_type  dia = math::identity<value_type>();

#pragma omp for nowait
                for(ptrdiff_t i = 0; i < n; ++i) {
                    rhs_type s = math::zero<rhs_type>();

                    for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                        ptrdiff_t  c = A_loc.col[j];
                        value_type v = A_loc.val[j];
                        if (scale && c == i) dia = v;
                        s += v * b0[c];
                    }

                    for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                        s += A_rem.val[j] * b0_recv[rem_col[j]];

                    if (scale) s = math::inverse(dia) * s;

                    t_norm += math::norm(math::inner_product(s, s));
                    t_radi += math::norm(math::inner_product(s, b0[i]));

                    b1[i] = s;
                }

#pragma omp critical
                {
                    b1_loc_norm += t_norm;
                    loc_radius  += t_radi;
                }
            }

            radius = comm.reduce(MPI_SUM, loc_radius);

            if (++iter < power_iters) {
                scalar_type b1_norm;
                b1_norm = comm.reduce(MPI_SUM, b1_loc_norm);

                // b0 = b1 / b1_norm
                b1_norm = 1 / sqrt(b1_norm);
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    b0[i] = b1_norm * b1[i];
                }

                for(size_t i = 0, m = C.send.count(); i < m; ++i)
                    b0_send[i] = b0[C.send.col[i]];
                C.exchange(b0_send.data(), b0_recv.data());
            }
        }
    }
    AMGCL_TOC("spectral radius");

    return radius < 0 ? static_cast<scalar_type>(2) : radius;
}
} // namespace backend
} // namespace amgcl

#endif
