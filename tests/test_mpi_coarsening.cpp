// Checks the distributed coarsenings, and compares those with the shared
// memory versions where the results should be the same.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/coarsening/rigid_body_modes.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/coarsening/pointwise_aggregates.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>
#include <amgcl/mpi/coarsening/rigid_body_modes.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/pmis.hpp>
#include <amgcl/mpi/coarsening/runtime.hpp>
#include <amgcl/mpi/relaxation/fc_jacobi.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/relaxation/fc_jacobi.hpp>
#include <amgcl/mpi/direct_solver/runtime.hpp>
#include <amgcl/mpi/partition/runtime.hpp>
#include <amgcl/mpi/solver/runtime.hpp>
#include <amgcl/profiler.hpp>

#include "convection_diffusion.hpp"

namespace amgcl { profiler<> prof; }

typedef boost::property_tree::ptree ptree;
typedef amgcl::backend::builtin<double> Backend;

static int failed = 0;

static void check(const amgcl::mpi::communicator &comm, bool ok, const std::string &what) {
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) {
        ++failed;
        if (comm.rank == 0) std::cout << "FAILED: " << what << std::endl;
    }
}

template <class V>
struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<V> val;

    std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<V>>
    rows(ptrdiff_t beg, ptrdiff_t end) const {
        std::vector<ptrdiff_t> p;
        for(ptrdiff_t i = beg; i <= end; ++i) p.push_back(ptr[i] - ptr[beg]);
        return std::make_tuple(end - beg, p,
                std::vector<ptrdiff_t>(col.begin() + ptr[beg], col.begin() + ptr[end]),
                std::vector<V>(val.begin() + ptr[beg], val.begin() + ptr[end]));
    }
};

// Upwind scheme for the convection-diffusion in a recirculating flow. The
// matrix is not symmetric structurally: the zero couplings are dropped.
static problem<double> convection(ptrdiff_t m, double eps) {
    problem<double> p;
    p.n = m * m;
    p.ptr.push_back(0);
    const double h = 1.0 / (m + 1);
    for(ptrdiff_t j = 0; j < m; ++j) {
        for(ptrdiff_t i = 0; i < m; ++i) {
            const double x = 2 * (i + 1) * h - 1, y = 2 * (j + 1) * h - 1;
            const double u = y * (1 - x * x) + 0.05, v = -x * (1 - y * y) + 0.05;
            const double d = eps / h;
            const double c[4] = {
                d + std::max(v, 0.0), d + std::max(u, 0.0),
                d + std::max(-u, 0.0), d + std::max(-v, 0.0)
            };
            const ptrdiff_t k = j * m + i;

            auto add = [&](bool inside, ptrdiff_t c, double v) {
                if (inside && v != 0) { p.col.push_back(c); p.val.push_back(v); }
            };

            add(j > 0,     k - m, -c[0]);
            add(i > 0,     k - 1, -c[1]);
            add(true,      k,     c[0] + c[1] + c[2] + c[3]);
            add(i + 1 < m, k + 1, -c[2]);
            add(j + 1 < m, k + m, -c[3]);
            p.ptr.push_back(p.col.size());
        }
    }
    return p;
}

// Trilinear finite elements for the linear elasticity in a cube clamped at z = 0.
static problem<double> elasticity(int m, std::vector<double> &coo) {
    const double E = 1, nu = 0.3, h = 1.0 / m;
    const double lam = E * nu / ((1 + nu) * (1 - 2 * nu)), mu = E / (2 * (1 + nu));

    double K[24][24] = {};
    const double g = 0.5 / std::sqrt(3.0);
    for(int q = 0; q < 8; ++q) {
        const double x[3] = {0.5 + (q & 1 ? g : -g), 0.5 + (q & 2 ? g : -g), 0.5 + (q & 4 ? g : -g)};
        double dN[8][3];
        for(int a = 0; a < 8; ++a) {
            const int s[3] = {a & 1, (a >> 1) & 1, (a >> 2) & 1};
            for(int d = 0; d < 3; ++d) {
                double v = s[d] ? 1 : -1;
                for(int e = 0; e < 3; ++e) if (e != d) v *= s[e] ? x[e] : 1 - x[e];
                dN[a][d] = v / h;
            }
        }
        for(int a = 0; a < 8; ++a) for(int b = 0; b < 8; ++b) {
            double dot = 0;
            for(int d = 0; d < 3; ++d) dot += dN[a][d] * dN[b][d];
            for(int i = 0; i < 3; ++i) for(int j = 0; j < 3; ++j)
                K[3*a+i][3*b+j] += h * h * h / 8 * (
                        lam * dN[a][i] * dN[b][j] + mu * dN[a][j] * dN[b][i] + (i == j ? mu * dot : 0));
        }
    }

    const int w = m + 1;
    // Nodes at z = 0 are not included.
    auto node = [&](int i, int j, int k) { return static_cast<ptrdiff_t>(k - 1) * w * w + j * w + i; };

    problem<double> p;
    p.n = 3 * static_cast<ptrdiff_t>(w) * w * m;
    p.ptr.push_back(0);
    coo.clear();

    for(int k = 1; k <= m; ++k) for(int j = 0; j <= m; ++j) for(int i = 0; i <= m; ++i) {
        coo.push_back(i * h); coo.push_back(j * h); coo.push_back(k * h);
        for(int di = 0; di < 3; ++di) {
            for(int c = std::max(k-1, 1); c <= std::min(k+1, m); ++c)
            for(int b = std::max(j-1, 0); b <= std::min(j+1, m); ++b)
            for(int a = std::max(i-1, 0); a <= std::min(i+1, m); ++a) {
                double v[3] = {0, 0, 0};
                // Elements that contain both of the nodes.
                for(int ek = std::max(k, c) - 1; ek <= std::min(k, c); ++ek)
                for(int ej = std::max(j, b) - 1; ej <= std::min(j, b); ++ej)
                for(int ei = std::max(i, a) - 1; ei <= std::min(i, a); ++ei) {
                    if (ei < 0 || ej < 0 || ei >= m || ej >= m || ek >= m) continue;
                    const int A = (i-ei) + 2 * (j-ej) + 4 * (k-ek), B = (a-ei) + 2 * (b-ej) + 4 * (c-ek);
                    for(int d = 0; d < 3; ++d) v[d] += K[3*A+di][3*B+d];
                }
                for(int d = 0; d < 3; ++d) {
                    p.col.push_back(3 * node(a, b, c) + d);
                    p.val.push_back(v[d]);
                }
            }
            p.ptr.push_back(p.col.size());
        }
    }
    return p;
}

// Compares rows of a distributed matrix with the rows [beg, ...) of the global one.
template <class V>
static double difference(
        const amgcl::mpi::distributed_matrix< amgcl::backend::builtin<V> > &D,
        const amgcl::backend::crs<V> &G, ptrdiff_t beg)
{
    if (D.glob_rows() != static_cast<ptrdiff_t>(G.nrows) ||
            D.glob_cols() != static_cast<ptrdiff_t>(G.ncols) ||
            D.glob_nonzeros() != static_cast<ptrdiff_t>(G.nnz)) return 1e300;

    double diff = 0;
    for(ptrdiff_t i = 0; i < D.loc_rows(); ++i) {
        std::vector<std::pair<ptrdiff_t, V>> a, b;
        for(auto k = D.local()->row_begin(i); k; ++k) a.emplace_back(k.col() + D.loc_col_shift(), k.value());
        for(auto k = D.remote()->row_begin(i); k; ++k) a.emplace_back(k.col(), k.value());
        for(auto k = G.row_begin(beg + i); k; ++k) b.emplace_back(k.col(), k.value());
        auto less = [](const std::pair<ptrdiff_t, V> &x, const std::pair<ptrdiff_t, V> &y) { return x.first < y.first; };
        std::sort(a.begin(), a.end(), less);
        std::sort(b.begin(), b.end(), less);
        if (a.size() != b.size()) return 1e300;
        for(size_t j = 0; j < a.size(); ++j) {
            if (a[j].first != b[j].first) return 1e300;
            diff = std::max<double>(diff, amgcl::math::norm(static_cast<V>(a[j].second - b[j].second)));
        }
    }
    return diff;
}

// The transfer operators should be the same as the ones for the complete matrix.
template <class V>
static void same_as_serial(const amgcl::mpi::communicator &comm, const problem<V> &p) {
    typedef amgcl::backend::builtin<V> B;
    typedef amgcl::mpi::distributed_matrix<B> DM;

    // Uneven partitioning, the first process is empty when there are many.
    std::vector<ptrdiff_t> dom(1, 0);
    for(int i = 0; i < comm.size; ++i)
        dom.push_back(i + 1 == comm.size ? p.n : p.n * (i * i) / (comm.size * comm.size));

    const ptrdiff_t beg = dom[comm.rank], end = dom[comm.rank + 1];

    amgcl::backend::crs<V> G(p.rows(0, p.n));
    DM D(comm, p.rows(beg, end), end - beg);

    for(unsigned degree : {1, 2}) {
        for(bool one_point : {false, true}) {
            typename amgcl::coarsening::lair<B>::params prm;
            prm.degree = degree;
            prm.one_point = one_point;

            auto S = amgcl::coarsening::lair<B>(prm).transfer_operators(G);
            auto T = amgcl::mpi::coarsening::lair<B>(prm).transfer_operators(D);

            const std::vector<ptrdiff_t> rdom = comm.exclusive_sum(std::get<1>(T)->loc_rows());
            std::string name = "lair, degree " + std::to_string(degree) + (one_point ? ", one point" : "");

            check(comm, difference(*std::get<0>(T), *std::get<0>(S), beg) == 0, name + ": P");
            check(comm, difference(*std::get<1>(T), *std::get<1>(S), rdom[comm.rank]) == 0, name + ": R");
        }
    }

    // Same without the small entries.
    for(float dominance : {0.0f, 0.1f}) for(bool one_point : {false, true}) for(float drop_a : {0.01f, 0.0f}) {
        if (!one_point && !drop_a) continue;
        const std::string name = one_point ? (drop_a ? "lair, one point, drop" : "lair, one point") : "lair, drop";

        typename amgcl::coarsening::lair<B>::params prm;
        prm.drop_r = 0.05f;
        prm.drop_a = drop_a;
        prm.one_point = one_point;
        prm.dominance = dominance;

        amgcl::coarsening::lair<B> CS(prm);
        amgcl::mpi::coarsening::lair<B> CT(prm);

        auto S = CS.transfer_operators(G);
        auto T = CT.transfer_operators(D);

        check(comm, CT.splitting()->size() == static_cast<size_t>(end - beg) && std::equal(
                    CT.splitting()->begin(), CT.splitting()->end(), CS.splitting()->begin() + beg),
                name + ": C/F splitting");

        const std::vector<ptrdiff_t> rdom = comm.exclusive_sum(std::get<1>(T)->loc_rows());
        check(comm, difference(*std::get<1>(T), *std::get<1>(S), rdom[comm.rank]) == 0, name + ": R");

        auto A = CS.coarse_operator(G, *std::get<0>(S), *std::get<1>(S));
        check(comm, difference(
                    *CT.coarse_operator(D, *std::get<0>(T), *std::get<1>(T)), *A, rdom[comm.rank]) < 1e-12,
                name + ": coarse matrix");

        amgcl::mpi::coarsening::detail::galerkin_workspace<B> w;
        for(int pass : {1, 2})
            check(comm, difference(
                        *CT.coarse_operator(D, *std::get<0>(T), *std::get<1>(T), w), *A, rdom[comm.rank]) < 1e-12,
                    name + ": coarse matrix, pass " + std::to_string(pass));
    }

    // The complete cycle with the F-F-C relaxation.
    {
        typedef amgcl::amg<B, amgcl::coarsening::lair, amgcl::relaxation::fc_jacobi> Serial;
        typedef amgcl::mpi::amg<B,
                amgcl::mpi::coarsening::lair<B>, amgcl::mpi::relaxation::fc_jacobi<B>> Distributed;
        typedef typename amgcl::math::rhs_of<V>::type rhs_type;

        typename Serial::params sprm;
        typename Distributed::params dprm;

        sprm.coarse_enough = dprm.coarse_enough = 50;
        sprm.npre = dprm.npre = 0;
        sprm.npost = dprm.npost = 2;
        sprm.allow_rebuild = dprm.allow_rebuild = true;
        sprm.coarsening.drop_r = dprm.coarsening.drop_r = 0.05f;
        sprm.coarsening.drop_a = dprm.coarsening.drop_a = 0.01f;

        auto M = std::make_shared< amgcl::backend::crs<V> >(G);
        Serial      S(M, sprm);
        Distributed T(comm, std::make_shared<DM>(comm, p.rows(beg, end), end - beg), dprm);

        std::vector<rhs_type> f(p.n), x(p.n), g, y(end - beg);
        for(ptrdiff_t i = 0; i < p.n; ++i) f[i] = amgcl::math::constant<rhs_type>(1 + std::sin(0.1 * i));
        g.assign(f.begin() + beg, f.begin() + end);

        for(int pass : {0, 1, 2}) {
            S.apply(f, x);
            T.apply(g, y);

            double norm = 0, diff = 0;
            for(ptrdiff_t i = 0; i < p.n; ++i)
                norm = std::max<double>(norm, amgcl::math::norm(x[i]));
            for(ptrdiff_t i = beg; i < end; ++i)
                diff = std::max<double>(diff, amgcl::math::norm(static_cast<rhs_type>(x[i] - y[i - beg])));

            check(comm, norm > 0 && diff < 1e-10 * norm, "lair/fc_jacobi, pass " + std::to_string(pass));

            S.rebuild(M);
            T.rebuild(std::make_shared<DM>(comm, p.rows(beg, end), end - beg));
        }
    }
}

// The strong connections should be the same as the ones for the complete matrix.
// There is nothing to symmetrize in a one-sided matrix, where only one of a_ij
// and a_ji is stored.
template <class V>
static void same_strength(const amgcl::mpi::communicator &comm, const problem<V> &p,
        unsigned block_size, const std::string &name, bool one_sided = false)
{
    typedef amgcl::backend::builtin<V> B;
    typedef amgcl::mpi::distributed_matrix<B> DM;

    // Uneven partitioning.
    std::vector<ptrdiff_t> dom(1, 0);
    for(int i = 1; i <= comm.size; ++i)
        dom.push_back(p.n / block_size * i * (i + 1) / (comm.size * (comm.size + 1)) * block_size);

    const ptrdiff_t beg = dom[comm.rank], end = dom[comm.rank + 1];

    amgcl::backend::crs<V> G(p.rows(0, p.n));
    DM D(comm, p.rows(beg, end), end - beg);

    std::vector<char> plain;
    for(int type : {0, 1, 2}) {
        amgcl::coarsening::pointwise_aggregates::params sprm;
        sprm.symmetrize = (type == 1);
        sprm.eps_signed = (type == 2) ? 0.32f : 0;
        sprm.block_size = block_size;
        amgcl::coarsening::pointwise_aggregates s(G, sprm, 1);

        typename amgcl::mpi::coarsening::pmis<B>::params dprm;
        dprm.symmetrize = sprm.symmetrize;
        dprm.eps_signed = sprm.eps_signed;
        dprm.block_size = block_size;
        amgcl::mpi::coarsening::pmis<B> d(D, dprm);

        // Rows of the matrix with ones for the strong connections.
        amgcl::backend::crs<char> S(G.nrows, G.ncols,
                amgcl::make_iterator_range(G.ptr, G.ptr + G.nrows + 1),
                amgcl::make_iterator_range(G.col, G.col + G.nnz), s.strong_connection);

        size_t wrong = 0;
        for(ptrdiff_t i = 0; i < end - beg; ++i) {
            std::vector<ptrdiff_t> a, b;
            for(auto j = d.conn->local()->ptr[i];  j < d.conn->local()->ptr[i+1];  ++j) a.push_back(d.conn->local()->col[j] + beg);
            for(auto j = d.conn->remote()->ptr[i]; j < d.conn->remote()->ptr[i+1]; ++j) a.push_back(d.conn->remote()->col[j]);
            for(auto j = S.ptr[beg + i]; j < S.ptr[beg + i + 1]; ++j)
                if (S.val[j] || S.col[j] == beg + i) b.push_back(S.col[j]);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a != b) ++wrong;
        }

        check(comm, wrong == 0, name + (type == 0 ? ", strength" :
                    type == 1 ? ", symmetrized strength" : ", signed strength"));
        if (type == 1 && one_sided)
            check(comm, plain == s.strong_connection, name + ": there is nothing to symmetrize");
        else
            check(comm, plain != s.strong_connection, name + ": the option makes no difference");
        plain = s.strong_connection;
    }
}

// The aggregates built around the independent set of distance two should not
// depend on the partitioning.
template <class V>
static void same_mis2(const amgcl::mpi::communicator &comm, const problem<V> &p,
        unsigned block_size, const std::string &name)
{
    typedef amgcl::backend::builtin<V> B;
    typedef amgcl::mpi::distributed_matrix<B> DM;

    amgcl::backend::crs<V> G(p.rows(0, p.n));

    amgcl::coarsening::pointwise_aggregates::params sprm;
    sprm.mis2 = true;
    sprm.block_size = block_size;
    amgcl::coarsening::pointwise_aggregates s(G, sprm, 1);

    const ptrdiff_t nb = p.n / block_size;

    for(bool uneven : {false, true}) {
        // The first process is empty in the uneven case.
        std::vector<ptrdiff_t> dom(1, 0);
        for(int i = 0; i < comm.size; ++i) {
            const ptrdiff_t q = uneven ? i * i : i + 1;
            const ptrdiff_t w = uneven ? comm.size * comm.size : comm.size;
            dom.push_back((i + 1 == comm.size ? nb : nb * q / w) * block_size);
        }

        const ptrdiff_t beg = dom[comm.rank], end = dom[comm.rank + 1];
        DM D(comm, p.rows(beg, end), end - beg);

        typename amgcl::mpi::coarsening::pmis<B>::params dprm;
        dprm.mis2 = true;
        dprm.block_size = block_size;
        amgcl::mpi::coarsening::pmis<B> d(D, dprm);

        const auto &L = *d.p_tent->local();
        const auto &R = *d.p_tent->remote();

        size_t wrong = 0;
        for(ptrdiff_t i = 0; i < end - beg; ++i) {
            const bool loc = L.ptr[i+1] > L.ptr[i], rem = R.ptr[i+1] > R.ptr[i];
            const ptrdiff_t id =
                loc ? L.col[L.ptr[i]] + d.p_tent->loc_col_shift() :
                rem ? static_cast<ptrdiff_t>(R.col[R.ptr[i]]) : -1;
            if ((loc && rem) || id != std::max<ptrdiff_t>(s.id[beg + i], -1)) ++wrong;
        }

        check(comm, wrong == 0 && d.p_tent->glob_cols() == static_cast<ptrdiff_t>(s.count),
                name + ", mis2" + (uneven ? ", uneven partitioning" : ""));
    }
}

// Sums of the rows of the smoothed prolongation. When all of the strong neighbors
// are aggregated, it is 1 - omega (row sum) / (diagonal of the filtered matrix).
static void lumping(const amgcl::mpi::communicator &comm, const problem<double> &p, const std::string &name) {
    typedef amgcl::mpi::distributed_matrix<Backend> DM;
    typedef amgcl::mpi::coarsening::smoothed_aggregation<Backend> SA;

    const ptrdiff_t beg = p.n * comm.rank / comm.size, end = p.n * (comm.rank + 1) / comm.size;

    amgcl::backend::crs<double> G(p.rows(0, p.n));
    DM D(comm, p.rows(beg, end), end - beg);

    typename amgcl::coarsening::pointwise_aggregates::params aprm;
    aprm.eps_strong = 0.3f;
    aprm.symmetrize = true;
    amgcl::coarsening::pointwise_aggregates s(G, aprm, 1);

    for(bool distribute : {false, true}) {
        typename SA::params prm;
        prm.aggr.eps_strong = 0.3f;
        prm.aggr.symmetrize = true;
        prm.distributed_lumping = distribute;
        SA C(prm);
        auto P = std::get<0>(C.transfer_operators(D));

        size_t wrong = 0, changed = 0;
        for(ptrdiff_t i = beg; i < end; ++i) {
            double dia = 0, dropped = 0, total = 0, sum = 0;
            bool skip = false;
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                const ptrdiff_t c = p.col[j];
                sum += p.val[j];
                if (c == i) dia = p.val[j];
                if (c == i || s.strong_connection[j]) {
                    total += std::abs(p.val[j]);
                    if (s.id[c] < 0) skip = true;
                } else {
                    dropped += p.val[j];
                }
            }
            if (skip) continue;

            const double d = distribute && dropped < 0 ? dia * (1 + dropped / total) : dia + dropped;
            double r = 0;
            for(auto a = P->local()->row_begin(i - beg); a; ++a) r += a.value();
            for(auto a = P->remote()->row_begin(i - beg); a; ++a) r += a.value();
            if (std::abs(r - (1 - 2.0 / 3 * sum / d)) > 1e-5) ++wrong;
            if (dropped < 0) ++changed;
        }

        check(comm, wrong == 0, name + (distribute ? ", distributed lumping" : ", diagonal lumping"));
        check(comm, comm.reduce(MPI_SUM, static_cast<ptrdiff_t>(changed)) > 100, name + ": nothing to lump");
    }
}

template <class B>
struct solver_type {
    typedef amgcl::mpi::make_solver<
        amgcl::mpi::amg<
            B,
            amgcl::runtime::mpi::coarsening::wrapper<B>,
            amgcl::runtime::mpi::relaxation::wrapper<B>,
            amgcl::runtime::mpi::direct::solver<typename B::value_type>,
            amgcl::runtime::mpi::partition::wrapper<B>
            >,
        amgcl::runtime::mpi::solver::wrapper<B>
        > type;
};

// Solves the problem, rebuilds the hierarchy for a scaled matrix, and solves again.
template <class B, class Matrix>
static size_t solve(amgcl::mpi::communicator comm, const Matrix &A, const Matrix &A2,
        const ptree &prm, const std::string &name, size_t max_iters)
{
    typedef typename solver_type<B>::type Solver;
    typedef typename amgcl::math::rhs_of<typename B::value_type>::type rhs_type;

    const ptrdiff_t n = amgcl::backend::rows(A);
    Solver S(comm, A, prm);

    std::vector<rhs_type> f(n, amgcl::math::constant<rhs_type>(1.0)), x(n, amgcl::math::zero<rhs_type>()), r(n);

    size_t iters = 0, iters2 = 0;
    double error, error2, norm;
    std::tie(iters, error) = S(f, x);

    amgcl::mpi::inner_product dot(comm);
    norm = std::sqrt(std::abs(dot(f, f)));
    amgcl::backend::residual(f, S.system_matrix(), x, r);
    const double res = std::sqrt(std::abs(dot(r, r))) / norm;

    // The second rebuild reuses the patterns saved by the first one.
    S.precond().rebuild(A);
    S.precond().rebuild(A2);

    std::fill(x.begin(), x.end(), amgcl::math::zero<rhs_type>());
    std::tie(iters2, error2) = S(f, x);
    amgcl::backend::residual(f, S.system_matrix(), x, r);
    const double res2 = std::sqrt(std::abs(dot(r, r))) / norm;

    if (comm.rank == 0)
        std::cout << name << ": " << iters << " (" << res << "), rebuilt: "
            << iters2 << " (" << res2 << ")" << std::endl;

    // The rebuilt hierarchy is the same up to the rounding errors. Those change
    // the length of a long CG run by several iterations: so does a relative
    // perturbation of the matrix by 1e-15.
    const size_t diff = std::max(iters, iters2) - std::min(iters, iters2);
    check(comm, res < 1e-6 && res2 < 1e-6 && iters <= max_iters &&
            diff <= std::max<size_t>(1, iters / 10), name);

    return iters;
}

template <class V>
static std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<V>>
scaled(std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<V>> A, double s) {
    for(auto &v : std::get<3>(A)) v = s * v;
    return A;
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator comm(MPI_COMM_WORLD);

    typedef amgcl::static_matrix<double, 2, 2> Block2;
    typedef amgcl::static_matrix<double, 3, 3> Block3;

    auto strip = [&](ptrdiff_t n, int r) { return n * r / comm.size; };

    // Same strong connections as in the shared memory.
    for(double eps : {1e-3, 1e-4, 0.0}) {
        const std::string name = "eps = " + std::to_string(eps);

        auto p = convection(24, eps);
        same_strength(comm, p, 1, name, eps == 0);
        same_mis2(comm, p, 1, name);

        problem<Block2> b;
        b.n = p.n; b.ptr = p.ptr; b.col = p.col;
        for(double v : p.val) {
            b.val.push_back(v * amgcl::math::identity<Block2>());
            b.val.back()(0,1) = 0.1 * v;
        }
        same_strength(comm, b, 1, name + ", block values", eps == 0);
        same_mis2(comm, b, 1, name + ", block values");

        problem<double> q;
        q.n = 2 * p.n; q.ptr.push_back(0);
        for(ptrdiff_t i = 0; i < p.n; ++i) {
            for(int k = 0; k < 2; ++k) {
                for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                    q.col.push_back(2 * p.col[j] + k);
                    q.val.push_back(p.val[j] * (k + 1));
                }
                q.ptr.push_back(q.col.size());
            }
        }
        same_strength(comm, q, 2, name + ", pointwise", eps == 0);
        same_mis2(comm, q, 2, name + ", pointwise");
    }

    {
        // Some of the elements are only stored in one of the rows.
        auto p = convection(24, 1e-4);
        problem<double> q;
        q.n = p.n; q.ptr.push_back(0);
        for(ptrdiff_t i = 0; i < p.n; ++i) {
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                if (p.col[j] > i && (i + p.col[j]) % 3 == 0) continue;
                q.col.push_back(p.col[j]);
                q.val.push_back(p.val[j]);
            }
            q.ptr.push_back(q.col.size());
        }
        same_strength(comm, q, 1, "missing elements");
        same_mis2(comm, q, 1, "missing elements");
    }

    {
        problem<double> p;
        p.n = convection_diffusion(16, 1e4, true, p.ptr, p.col, p.val);
        lumping(comm, p, "Pe = 1e4");
    }

    // Options for the strength of connection.
    for(double peclet : {10.0, 1e4}) {
        problem<double> p;
        p.n = convection_diffusion(24, peclet, true, p.ptr, p.col, p.val);
        auto A = p.rows(strip(p.n, comm.rank), strip(p.n, comm.rank + 1));

        size_t iters[5];
        for(int type : {0, 1, 2, 3, 4}) {
            ptree prm;
            prm.put("precond.coarse_enough", 50);
            prm.put("precond.allow_rebuild", true);
            prm.put("precond.coarsening.type", "smoothed_aggregation");
            // The symmetrized strength is the default.
            if (type == 0) prm.put("precond.coarsening.aggr.symmetrize", false);
            if (type == 2 || type == 3) prm.put("precond.coarsening.aggr.eps_signed", 0.32);
            if (type == 3) prm.put("precond.coarsening.distributed_lumping", true);
            if (type == 4) prm.put("precond.coarsening.aggr.mis2", true);
            prm.put("precond.relax.type", "ilu0");
            prm.put("solver.type", "bicgstab");
            const char *name[] = {", not symmetrized", ", symmetrized strength", ", signed strength", ", signed strength, distributed lumping", ", mis2"};
            iters[type] = solve<Backend>(comm, A, scaled(A, 2), prm, "Pe = " + std::to_string(peclet) + name[type], 40);
        }
        check(comm, iters[1] < iters[0], "symmetrized strength should help");
        check(comm, iters[2] < iters[0], "signed strength should help");
    }

    // Same operators as in the shared memory.
    for(double eps : {1.0, 1e-2, 0.0}) {
        auto p = convection(24, eps);
        same_as_serial(comm, p);

        problem<Block2> b;
        b.n = p.n; b.ptr = p.ptr; b.col = p.col;
        for(size_t j = 0; j < p.val.size(); ++j) {
            Block2 v = p.val[j] * amgcl::math::identity<Block2>();
            v(0,1) += 0.1 * p.val[j] * std::sin(1.0 * j);
            v(1,0) += 0.1 * p.val[j] * std::cos(3.0 * j);
            b.val.push_back(v);
        }
        same_as_serial(comm, b);
    }

    if (comm.size == 1) {
        auto p = convection(24, 1e-2);
        amgcl::backend::crs<double> G(p.rows(0, p.n));
        amgcl::mpi::distributed_matrix<Backend> D(comm, G, p.n);
        auto S = amgcl::coarsening::ruge_stuben<Backend>().transfer_operators(G);
        auto T = amgcl::mpi::coarsening::ruge_stuben<Backend>().transfer_operators(D);
        check(comm, difference(*std::get<0>(T), *std::get<0>(S), 0) == 0, "ruge_stuben: P");
        check(comm, difference(*std::get<1>(T), *std::get<1>(S), 0) == 0, "ruge_stuben: R");
    }

    // Convergence with each of the coarsenings and rebuild.
    for(double eps : {1.0, 1e-6}) {
        auto p = convection(100, eps);
        auto A = p.rows(strip(p.n, comm.rank), strip(p.n, comm.rank + 1));

        for(std::string c : {"ruge_stuben", "aggregation", "smoothed_aggregation", "smoothed_aggr_emin", "lair"}) {
            if (eps < 1 && c != "ruge_stuben" && c != "lair") continue;

            for(std::string relax : {"damped_jacobi", "gauss_seidel", "ilu0"}) {
                ptree prm;
                prm.put("precond.coarse_enough", 100);
                prm.put("precond.allow_rebuild", true);
                prm.put("precond.coarsening.type", c);
                prm.put("precond.relax.type", relax);
                prm.put("solver.type", "bicgstab");
                solve<Backend>(comm, A, scaled(A, 2), prm,
                        c + "/" + relax + ", eps = " + std::to_string(eps),
                        c == "aggregation" ? 40 : 25);
            }
        }
    }

    // Reduction-based method with its own relaxation.
    for(double eps : {1e-2, 1e-6}) {
        auto p = convection(100, eps);
        auto A = p.rows(strip(p.n, comm.rank), strip(p.n, comm.rank + 1));

        for(bool merge : {false, true}) {
            ptree prm;
            prm.put("precond.coarse_enough", 100);
            prm.put("precond.allow_rebuild", true);
            prm.put("precond.npre", 0);
            prm.put("precond.coarsening.type", "lair");
            prm.put("precond.coarsening.drop_r", 0.05);
            prm.put("precond.coarsening.drop_a", 0.01);
            prm.put("precond.relax.type", "fc_jacobi");
            prm.put("precond.repart.enable", merge);
            prm.put("precond.repart.min_per_proc", 100000);
            prm.put("precond.repart.shrink_ratio", 2);
            prm.put("solver.type", "bicgstab");
            solve<Backend>(comm, A, scaled(A, 2), prm,
                    std::string("lair/fc_jacobi") + (merge ? ", merged domains" : "") +
                    ", eps = " + std::to_string(eps), 15);

            // The coarsening does not provide the C/F splitting.
            if (merge) continue;
            prm.get_child("precond").erase("coarsening");
            prm.put("precond.coarsening.type", "smoothed_aggregation");
            bool thrown = false;
            try {
                solver_type<Backend>::type S(comm, A, prm);
            } catch(const std::runtime_error&) {
                thrown = true;
            }
            check(comm, thrown, "smoothed_aggregation/fc_jacobi");
        }
    }

    // Energy minimization should not remove columns from the prolongation: some
    // of the points here have strong connections to their neighbors, while none
    // of the neighbors is strongly connected to the point. Pairs of points that
    // are not connected to anything else have the same problem.
    for(bool recirculating : {false, true}) {
        for(double peclet : {0.3, 1.0}) {
            for(int pairs : {0, 20}) {
                problem<double> p;
                p.n = convection_diffusion(24, peclet, recirculating, p.ptr, p.col, p.val);
                for(int i = 0; i < pairs; ++i, p.n += 2) {
                    for(int k = 0; k < 2; ++k) {
                        p.col.push_back(p.n);
                        p.col.push_back(p.n + 1);
                        p.val.push_back(k == 0 ? 2 : -1);
                        p.val.push_back(k == 0 ? -1 : 2);
                        p.ptr.push_back(p.col.size());
                    }
                }
                auto A = p.rows(strip(p.n, comm.rank), strip(p.n, comm.rank + 1));

                ptree prm;
                prm.put("precond.coarse_enough", 50);
                prm.put("precond.allow_rebuild", true);
                prm.put("precond.coarsening.type", "smoothed_aggr_emin");
                prm.put("precond.relax.type", "spai0");
                prm.put("solver.type", "bicgstab");
                solve<Backend>(comm, A, scaled(A, 2), prm,
                        "smoothed_aggr_emin, Pe = " + std::to_string(peclet) +
                        (recirculating ? ", recirculating" : "") + (pairs ? ", pairs" : ""), 40);
            }
        }
    }

    // Near null-space vectors with the scalar and the block-valued backends.
    {
        std::vector<double> coo;
        const int m = 9;
        auto p = elasticity(m, coo);

        // The preconditioner has to be positive definite for CG, and hence the
        // eigenvalues of (M A) for the smoother should be less than 2. The
        // largest one is 2.15 here for the scalar SPAI0 (0.75 with the blocks),
        // and 2.22 for the damped Jacobi with the default damping of 0.72.
        auto smoother = [](ptree &prm, bool blocks) {
            if (blocks) {
                prm.put("precond.relax.type", "spai0");
            } else {
                prm.put("precond.relax.type", "damped_jacobi");
                prm.put("precond.relax.damping", 0.5);
            }
        };
        const ptrdiff_t nb = p.n / 3, beg = strip(nb, comm.rank), end = strip(nb, comm.rank + 1);

        auto A = p.rows(3 * beg, 3 * end);

        std::vector<double> B;
        std::vector<double> c(coo.begin() + 3 * beg, coo.begin() + 3 * end);

        for(std::string type : {"aggregation", "smoothed_aggregation", "smoothed_aggr_emin"}) {
            size_t iters[2][2];
            for(int modes : {0, 1}) {
                ptree prm;
                prm.put("precond.coarse_enough", 300);
                prm.put("precond.allow_rebuild", true);
                prm.put("precond.coarsening.type", type);
                prm.put("precond.coarsening.aggr.eps_strong", 0.0);
                prm.put("solver.type", "cg");
                prm.put("solver.maxiter", 300);

                ptree bprm = prm;
                smoother(prm,  false);
                smoother(bprm, true);
                prm.put("precond.coarsening.aggr.block_size", 3);

                if (modes) {
                    B.clear();
                    const int nv = amgcl::mpi::coarsening::rigid_body_modes(comm, 3, c, B);
                    for(ptree *q : {&prm, &bprm}) {
                        q->put("precond.coarsening.aggr.block_size", 3);
                        q->put("precond.coarsening.aggr.nullspace.cols", nv);
                        q->put("precond.coarsening.aggr.nullspace.rows", 3 * (end - beg));
                        q->put("precond.coarsening.aggr.nullspace.B", B.data());
                    }
                }

                std::string name = "elasticity, " + type + (modes ? ", rigid body modes" : "");

                iters[0][modes] = solve<Backend>(comm, A, scaled(A, 2), prm, name + ", scalar", 80);

                auto A2 = scaled(A, 2);
                iters[1][modes] = solve< amgcl::backend::builtin<Block3> >(comm,
                        amgcl::adapter::block_matrix<Block3>(A),
                        amgcl::adapter::block_matrix<Block3>(A2),
                        bprm, name + ", blocks", 100);
            }
            check(comm, iters[0][1] < iters[0][0], type + ": rigid body modes should help");
            check(comm, iters[1][1] < iters[1][0], type + ": rigid body modes should help (blocks)");

            // The modes should follow the matrix rows when the domains are merged.
            for(bool blocks : {false, true}) {
                size_t iters[2];
                for(int merge : {0, 1}) {
                    B.clear();
                    const int nv = amgcl::mpi::coarsening::rigid_body_modes(comm, 3, c, B);

                    ptree prm;
                    prm.put("precond.coarse_enough", 20);
                    prm.put("precond.allow_rebuild", true);
                    prm.put("precond.repart.enable", merge > 0);
                    prm.put("precond.repart.min_per_proc", 100000);
                    prm.put("precond.repart.shrink_ratio", 2);
                    prm.put("precond.coarsening.type", type);
                    prm.put("precond.coarsening.aggr.eps_strong", 0.0);
                    prm.put("precond.coarsening.aggr.block_size", 3);
                    prm.put("precond.coarsening.aggr.nullspace.cols", nv);
                    prm.put("precond.coarsening.aggr.nullspace.rows", 3 * (end - beg));
                    prm.put("precond.coarsening.aggr.nullspace.B", B.data());
                    smoother(prm, blocks);
                    prm.put("solver.type", "cg");
                    prm.put("solver.maxiter", 300);

                    const std::string name = "elasticity, " + type +
                        (blocks ? ", blocks" : ", scalar") + (merge ? ", merged domains" : "");

                    auto A2 = scaled(A, 2);
                    iters[merge] = blocks
                        ? solve< amgcl::backend::builtin<Block3> >(comm,
                                amgcl::adapter::block_matrix<Block3>(A),
                                amgcl::adapter::block_matrix<Block3>(A2), prm, name, 80)
                        : solve<Backend>(comm, A, A2, prm, name, 80);
                }
                check(comm, iters[1] <= iters[0] + iters[0] / 5 + 1, type + ": merged domains");
            }

            // The aggregates do not depend on the partitioning here, and so
            // neither does the convergence.
            for(int modes : {0, 1}) {
                std::vector<double> gB;
                int nv = 0;
                if (modes) {
                    B.clear();
                    nv = amgcl::mpi::coarsening::rigid_body_modes(comm, 3, c, B);
                    amgcl::coarsening::rigid_body_modes(3, coo, gB);
                }

                ptree prm;
                prm.put("precond.coarse_enough", 20);
                prm.put("precond.coarsening.type", type);
                prm.put("precond.coarsening.aggr.eps_strong", 0.0);
                prm.put("precond.coarsening.aggr.block_size", 3);
                prm.put("precond.coarsening.aggr.mis2", true);
                smoother(prm, false);
                prm.put("solver.type", "cg");

                ptree sprm = prm; // Has the modes in another place.
                if (modes) {
                    sprm.put("precond.coarsening.nullspace.cols", nv);
                    sprm.put("precond.coarsening.nullspace.rows", p.n);
                    sprm.put("precond.coarsening.nullspace.B", gB.data());
                }

                std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
                size_t serial, distributed;
                double error;

                amgcl::make_solver<
                    amgcl::amg<Backend, amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper>,
                    amgcl::runtime::solver::wrapper<Backend>
                    > S(p.rows(0, p.n), sprm);
                std::tie(serial, error) = S(f, x);

                if (modes) {
                    prm.put("precond.coarsening.aggr.nullspace.cols", nv);
                    prm.put("precond.coarsening.aggr.nullspace.rows", 3 * (end - beg));
                    prm.put("precond.coarsening.aggr.nullspace.B", B.data());
                }

                std::vector<double> y(3 * (end - beg), 0.0);
                solver_type<Backend>::type D(comm, A, prm);
                f.resize(y.size());
                std::tie(distributed, error) = D(f, y);

                double diff = 0, norm = 0;
                for(size_t i = 0; i < y.size(); ++i) diff = std::max(diff, std::abs(y[i] - x[3 * beg + i]));
                for(double v : x) norm = std::max(norm, std::abs(v));

                if (comm.rank == 0)
                    std::cout << "elasticity, " << type << ", mis2" << (modes ? ", rigid body modes" : "")
                        << ": " << distributed << " (shared memory: " << serial << ")" << std::endl;

                check(comm, distributed <= serial + 1 && serial <= distributed + 1 && diff < 1e-6 * norm,
                        type + ": should be the same as in the shared memory");
            }
        }
    }

    return failed;
}
