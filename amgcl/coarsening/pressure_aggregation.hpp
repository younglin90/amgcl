#ifndef AMGCL_COARSENING_PRESSURE_AGGREGATION_HPP
#define AMGCL_COARSENING_PRESSURE_AGGREGATION_HPP

#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/coarsening/detail/drop.hpp>
#include <cmath>
#include <memory>
#include <type_traits>
#include <vector>

namespace amgcl { namespace coarsening {

/// Optional scalar pressure coarsening. Keep R = transpose(P) and preserve
/// P times the constant vector. Explicit near-nullspace bases are unsupported.
template<class Backend>
struct pressure_aggregation : smoothed_aggregation<Backend> {
    using base = smoothed_aggregation<Backend>;
    struct statistics {
        size_t coarse_nnz = 0, transfer_nnz = 0, dropped = 0, levels = 1;
        // Bounds for coarse_enough that would stop at the same level.
        size_t last_rows = 0, min_fine_rows = 0;
    };
    struct params : base::params {
        float drop = 0;
        std::shared_ptr<statistics> trace;
    };
    explicit pressure_aggregation(const params &p = params())
        : base(p), tol(p.drop), trace(p.trace)
    {
        static_assert(std::is_floating_point<typename Backend::value_type>::value,
                "pressure aggregation requires real scalar values");
        precondition(tol >= 0 && tol < 1, "invalid transfer drop tolerance");
        precondition(!tol || (!p.nullspace.cols && p.aggr.block_size == 1),
                "transfer dropping requires scalar constant modes");
    }

    template<class Matrix>
    std::tuple<std::shared_ptr<Matrix>, std::shared_ptr<Matrix>>
    transfer_operators(const Matrix &A) {
        auto P = base::prolongation(A);
        if (tol && P->nnz) {
            // Lump removed values into the largest coefficient of each row.
            using value_type = typename Backend::value_type;
            const ptrdiff_t n = P->nrows;
            auto Q = std::make_shared<Matrix>();
            Q->set_size(n, P->ncols, true);
            std::vector<ptrdiff_t> anchor(n, -1);
            std::vector<value_type> eps(n);
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n; ++i) {
                value_type peak = 0;
                const auto begin = P->ptr[i], end = P->ptr[i+1];
                for (auto j = begin; j < end; ++j) {
                    const auto a = std::abs(P->val[j]);
                    if (a > peak) {
                        peak = a;
                        anchor[i] = P->col[j];
                    }
                }
                eps[i] = tol * peak;
                ptrdiff_t count = 0;
                for (auto j = begin; j < end; ++j)
                    if (P->col[j] == anchor[i] || !(std::abs(P->val[j]) < eps[i]))
                        ++count;
                Q->ptr[i+1] = count;
            }
            const auto kept = Q->scan_row_sizes();
            if (kept < P->nnz) {
                Q->set_nonzeros(kept);
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t dst = Q->ptr[i], main = -1;
                    value_type removed = 0;
                    for (auto j = P->ptr[i]; j < P->ptr[i+1]; ++j) {
                        const auto c = P->col[j];
                        const auto v = P->val[j];
                        if (c == anchor[i] || !(std::abs(v) < eps[i])) {
                            if (c == anchor[i]) main = dst;
                            Q->col[dst] = c;
                            Q->val[dst++] = v;
                        } else {
                            removed += v;
                        }
                    }
                    if (main >= 0) Q->val[main] += removed;
                }
                // Reject cancellation of an anchor or loss of a coarse column.
                std::vector<bool> present(P->ncols, false);
                bool valid = Q->nnz < P->nnz;
                for (size_t i = 0; valid && i < Q->nrows; ++i)
                    for (auto j = Q->ptr[i]; j < Q->ptr[i+1]; ++j) {
                        valid = valid && std::isfinite(Q->val[j]) &&
                            (Q->col[j] != anchor[i] || Q->val[j] != 0);
                        if (Q->val[j] != 0) present[Q->col[j]] = true;
                    }
                if (valid && std::find(present.begin(), present.end(), false) == present.end()) {
                    if (trace) trace->dropped += P->nnz - Q->nnz;
                    P.swap(Q);
                }
            }
        }
        if (trace) trace->transfer_nnz += 2 * P->nnz;
        return std::make_tuple(P, transpose(*P));
    }

    using base::coarse_operator;
    template<class Matrix>
    std::shared_ptr<Matrix> coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R) const {
        auto C = base::coarse_operator(A,P,R);
        if (trace) {
            const size_t n = backend::rows(A);
            if (!trace->min_fine_rows || n < trace->min_fine_rows)
                trace->min_fine_rows = n;
            trace->last_rows = backend::rows(*C);
            trace->coarse_nnz += C->nnz;
            ++trace->levels;
        }
        return C;
    }

private:
    float tol;
    std::shared_ptr<statistics> trace;
};

}}
#endif
