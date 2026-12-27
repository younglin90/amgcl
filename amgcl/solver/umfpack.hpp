#ifndef AMGCL_SOLVER_UMFPACK_HPP
#define AMGCL_SOLVER_UMFPACK_HPP

#include <amgcl/backend/builtin.hpp>
#include <umfpack.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace amgcl { namespace solver {

/// Optional FP64 sparse LU for nonsymmetric host systems, including zero
/// diagonal entries. Pass sorted CSR with unique columns. The factors own
/// the matrix copy needed for iterative refinement. No SPD assumption.
class umfpack {
    using indices = std::vector<int>;
    using values = std::vector<double>;
    struct symbolic_free {
        void operator()(void *p) const { umfpack_di_free_symbolic(&p); }
    };
    struct numeric_free {
        void operator()(void *p) const { umfpack_di_free_numeric(&p); }
    };
    using symbolic_ptr=std::unique_ptr<void,symbolic_free>;
    using numeric_ptr=std::unique_ptr<void,numeric_free>;
    indices ptr,col;
    values val;
    symbolic_ptr symbolic;
    numeric_ptr numeric;

    static void check(int status,const char *stage) {
        if(status!=UMFPACK_OK)
            throw std::runtime_error(std::string("UMFPACK ")+stage+" status "+std::to_string(status));
    }

public:
    enum update { unchanged, refactored, analyzed };

    template<class C,class P>
    explicit umfpack(const backend::crs<double,C,P> &A) { set_matrix(A); }

    template<class C,class P>
    update set_matrix(const backend::crs<double,C,P> &A) {
        const auto limit=(std::numeric_limits<int>::max)();
        precondition(A.nrows && A.nrows==A.ncols && A.nrows<=size_t(limit)
                && A.nnz && A.nnz<=size_t(limit) && A.ptr && A.val && A.col &&
                A.ptr[0]==0 && size_t(A.ptr[A.nrows])==A.nnz,"invalid UMFPACK matrix");
        const int n=static_cast<int>(A.nrows);
        for(int i=0;i<n;++i) {
            precondition(A.ptr[i]<=A.ptr[i+1] && size_t(A.ptr[i+1])<=A.nnz,"invalid row range");
            for(auto j=A.ptr[i];j<A.ptr[i+1];++j)
                precondition(size_t(A.col[j])<A.ncols && std::isfinite(A.val[j]) &&
                        (j==A.ptr[i] || A.col[j-1]<A.col[j]),"expected sorted finite CSR");
        }
        bool same=ptr.size()==A.nrows+1 && col.size()==A.nnz &&
            std::equal(ptr.begin(),ptr.end(),A.ptr) && std::equal(col.begin(),col.end(),A.col);
        if(same && std::equal(val.begin(),val.end(),A.val)) return unchanged;
        indices p,c;
        values a(A.val,A.val+A.nnz);
        symbolic_ptr next;
        void *handle=nullptr;
        if(!same) {
            p.assign(A.ptr,A.ptr+A.nrows+1);
            c.assign(A.col,A.col+A.nnz);
            // CSR(A) is CSC(transpose(A)). Solve with the transpose flag.
            int status=umfpack_di_symbolic(n,n,p.data(),c.data(),a.data(),&handle,nullptr,nullptr);
            next.reset(handle);
            check(status,"symbolic");
        }
        handle=nullptr;
        int status=umfpack_di_numeric(same ? ptr.data() : p.data(),same ? col.data() : c.data(),
                a.data(),same ? symbolic.get() : next.get(),&handle,nullptr,nullptr);
        numeric_ptr factor(handle);
        check(status,"numeric");
        // Commit only after a successful factorization, including on updates.
        if(!same) { ptr.swap(p); col.swap(c); symbolic.swap(next); }
        val.swap(a);
        numeric.swap(factor);
        return same ? refactored : analyzed;
    }

    void operator()(const values &rhs,values &x) const {
        precondition(numeric && rhs.size()+1==ptr.size(),"invalid UMFPACK RHS");
        for(double a:rhs) precondition(std::isfinite(a),"nonfinite UMFPACK RHS");
        values y(rhs.size());
        check(umfpack_di_solve(UMFPACK_At,ptr.data(),col.data(),val.data(),y.data(),
                    rhs.data(),numeric.get(),nullptr,nullptr),"solve");
        for(double a:y) precondition(std::isfinite(a),"nonfinite UMFPACK solution");
        x.swap(y);
    }
};

}}
#endif
