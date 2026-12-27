#ifndef AMGCL_BACKEND_HOST_OPERATOR_HPP
#define AMGCL_BACKEND_HOST_OPERATOR_HPP
#include <amgcl/backend/builtin_sell.hpp>
#include <algorithm>
#include <memory>
#include <limits>

namespace amgcl { namespace backend {

/// Read-only real operator for repeated products. Keep the CSR immutable.
/// The SELL copy is only built when explicitly selected or padding is small.
template<class Index=int32_t>
class host_operator {
public:
    typedef double value_type;
    typedef crs<double,Index,ptrdiff_t> matrix;
    enum format { automatic, native, weighted, sliced };
    explicit host_operator(std::shared_ptr<const matrix> p, format mode=automatic)
      : a(p), selected(mode) {
        precondition(bool(a),"null operator");
        const size_t n=rows(), nt=threads();
        const size_t chunk=sell<double>::chunk;
        if (selected==automatic) {
            selected=native;
            if (n>=2048 && nonzeros()) {
                size_t peak=0, padding=0;
                for (size_t i=0;i<n;i+=chunk) {
                    size_t width=0;
                    for (size_t j=i;j<(std::min)(n,i+chunk);++j)
                        width=(std::max)(width,size_t(a->ptr[j+1]-a->ptr[j]));
                    padding+=width*chunk;
                }
                for(size_t t=0;t<nt;++t)
                    peak=(std::max)(peak,size_t(a->ptr[n*(t+1)/nt]-a->ptr[n*t/nt]));
                if (peak>1.25*nonzeros()/nt) selected=weighted;
                else if (padding<1.08*nonzeros() && cols()<=size_t(INT32_MAX)) selected=sliced;
            }
        }
        if(selected==sliced) packed.reset(new sell<double>(*a));
    }
    format storage() const { return selected; }
    size_t rows() const { return a->nrows; }
    size_t cols() const { return a->ncols; }
    size_t nonzeros() const { return a->nnz; }
    size_t bytes() const { return backend::bytes(*a)+(packed ? packed->bytes() : 0); }

    // First-touch output on the same partitions as the weighted product.
    // Use a fixed, bound OpenMP team for locality across calls.
    std::shared_ptr<numa_vector<double>> create_output() const {
        auto y=std::make_shared<numa_vector<double>>(rows(),false);
        if (selected==weighted) partition([&](size_t i){ (*y)[i]=0; });
        else backend::clear(*y);
        return y;
    }

    template<class X,class Y>
    void product(double alpha,const X &x,double beta,Y &y) const {
        if(packed) backend::spmv(alpha,*packed,x,beta,y);
        else if(selected==weighted) apply(x,[&](size_t i,double sum) {
            y[i]=alpha*sum+(beta==0 ? 0 : beta*y[i]);
        });
        else backend::spmv(alpha,*a,x,beta,y);
    }
    template<class F,class X,class Y>
    void defect(const F &f,const X &x,Y &y) const {
        if(packed) backend::residual(f,*packed,x,y);
        else if(selected==weighted) apply(x,[&](size_t i,double sum){ y[i]=f[i]-sum; });
        else backend::residual(f,*a,x,y);
    }
private:
    std::shared_ptr<const matrix> a;
    format selected;
    std::unique_ptr<sell<double>> packed;
    static int threads() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }
    // Each partition owns complete rows. A unit cost per row distributes
    // empty rows even for very sparse off-rank products.
    size_t boundary(size_t t,size_t nt) const {
        if(t==0) return 0;
        if(t==nt) return rows();
        size_t l=0,h=rows(), w=rows()+nonzeros();
        size_t goal=(w/nt)*t+(w%nt)*t/nt;
        while(l<h) {
            const size_t mid=l+(h-l)/2;
            if(size_t(a->ptr[mid])+mid<goal) l=mid+1;
            else h=mid;
        }
        return l;
    }
    template<class F>
    void partition(F f) const {
#pragma omp parallel
        {
            int tid=0,nt=1;
#ifdef _OPENMP
            tid=omp_get_thread_num(); nt=omp_get_num_threads();
#endif
            const size_t end=boundary(tid+1,nt);
            for(size_t i=boundary(tid,nt);i<end;++i) f(i);
        }
    }
    template<class X,class Store>
    void apply(const X &x,Store store) const {
        partition([&](size_t i) {
            double sum=0;
            for(ptrdiff_t j=a->ptr[i];j<a->ptr[i+1];++j)
                sum+=a->val[j]*x[a->col[j]];
            store(i,sum);
        });
    }
};

template<class A,class I,class X,class B,class Y>
struct spmv_impl<A,host_operator<I>,X,B,Y> {
    static void apply(A alpha,const host_operator<I> &op,const X &x,B beta,Y &y) {
        op.product(alpha,x,beta,y);
    }
};
template<class I,class F,class X,class Y>
struct residual_impl<host_operator<I>,F,X,Y> {
    static void apply(const F &f,const host_operator<I> &op,const X &x,Y &y) {
        op.defect(f,x,y);
    }
};
}}
#endif
