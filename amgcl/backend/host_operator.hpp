#ifndef AMGCL_BACKEND_HOST_OPERATOR_HPP
#define AMGCL_BACKEND_HOST_OPERATOR_HPP
#include <amgcl/backend/builtin_sell.hpp>
#include <algorithm>
#include <memory>
#include <limits>
#ifdef __linux__
#include <unistd.h>
#endif

namespace amgcl { namespace backend {

/// Read-only real operator for repeated products. Keep the CSR immutable.
/// The SELL copy is only built when explicitly selected or padding is small.
template<class Index=int32_t>
class host_operator {
public:
    typedef double value_type;
    typedef crs<double,Index,ptrdiff_t> matrix;
    enum format { automatic, native, weighted, sliced, blocked };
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
        if ((mode==automatic && selected!=weighted && n>=128) || mode==blocked) {
            for (int d : {8,6,5,4,3,2}) if (dense_blocks(d)) {
                pack_blocks(d);
                selected=blocked;
                break;
            }
            precondition(mode!=blocked || width,"expected aligned dense blocks");
        }
        if(selected==sliced) packed.reset(new sell<double>(*a));
    }
    format storage() const { return selected; }
    size_t rows() const { return a->nrows; }
    size_t cols() const { return a->ncols; }
    size_t nonzeros() const { return a->nnz; }
    size_t bytes() const { return backend::bytes(*a)+offsets.size()*sizeof(size_t)+columns.size()*sizeof(Index)+values.size()*sizeof(double)+(packed ? packed->bytes() : 0); }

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
        if(width) block_apply(x,[&](size_t i,double sum){ y[i]=alpha*sum+(beta==0 ? 0 : beta*y[i]); });
        else if(packed) backend::spmv(alpha,*packed,x,beta,y);
        else if(selected==weighted) apply(x,[&](size_t i,double sum) {
            y[i]=alpha*sum+(beta==0 ? 0 : beta*y[i]);
        });
        else backend::spmv(alpha,*a,x,beta,y);
    }
    template<class F,class X,class Y>
    void defect(const F &f,const X &x,Y &y) const {
        if(width) block_apply(x,[&](size_t i,double sum){ y[i]=f[i]-sum; });
        else if(packed) backend::residual(f,*packed,x,y);
        else if(selected==weighted) apply(x,[&](size_t i,double sum){ y[i]=f[i]-sum; });
        else backend::residual(f,*a,x,y);
    }
private:
    std::shared_ptr<const matrix> a;
    format selected;
    std::unique_ptr<sell<double>> packed;
    size_t width=0, tile=1;
    std::vector<size_t> offsets;
    std::vector<Index> columns;
    std::vector<double> values;
    bool dense_blocks(size_t d) const {
        if(!nonzeros() || rows()%d || cols()%d || nonzeros()%(d*d)) return false;
        for(size_t i=0;i<rows();i+=d) {
            const auto len=a->ptr[i+1]-a->ptr[i];
            if(len%d) return false;
            for(size_t r=0;r<d;++r) {
                auto start=a->ptr[i+r];
                if(a->ptr[i+r+1]-start!=len) return false;
                for(ptrdiff_t j=0;j<len;++j) {
                    auto base=a->col[a->ptr[i]+j-j%d];
                    if(base%d || size_t(a->col[start+j])!=size_t(base)+j%d) return false;
                }
            }
        }
        return true;
    }
    void pack_blocks(size_t d) {
        width=d;
        offsets.reserve(rows()/d+1);
        columns.reserve(nonzeros()/(d*d));
        values.resize(nonzeros());
        offsets.push_back(0);
        for(size_t i=0;i<rows();i+=d) {
            for(auto j=a->ptr[i];j<a->ptr[i+1];j+=d) {
                const size_t base=columns.size()*d*d;
                columns.push_back(a->col[j]);
                for(size_t r=0;r<d;++r) {
                    auto p=a->val+a->ptr[i+r]+(j-a->ptr[i]);
                    // Adjacent lanes correspond to output components.
                    for (size_t k=0;k<d;++k) values[base+k*d+r]=p[k];
                }
            }
            offsets.push_back(columns.size());
        }
        long cache=32768;
#if defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE)
        long detected=sysconf(_SC_LEVEL1_DCACHE_SIZE);
        if(detected>0) cache=detected;
#endif
        const size_t bytes=sizeof(Index)+(d*d+d)*sizeof(double);
        tile=(std::max)(size_t(1),size_t(cache)/2/bytes);
    }
    template<class X,class Store>
    void block_apply(const X &x,Store store) const {
        switch(width) {
            case 2: return block_rows<2>(x,store);
            case 3: return block_rows<3>(x,store);
            case 4: return block_rows<4>(x,store);
            case 5: return block_rows<5>(x,store);
            case 6: return block_rows<6>(x,store);
            case 8: return block_rows<8>(x,store);
        }
    }
    template<size_t D,class X,class Store>
    void block_rows(const X &x,Store store) const {
#pragma omp parallel for schedule(static)
        for(ptrdiff_t i=0;i<ptrdiff_t(rows()/D);++i) {
            double sum[D]={};
            for(size_t t=offsets[i];t<offsets[i+1];t+=tile)
                for(size_t j=t;j<(std::min)(t+tile,offsets[i+1]);++j)
                    for(size_t k=0;k<D;++k) {
                        const double u=x[columns[j]+k];
                        const double *v=values.data()+(j*D+k)*D;
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(_MSC_VER)
#pragma omp simd
#endif
                        for(size_t r=0;r<D;++r) sum[r]+=v[r]*u;
                    }
            for(size_t r=0;r<D;++r) store(i*D+r,sum[r]);
        }
    }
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
