#ifndef AMGCL_BACKEND_HOST_BATCH_HPP
#define AMGCL_BACKEND_HOST_BATCH_HPP

#include <amgcl/backend/builtin.hpp>
#include <amgcl/relaxation/detail/level_schedule.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <type_traits>
#include <vector>

namespace amgcl { namespace backend {

/// Independent dense RHS lanes, interleaved by row. Supply immutable CSR.
/// K is a small compile-time width, typically 4 or 8 in FP64.
template<unsigned K, class T=double, class Col=ptrdiff_t, class Ptr=ptrdiff_t>
struct host_batch {
    static_assert(K && std::is_floating_point<T>::value, "expected positive real batch width");
    using matrix=crs<T,Col,Ptr>;
    using vector=std::vector<T>;

    // An approximate number of matrix terms times RHS count per worker.
    explicit host_batch(size_t grain=32768) : grain(grain) {
        precondition(grain>0,"empty host batch grain");
    }

    void product(const matrix &A,const vector &x,vector &y,T alpha=1,T beta=0) const {
        precondition(&x!=&y && fits(x,A.ncols) && fits(y,A.nrows),"invalid batch product");
        rows(A,[&](size_t i) {
            T s[K]={};
            accumulate(A,i,x.data(),s);
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (unsigned k=0;k<K;++k)
                y[K*i+k]=alpha*s[k]+(beta==0 ? T(0) : beta*y[K*i+k]);
        });
    }

    void residual(const matrix &A,const vector &b,const vector &x,vector &r) const {
        precondition(&x!=&r && fits(x,A.ncols) && fits(b,A.nrows) &&
                fits(r,A.nrows),"invalid batch residual");
        rows(A,[&](size_t i) {
            T s[K]={};
            accumulate(A,i,x.data(),s);
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (unsigned k=0;k<K;++k) r[K*i+k]=b[K*i+k]-s[k];
        });
    }

    /// Sum squared residuals in double precision per lane, without storing r.
    std::array<double,K> residual_squares(const matrix &A,const vector &b,
            const vector &x) const {
        return squares<false>(A,b,x,nullptr,nullptr,T(0));
    }

    /// Return squared residuals at x and form the next iterate in next.
    /// Keep x when the stopping test passes, otherwise swap x and next.
    std::array<double,K> jacobi_check(const matrix &A,const vector &inv,
            const vector &b,const vector &x,vector &next,T omega) const {
        precondition(A.nrows==A.ncols && inv.size()==A.nrows &&
                next.size()==x.size() && &next!=&x && &next!=&b &&
                &next!=&inv && std::isfinite(omega),"invalid batch Jacobi check");
        return squares<true>(A,b,x,inv.data(),next.data(),omega);
    }

private:
    template<bool Update>
    std::array<double,K> squares(const matrix &A,const vector &b,const vector &x,
            const T *inv,T *next,T omega) const {
        precondition(fits(x,A.ncols) && fits(b,A.nrows),"invalid batch norm");
        using sums=std::array<double,K>;
        std::vector<sums> partial(workers(work(A)),sums{});
        team(work(A),[&](int id,int nt) {
            sums local{};
            const size_t end=boundary(A,id+1,nt);
            for (auto i=boundary(A,id,nt);i<end;++i) {
                T s[K]={};
                accumulate(A,i,x.data(),s);
                for (unsigned k=0;k<K;++k) {
                    const T delta=b[K*i+k]-s[k];
                    if (Update) next[K*i+k]=x[K*i+k]+(omega*inv[i])*delta;
                    const double r=delta;
                    local[k]+=r*r;
                }
            }
            partial[id]=local;
        });
        sums total{};
        for (const auto &p : partial)
            for (unsigned k=0;k<K;++k) total[k]+=p[k];
        return total;
    }

public:
    /// inv contains one inverse diagonal per matrix row, not per RHS lane.
    /// The caller supplies a separate scratch vector of the same size as x.
    void jacobi(const matrix &A,const vector &inv,const vector &b,vector &x,
                vector &tmp,unsigned steps,T omega) const {
        jacobi_impl<false>(A,inv,b,x,tmp,steps,omega);
    }

    /// Start from zero without reading x or applying A to the zero vector.
    /// With zero steps the result is the zero initial guess.
    void jacobi_zero(const matrix &A,const vector &inv,const vector &b,vector &x,
                vector &tmp,unsigned steps,T omega) const {
        jacobi_impl<true>(A,inv,b,x,tmp,steps,omega);
    }

private:
    template<bool Zero>
    void jacobi_impl(const matrix &A,const vector &inv,const vector &b,vector &x,
                vector &tmp,unsigned steps,T omega) const {
        precondition(A.nrows==A.ncols && fits(b,A.nrows) && x.size()==b.size() &&
                tmp.size()==b.size() && inv.size()==A.nrows && &x!=&b && &x!=&tmp &&
                &b!=&tmp && &x!=&inv && &tmp!=&inv && std::isfinite(omega),
                "invalid batch Jacobi");
        if (!steps || !A.nrows) {
            if (Zero) std::fill(x.begin(),x.end(),T(0));
            return;
        }
        team(work(A),[&](int id,int nt) {
            const size_t beg=boundary(A,id,nt), end=boundary(A,id+1,nt);
            T *in=x.data(), *out=tmp.data();
            if (Zero) {
                for (size_t i=beg;i<end;++i) {
                    const T d=omega*inv[i];
                    for (unsigned k=0;k<K;++k) out[K*i+k]=d*b[K*i+k];
                }
                std::swap(in,out);
                if (nt>1 && steps>1) {
#pragma omp barrier
                }
            }
            for (unsigned j=Zero ? 1 : 0;j<steps;++j) {
                for (size_t i=beg;i<end;++i) {
                    T s[K]={};
                    accumulate(A,i,in,s);
                    const T d=omega*inv[i];
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(_MSC_VER)
#pragma omp simd
#endif
                    for (unsigned k=0;k<K;++k)
                        out[K*i+k]=in[K*i+k]+d*(b[K*i+k]-s[k]);
                }
                std::swap(in,out);
                if (nt>1 && j+1<steps) {
#pragma omp barrier
                }
            }
        });
        if (steps%2) x.swap(tmp);
    }

public:
    /// In-place application of existing strict lower/upper factors and
    /// inverse upper diagonal. Factors must outlive this schedule.
    class triangular {
        using levels=amgcl::relaxation::detail::level_schedule;
        const matrix &L, &U;
        const vector &D;
        std::unique_ptr<levels> forward, backward;
        int threads;

        size_t stride=0;

        // The common divisor of all dependency distances partitions both
        // factors into independent residue classes, including partial strips.
        void inspect(const matrix &A) {
            for (size_t i=0;i<A.nrows && stride!=1;++i)
                for (auto j=A.ptr[i]; j<A.ptr[i+1] && stride!=1; ++j) {
                    const size_t c=A.col[j];
                    size_t distance=c>i ? c-i : i-c;
                    while(distance) {
                        size_t r=stride%distance;
                        stride=distance;
                        distance=r;
                    }
                }
        }

        void strip(T *x,size_t id,size_t nt) const {
            const size_t lo=(stride/nt)*id+(std::min)(id,stride%nt);
            const size_t hi=lo+stride/nt+(id<stride%nt);
            for(size_t i=0;i<L.nrows;i+=stride) {
                const size_t end=(std::min)(i+hi,L.nrows);
                for(size_t r=i+lo;r<end;++r) row(L,r,x,true);
            }
            size_t i=((U.nrows-1)/stride)*stride;
            for(;;i-=stride) {
                const size_t end=(std::min)(i+hi,U.nrows);
                for(size_t r=end;r>i+lo;) row(U,--r,x,false);
                if(!i) break;
            }
        }

        static const matrix& check(const matrix &A,bool lower) {
            precondition(A.nrows==A.ncols && A.nrows>0,"invalid triangular shape");
            for (size_t i=0;i<A.nrows;++i)
                for (auto j=A.ptr[i]; j<A.ptr[i+1]; ++j) {
                    const size_t c=A.col[j];
                    precondition(c<A.nrows && (lower ? c<i : c>i),
                            "expected strict triangular factors");
                }
            return A;
        }

        void row(const matrix &A,size_t i,T *x,bool lower) const {
            T *dst=x+K*i;
            for (auto j=A.ptr[i]; j<A.ptr[i+1]; ++j) {
                const T a=A.val[j], *src=x+K*size_t(A.col[j]);
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(_MSC_VER)
#pragma omp simd
#endif
                for (unsigned k=0;k<K;++k) dst[k]-=a*src[k];
            }
            if (!lower) {
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(_MSC_VER)
#pragma omp simd
#endif
                for (unsigned k=0;k<K;++k) dst[k]*=D[i];
            }
        }

        void sweep(const matrix &A,const levels &schedule,T *x,
                bool lower,int id,int nt) const {
            for (ptrdiff_t l=0;l<schedule.size();++l) {
                auto range=schedule.split(l,id,nt);
                for (auto p=range.first;p<range.second;++p) {
                    auto block=schedule[p];
                    for (ptrdiff_t j=0;j<block.second;++j)
                        row(A,block.first+(lower ? j : block.second-1-j),x,lower);
                }
#pragma omp barrier
            }
        }

    public:
        /// Optional level_grain sets the minimum average lane-weighted
        /// rows plus nonzeros per worker per synchronized level.
        triangular(const matrix &lower,const matrix &upper,const vector &inv,
                   size_t grain=32768,bool independent=false,size_t level_grain=0)
            : L(check(lower,true)), U(check(upper,false)), D(inv), threads(1)
        {
            precondition(grain && L.nrows==U.nrows && D.size()==L.nrows,
                    "invalid batch factors");
            threads=host_batch(grain).workers(work(L)+work(U));
            if (threads>1 && independent) {
                inspect(L);
                inspect(U);
                if (!stride) stride=L.nrows;
                if (stride>=size_t(threads)) return;
                stride=0;
            }
            if (threads>1) {
                forward.reset(new levels(L,true,threads));
                // Both directions must amortize their level barriers.
                // Independent strips have already returned above.
                const double per_level=double(level_grain)*threads;
                if (forward->pays_off(work(L),threads) &&
                        work(L)>=per_level*forward->size())
                    backward.reset(new levels(U,false,threads));
                if (!backward || !backward->pays_off(work(U),threads) ||
                        work(U)<per_level*backward->size()) {
                    threads=1;
                    forward.reset();
                    backward.reset();
                } else {
                    forward->balance(L);
                    backward->balance(U);
                }
            }
        }

        int team_size() const { return threads; }

        void solve(vector &x) const {
            precondition(&x!=&D && fits(x,L.nrows),"invalid triangular RHS");
            if (threads==1 || available()==1) {
                for (size_t i=0;i<L.nrows;++i) row(L,i,x.data(),true);
                for (size_t i=U.nrows;i-->0;) row(U,i,x.data(),false);
            } else {
#ifdef _OPENMP
                int nt=(std::min)(threads,available());
#pragma omp parallel num_threads(nt)
                {
                    const int id=omp_get_thread_num(), count=omp_get_num_threads();
                    if (stride) strip(x.data(),id,count);
                    else {
                        sweep(L,*forward,x.data(),true,id,count);
                        sweep(U,*backward,x.data(),false,id,count);
                    }
                }
#endif
            }
        }
    };

private:
    size_t grain;
    static bool fits(const vector &x,size_t n) {
        return x.size()%K==0 && x.size()/K==n;
    }
    static double work(const matrix &A) {return K*(double(A.nrows)+A.nnz);}
    static int available() {
#ifdef _OPENMP
        return omp_in_parallel() ? 1 : omp_get_max_threads();
#else
        return 1;
#endif
    }
    int workers(double cost) const {
        return int((std::max)(1.,(std::min)(double(available()),cost/grain)));
    }
    template<class F>
    void team(double cost,F body) const {
#ifdef _OPENMP
        int nt=workers(cost);
        if (nt>1) {
#pragma omp parallel num_threads(nt)
            { body(omp_get_thread_num(),omp_get_num_threads()); }
            return;
        }
#endif
        body(0,1);
    }
    static size_t boundary(const matrix &A,int id,int nt) {
        if (!id) return 0;
        if (id==nt) return A.nrows;
        const size_t total=A.nrows+A.nnz;
        const size_t aim=(total/nt)*id+(total%nt)*id/nt;
        size_t lo=0,hi=A.nrows;
        while (lo<hi) {
            const auto i=lo+(hi-lo)/2;
            if (size_t(A.ptr[i])+i<aim) lo=i+1;
            else hi=i;
        }
        return lo;
    }
    template<class F>
    void rows(const matrix &A,F body) const {
        team(work(A),[&](int id,int nt) {
            auto end=boundary(A,id+1,nt);
            for (auto i=boundary(A,id,nt);i<end;++i) body(i);
        });
    }
    static void accumulate(const matrix &A,size_t i,const T *x,T *s) {
        for (auto j=A.ptr[i];j<A.ptr[i+1];++j) {
            const T a=A.val[j], *src=x+K*size_t(A.col[j]);
#if defined(_OPENMP) && _OPENMP >= 201307 && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (unsigned k=0;k<K;++k) s[k]+=a*src[k];
        }
    }
};

}}
#endif
