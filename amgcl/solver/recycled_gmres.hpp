#ifndef AMGCL_SOLVER_RECYCLED_GMRES_HPP
#define AMGCL_SOLVER_RECYCLED_GMRES_HPP
#include <Eigen/Eigenvalues>
#include <amgcl/solver/detail/scaled_norm.hpp>
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>
#include <tuple>

namespace amgcl { namespace solver {

/// Restarted, real double host GMRES in image-orthonormal coordinates.
/// With carry=false the deflation space only crosses restarts (GMRES-DR).
/// Carrying it across solves implements GCRO-DR with harmonic extraction
/// over the augmented search space. Right preconditioning may be flexible.
class recycled_gmres {
    typedef std::vector<double> vector;
    struct pair { vector u,c; };
    typedef std::vector<pair> space;
    space saved;
    unsigned m,k;
    bool carry;

    static double dot(const vector &a,const vector &b) {return backend::inner_product(a,b);}
    static void add(double a,const vector &u,vector &v) {backend::axpby(a,u,1.,v);}

    // Twice modified Gram-Schmidt, applying identical changes to U and
    // C=A U. The new image is also the next projected Arnoldi direction
    // after orthogonalization against the residual and preceding directions.
    static bool append(space &basis,pair v) {
        const double orig=detail::scaled_norm(v.c);
        for(int pass=0;pass<2;++pass) for(const auto &q:basis) {
            const double a=dot(v.c,q.c);
            add(-a,q.u,v.u); add(-a,q.c,v.c);
        }
        const double s=detail::scaled_norm(v.c);
        if (!(s>1e-13*orig && std::isfinite(s))) return false;
        for(size_t i=0;i<v.u.size();++i) {
            v.u[i]/=s; v.c[i]/=s;
            if (!std::isfinite(v.u[i])) return false;
        }
        basis.push_back(std::move(v));
        return true;
    }

    space extract(const space &basis) const {
        space out;
        if (!k || basis.empty()) return out;
        const int d=static_cast<int>(basis.size());
        const size_t n=basis.front().c.size();
        // (A U)^T(A U) g = theta (A U)^T U g. Since C^T C = I,
        // select the largest |1/theta|, retaining complex pairs together.
        Eigen::MatrixXd h(d,d);
        for(int i=0;i<d;++i) for(int j=0;j<d;++j) h(i,j)=dot(basis[i].c,basis[j].u);
        if (!h.allFinite()) return out;
        Eigen::EigenSolver<Eigen::MatrixXd> eig(h);
        if (eig.info()!=Eigen::Success) return out;
        const auto &lambda=eig.eigenvalues();
        const auto vectors=eig.eigenvectors();
        std::vector<int> order(d);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){
                return std::abs(lambda[i])>std::abs(lambda[j]);
                });
        for(int i:order) {
            if (lambda[i].imag()<0 || lambda[i]==std::complex<double>(0)) continue;
            const unsigned count=lambda[i].imag()==0 ? 1 : 2;
            if (out.size()+count>k) continue;
            const size_t initial=out.size();
            for(unsigned part=0;part<count;++part) {
                pair v{vector(n),vector(n)};
                for(int j=0;j<d;++j) {
                    double a=part ? vectors(j,i).imag() : vectors(j,i).real();
                    add(a,basis[j].u,v.u); add(a,basis[j].c,v.c);
                }
                if (!append(out,std::move(v))) { out.resize(initial); break; }
            }
            if(out.size()==k) break;
        }
        return out;
    }
public:
    recycled_gmres(unsigned restart=30,unsigned keep=5,bool carry=true)
      : m(restart), k(keep), carry(carry) {
        precondition(m>k && m<=unsigned((std::numeric_limits<int>::max)()),"invalid deflation dimensions");
    }
    void clear() {saved.clear();}
    size_t retained() const {return saved.size();}

    template<class Matrix,class Preconditioner>
    std::tuple<unsigned,double> operator()(const Matrix &A,const Preconditioner &P,
            const vector &b,vector &x,double tol=1e-8,unsigned maxiter=300) {
        const size_t n=b.size();
        precondition(n && backend::rows(A)==n && backend::cols(A)==n && x.size()==n &&
                &b!=&x && tol>0 && tol<1 && maxiter,"invalid recycled GMRES problem");
        const double norm=detail::scaled_norm(b);
        precondition(std::isfinite(norm),"nonfinite RHS");
        if (!norm) {backend::clear(x); return std::make_tuple(0u,0.);}
        space basis;
        if(carry) for(const auto &q:saved) if(q.u.size()==n) {
            pair v{q.u,vector(n)};
            backend::spmv(1.,A,v.u,0.,v.c);
            append(basis,std::move(v));
        }
        saved.clear();
        vector r(n);
        unsigned it=0;
        double rel=1;
        while(it<maxiter) {
            backend::residual(b,A,x,r);
            for(const auto &q:basis) {
                double a=dot(q.c,r);
                add(a,q.u,x); add(-a,q.c,r);
            }
            backend::residual(b,A,x,r);
            double s=detail::scaled_norm(r);
            if (s/norm<=tol) {rel=s/norm; break;}
            precondition(std::isfinite(s),"nonfinite residual");
            std::vector<vector> V;
            V.push_back(r);
            for(auto &z:V.back()) z/=s;
            const unsigned start=it;
            while(basis.size()<m && it<maxiter) {
                pair v{vector(n),vector(n)};
                P.apply(V.back(),v.u);
                backend::spmv(1.,A,v.u,0.,v.c);
                ++it;
                if(!append(basis,std::move(v))) break;
                const auto &q=basis.back();
                const double a=dot(q.c,r);
                add(a,q.u,x); add(-a,q.c,r);
                if (detail::scaled_norm(r)/norm<=tol) break;
                vector next=q.c;
                for(int pass=0;pass<2;++pass)
                    for(const auto &v:V) add(-dot(next,v),v,next);
                const double len=detail::scaled_norm(next);
                if (!(len>1e-13)) break;
                for(auto &z:next) z/=len;
                V.push_back(std::move(next));
            }
            backend::residual(b,A,x,r);
            rel=detail::scaled_norm(r)/norm;
            precondition(std::isfinite(rel),"nonfinite residual");
            if(rel<=tol || it==start || it==maxiter) break;
            basis=extract(basis);
        }
        if(carry) saved=extract(basis);
        return std::make_tuple(it,rel);
    }
};
}}
#endif
