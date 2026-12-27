#ifndef AMGCL_PRECONDITIONER_PRESSURE_COMMUTATOR_HPP
#define AMGCL_PRECONDITIONER_PRESSURE_COMMUTATOR_HPP
#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>

namespace amgcl { namespace preconditioner {

/// Approximate inverse of the positive Schur complement B F^-1 B^T.
/// The application supplies consistent boundary conditions, gauge and
/// inverse actions. Inputs are borrowed and must outlive the wrapper.
template<class Backend, class LaplaceInverse, class MassInverse>
class pcd {
    typedef typename Backend::matrix matrix;
    typedef typename Backend::vector vector;
    const LaplaceInverse &laplace;
    const MassInverse &mass;
    const matrix &fp;
    std::shared_ptr<vector> a,b;
public:
    typedef Backend backend_type;
    pcd(const LaplaceInverse &L,const matrix &Fp,const MassInverse &M,
            const typename Backend::params &prm=typename Backend::params())
      : laplace(L),mass(M),fp(Fp),a(Backend::create_vector(backend::rows(Fp),prm)),
        b(Backend::create_vector(backend::rows(Fp),prm)) {
        precondition(backend::rows(fp)==backend::cols(fp),"PCD: pressure operator must be square");
    }
    template<class X,class Y> void apply(const X &r,Y &x) const {
        // M_p^-1 F_p L_p^-1
        laplace.apply(r,*a);
        backend::spmv(1.,fp,*a,0.,*b);
        mass.apply(*b,x);
    }
};

/// LSC with L = B Q^-1 B^T. Q is the velocity mass matrix.
/// The middle product is matrix-free, using the supplied velocity blocks.
template<class Backend,class LaplaceInverse,class VelocityMassInverse>
class lsc {
    typedef typename Backend::matrix matrix;
    typedef typename Backend::vector vector;
    const LaplaceInverse &laplace;
    const VelocityMassInverse &mass;
    const matrix &B,&Bt,&F;
    std::shared_ptr<vector> p,a,b;
public:
    typedef Backend backend_type;
    lsc(const LaplaceInverse &L,const matrix &div,const matrix &grad,
            const matrix &momentum,const VelocityMassInverse &Q,
            const typename Backend::params &prm=typename Backend::params())
      : laplace(L),mass(Q),B(div),Bt(grad),F(momentum),
        p(Backend::create_vector(backend::rows(B),prm)),
        a(Backend::create_vector(backend::cols(B),prm)),
        b(Backend::create_vector(backend::cols(B),prm)) {
        precondition(backend::rows(B)==backend::cols(Bt) &&
                backend::cols(B)==backend::rows(Bt) && backend::cols(B)==backend::rows(F)
                && backend::rows(F)==backend::cols(F),"LSC: incompatible block dimensions");
    }
    template<class X,class Y> void apply(const X &r,Y &x) const {
        laplace.apply(r,*p);
        backend::spmv(1.,Bt,*p,0.,*a);
        mass.apply(*a,*b);
        backend::spmv(1.,F,*b,0.,*a);
        mass.apply(*a,*b);
        backend::spmv(1.,B,*b,0.,*p);
        laplace.apply(*p,x);
    }
};
}}
#endif
