#ifndef AMGCL_CFD_SESSION_H
#define AMGCL_CFD_SESSION_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Zero-based sorted real CSR, length n+1 offsets. mode 0 auto, 1 BiCGStab,
 * 2 FGMRES. Return NULL on invalid data or setup failure. */
void *amgcl_cfd_create(int n, ptrdiff_t nnz, const ptrdiff_t *ptr,
        const ptrdiff_t *col,const double *val,int mode,unsigned history);
/* Status 0 converged, 1 unconverged, -1 invalid input or exception. */
int amgcl_cfd_solve(void *handle,int n,const double *rhs,double *x,
        unsigned *iterations,double *residual);
void amgcl_cfd_destroy(void *handle);
#ifdef __cplusplus
}
#endif
#endif
