/*
 * cg_p32.c -- Preconditioned CG, line by line as in cg_p32.m.
 *
 *   A stored in FP64, p stored in FP32, arithmetic in FP64.
 *
 * In Octave p is a double array holding FP32 values, p = double(single(.)).
 * Here p is a real float array, read by the _p32 kernels, which convert it
 * to FP64 (exactly) before computing.  The results are the same.
 *
 * The comment at the end of each line is the Octave statement it implements.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg_p32(int m, const int *rows, const int *cols, const double *values,
            const double *M, const double *b, const double *xi,
            int max_iter, double tol_res, const char *conv_criterion,
            double *x, cg_stats_t *stats)
{
  double *r = xmalloc((size_t) m * sizeof(double));
  double *u = xmalloc((size_t) m * sizeof(double));
  double *s = xmalloc((size_t) m * sizeof(double));
  float  *p = xmalloc((size_t) m * sizeof(float));    /* p is stored in FP32 */
  double rho, rho_prev, pAp, alpha, beta, res0, rnrm;

  copy(m, xi, x);                                   /* x    = xi;                              */
  spmv(m, rows, cols, values, x, s);
  copy(m, b, r);  axpy(m, -1.0, s, r);              /* r    = b - spmv(m, rows, cols, values, x);  % FP64 */
  vmul(m, M, r, u);                                 /* u    = M.*r;   % preconditioner in FP64 */
  rho  = dot(m, r, u);                              /* rho  = r'*u;                            */
  to_single(m, u, p);                               /* p    = double(single(u));  % p in FP32  */
  res0 = sqrt(dot(m, r, r));                        /* res0 = sqrt(r'*r);                      */
  rnrm = res0;                                      /* rnrm = res0;                            */

  stats->breakdown   = false;
  stats->iter        = 0;
  stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv_p32(m, rows, cols, values, p, s);          /* s   = spmv(m, rows, cols, values, p);   % FP64 matrix, FP32-valued p */
    pAp = dot_p32(m, p, s);                         /* pAp = p'*s;                             */
    if (pAp <= 0) { stats->breakdown = true; break; }
    alpha = rho_prev / pAp;                         /* alpha = rho_prev/pAp;                   */
    axpy_p32(m, alpha, p, x);                       /* x     = x + alpha*p;                    */
    axpy(m, -alpha, s, r);                          /* r     = r - alpha*s;                    */
    stats->iter = stats->iter + 1;

    rnrm = nrm2(m, r);                              /* rnrm = norm(r);                         */
    stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats->convergence) break;

    vmul(m, M, r, u);                               /* u    = M.*r;                            */
    rho  = dot(m, r, u);                            /* rho  = r'*u;                            */
    beta = rho / rho_prev;                          /* beta = rho/rho_prev;                    */
    aypx_p32(m, beta, u, p);                        /* p    = double(single(u + beta*p));  % FP64, stored in FP32 */
  }

  /* stats.residual = norm(b - spmv(m, rows, cols, values, x)); */
  spmv(m, rows, cols, values, x, s);
  copy(m, b, r);  axpy(m, -1.0, s, r);
  stats->residual = nrm2(m, r);

  free(r);  free(u);  free(s);  free(p);
}
