/*
 * cg_fp64_p16.c -- Preconditioned CG, line by line as in cg_fp64_p16.m.
 *
 *   A stored in FP64, p stored in BF16, arithmetic in FP64.
 *
 * cg_p32 with BF16 instead of FP32 for p.  In Octave p is a double array
 * holding BF16 values, p = double(bf16_to_single(double_to_bf16(.))), where
 * double_to_bf16 rounds once (round_to_bf16) from FP64 to BF16.  Here p is
 * a uint16_t array of BF16 patterns, read by the _p16d kernels, which widen
 * it to FP64 (exactly) before computing.  The results are the same.
 *
 * p has m+1 elements: the avx2 and avx512 spmv_p16d gather 32-bit words
 * and read the element after the last one.
 *
 * The comment at the end of each line is the Octave statement it implements.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg_fp64_p16(int m, const int *rows, const int *cols, const double *values,
                 const double *M, const double *b, const double *xi,
                 int max_iter, double tol_res, const char *conv_criterion,
                 double *x, cg_stats_t *stats)
{
  double   *r = xmalloc((size_t) m * sizeof(double));
  double   *u = xmalloc((size_t) m * sizeof(double));
  double   *s = xmalloc((size_t) m * sizeof(double));
  uint16_t *p = xmalloc((size_t) (m + 1) * sizeof(uint16_t));   /* p in BF16, + padding */
  double rho, rho_prev, pAp, alpha, beta, res0, rnrm;

  p[m] = 0;

  copy(m, xi, x);                                   /* x    = xi;                              */
  spmv(m, rows, cols, values, x, s);
  copy(m, b, r);  axpy(m, -1.0, s, r);              /* r    = b - spmv(m, rows, cols, values, x);  % FP64 */
  vmul(m, M, r, u);                                 /* u    = M.*r;   % preconditioner in FP64 */
  rho  = dot(m, r, u);                              /* rho  = r'*u;                            */
  to_bf16d(m, u, p);                                /* p    = double(bf16_to_single(double_to_bf16(u)));  % p in BF16 */
  res0 = sqrt(dot(m, r, r));                        /* res0 = sqrt(r'*r);                      */
  rnrm = res0;                                      /* rnrm = res0;                            */

  stats->breakdown   = false;
  stats->iter        = 0;
  stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv_p16d(m, rows, cols, values, p, s);         /* s   = spmv(m, rows, cols, values, p);   % FP64 matrix, BF16-valued p */
    pAp = dot_p16d(m, p, s);                        /* pAp = p'*s;                             */
    if (pAp <= 0) { stats->breakdown = true; break; }
    alpha = rho_prev / pAp;                         /* alpha = rho_prev/pAp;                   */
    axpy_p16d(m, alpha, p, x);                      /* x     = x + alpha*p;                    */
    axpy(m, -alpha, s, r);                          /* r     = r - alpha*s;                    */
    stats->iter = stats->iter + 1;

    rnrm = nrm2(m, r);                              /* rnrm = norm(r);                         */
    stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats->convergence) break;

    vmul(m, M, r, u);                               /* u    = M.*r;                            */
    rho  = dot(m, r, u);                            /* rho  = r'*u;                            */
    beta = rho / rho_prev;                          /* beta = rho/rho_prev;                    */
    aypx_p16d(m, beta, u, p);                       /* p    = double(bf16_to_single(double_to_bf16(u + beta*p)));  % FP64, stored in BF16 */
  }

  /* stats.residual = norm(b - spmv(m, rows, cols, values, x)); */
  spmv(m, rows, cols, values, x, s);
  copy(m, b, r);  axpy(m, -1.0, s, r);
  stats->residual = nrm2(m, r);

  free(r);  free(u);  free(s);  free(p);
}
