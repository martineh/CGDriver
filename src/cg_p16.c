/*
 * cg_p16.c -- [x, stats] = cg_p16(m, rows, cols, values, M, b, xi,
 *                                 max_iter, tol_res, conv_criterion)
 *
 * Preconditioned CG (cg_p16.m): A stored in FP32, p stored in BF16,
 * arithmetic in FP32.
 *
 * Octave keeps p as a single vector whose values are BF16 numbers:
 *     p = bf16_to_single(single_to_bf16(...))
 * Here p is stored as BF16 bit patterns (uint16_t), so it takes half the
 * memory of an FP32 vector, and the _p16 kernels widen it to FP32 when they
 * read it (exact).  The numbers are the same as in Octave.
 *
 * p has one element of padding (p[m] = 0): the avx512 spmv_p16 gathers
 * 32-bit words, which reads 2 bytes past the BF16 element it needs.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg_p16(int m, const int *rows, const int *cols, const float *values,
            const float *M, const float *b, const float *xi,
            int max_iter, double tol_res, const char *conv_criterion,
            float *x, cg_stats_t *stats)
{
  float    *r = xmalloc((size_t) m * sizeof(float));
  float    *u = xmalloc((size_t) m * sizeof(float));
  float    *s = xmalloc((size_t) m * sizeof(float));
  uint16_t *p = xmalloc((size_t) (m + 1) * sizeof(uint16_t));   /* BF16, padded */
  float rho, rho_prev, pAp, alpha, beta, res0, rnrm;

  p[m] = 0;

  /* start of CG */
  copy_fp32(m, xi, x);                              /* x    = xi;                              */
  spmv_fp32(m, rows, cols, values, x, s);           /* r    = b - spmv(m, rows, cols, values, x); */
  copy_fp32(m, b, r);  axpy_fp32(m, -1.0f, s, r);
  vmul_fp32(m, M, r, u);                            /* u    = M.*r;     (preconditioner)       */
  rho  = dot_fp32(m, r, u);                         /* rho  = r'*u;                            */
  to_bf16(m, u, p);                                 /* p    = bf16_to_single(single_to_bf16(u)); */
  res0 = sqrtf(dot_fp32(m, r, r));                  /* res0 = sqrt(r'*r);                      */
  rnrm = res0;                                      /* rnrm = res0;                            */

  stats->breakdown   = false;
  stats->iter        = 0;
  stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv_p16(m, rows, cols, values, p, s);          /* s = spmv(m, rows, cols, values, p);     */
    pAp = dot_p16(m, p, s);                         /* pAp = p'*s;                             */
    if (pAp <= 0) { stats->breakdown = true; break; }
    alpha = rho_prev / pAp;                         /* alpha = rho_prev/pAp;                   */
    axpy_p16(m, alpha, p, x);                       /* x = x + alpha*p;                        */
    axpy_fp32(m, -alpha, s, r);                     /* r = r - alpha*s;                        */
    stats->iter = stats->iter + 1;

    rnrm = nrm2_fp32(m, r);                         /* rnrm = norm(r);                         */
    stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats->convergence) break;

    vmul_fp32(m, M, r, u);                          /* u = M.*r;                               */
    rho  = dot_fp32(m, r, u);                       /* rho = r'*u;                             */
    beta = rho / rho_prev;                          /* beta = rho/rho_prev;                    */
    aypx_p16(m, beta, u, p);                        /* p = bf16_to_single(single_to_bf16(u + beta*p)); */
  }

  /* Statistics: stats.residual = norm(b - spmv(m, rows, cols, values, x)); */
  spmv_fp32(m, rows, cols, values, x, s);
  copy_fp32(m, b, r);  axpy_fp32(m, -1.0f, s, r);
  stats->residual = nrm2_fp32(m, r);

  free(r);  free(u);  free(s);  free(p);
}
