/*
 * cg_bf16.c -- Preconditioned CG with the matrix and every vector stored in
 *              BF16 and the arithmetic in FP32, line by line as cg_bf16.m.
 *              It is the inner solver of cg_mpir_bf16 (CG-MP-FP32+16).
 *
 *   values, M, b, xi, x, r, u, p, s : BF16 (uint16_t bit patterns)
 *   arithmetic                      : FP32; each kernel rounds its vector
 *                                     result to BF16 once (the _bf16 kernels)
 *   rho, pAp, alpha, beta, norms    : FP32
 *
 * x must have m+1 elements and p has m+1: the avx2 and avx512 spmv_bf16
 * gather 32-bit words and read the element after the last one.
 *
 * The convergence test is done in FP32, as Octave does with single norms:
 * check_convergence.m computes tol_res*res0 in single (Octave converts the
 * double tol_res to single first).
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

/* convergence = (rnrm <= tol_res*res0) with single rnrm and res0 */
static int check_convergence_fp32(float rnrm, float res0, double tol_res)
{
  return rnrm <= (float) tol_res * res0;
}

void cg_bf16(int m, const int *rows, const int *cols, const uint16_t *values,
             const uint16_t *M, const uint16_t *b, const uint16_t *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             uint16_t *x, cg_stats_t *stats)
{
  uint16_t *r = xmalloc((size_t) m * sizeof(uint16_t));
  uint16_t *u = xmalloc((size_t) m * sizeof(uint16_t));
  uint16_t *p = xmalloc((size_t) (m + 1) * sizeof(uint16_t));   /* + padding */
  uint16_t *s = xmalloc((size_t) m * sizeof(uint16_t));
  float rho, rho_prev, pAp, alpha, beta, res0, rnrm;

  (void) conv_criterion;
  p[m] = 0;

  /* start of CG */
  copy_bf16(m, xi, x);                              /* x  = xi;                                */
  spmv_bf16(m, rows, cols, values, x, s);           /* s0 = bf(spmv(m, rows, cols, A, x));     */
  copy_bf16(m, b, r);  axpy_bf16(m, -1.0f, s, r);   /* r  = bf(b - s0);                        */
  vmul_bf16(m, M, r, u);                            /* u  = bf(M.*r);  (preconditioner)        */
  copy_bf16(m, u, p);                               /* p  = u;                                 */
  rho  = dot_bf16(m, r, u);                         /* rho  = r'*u;                            */
  res0 = sqrtf(dot_bf16(m, r, r));                  /* res0 = sqrt(r'*r);                      */
  rnrm = res0;                                      /* rnrm = res0;                            */
  stats->breakdown = false;

  stats->iter        = 0;
  stats->convergence = check_convergence_fp32(rnrm, res0, tol_res);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv_bf16(m, rows, cols, values, p, s);         /* s = bf(spmv(m, rows, cols, A, p));      */
    pAp = dot_bf16(m, p, s);                        /* pAp = p'*s;                             */
    if (pAp <= 0) { stats->breakdown = true; break; }
    alpha = rho_prev / pAp;                         /* alpha = rho_prev/pAp;                   */
    axpy_bf16(m,  alpha, p, x);                     /* x = bf(x + alpha*p);                    */
    axpy_bf16(m, -alpha, s, r);                     /* r = bf(r - alpha*s);                    */
    stats->iter = stats->iter + 1;

    rnrm = nrm2_bf16(m, r);                         /* rnrm = norm(r);                         */
    stats->convergence = check_convergence_fp32(rnrm, res0, tol_res);
    if (stats->convergence) break;

    vmul_bf16(m, M, r, u);                          /* u = bf(M.*r);   (preconditioner)        */
    rho  = dot_bf16(m, r, u);                       /* rho = r'*u;                             */
    beta = rho / rho_prev;                          /* beta = rho/rho_prev;                    */
    aypx_bf16(m, beta, u, p);                       /* p = bf(u + beta*p);                     */
  }

  /* Statistics: stats.residual = norm(bf(b - bf(spmv(m, rows, cols, A, x)))); */
  spmv_bf16(m, rows, cols, values, x, s);
  copy_bf16(m, b, r);  axpy_bf16(m, -1.0f, s, r);
  stats->residual = nrm2_bf16(m, r);

  free(r);  free(u);  free(p);  free(s);
}
