/*
 * cg_s32.c -- Preconditioned CG, line by line as in cg_s32.m.
 *
 *   A, vectors and scalars stored in FP32, arithmetic in FP64.
 *
 * Every kernel (_s32) converts its FP32 inputs to FP64, computes in FP64,
 * sums included, and rounds its result to FP32 once when it is stored, be it
 * a vector (x, r, u, p, s) or a scalar (rho, pAp, rnrm).
 *
 * The scalar steps between kernels (alpha = rho_prev/pAp, beta = rho/rho_prev,
 * res0 = sqrt(.)) are single operations on FP32 values.  Computing them in
 * FP64 and rounding to FP32 gives exactly the FP32 result, because FP64 has
 * more than 2*24+2 bits; so they are written in float.  cg_s32.m computes
 * them in FP64 and rounds, and gets the same values.
 *
 * The comment at the end of each line is the Octave statement it implements;
 * fp32(v) = double(single(v)) stores v in FP32.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg_s32(int m, const int *rows, const int *cols, const float *values,
            const float *M, const float *b, const float *xi,
            int max_iter, double tol_res, const char *conv_criterion,
            float *x, cg_stats_t *stats)
{
  float *r = xmalloc((size_t) m * sizeof(float));
  float *u = xmalloc((size_t) m * sizeof(float));
  float *p = xmalloc((size_t) m * sizeof(float));
  float *s = xmalloc((size_t) m * sizeof(float));
  float rho, rho_prev, pAp, alpha, beta, res0, rnrm;

  copy_fp32(m, xi, x);                              /* x    = double(xi);                      */
  spmv_s32(m, rows, cols, values, x, s);            /* s0   = fp32(spmv(m, rows, cols, values, x)); */
  copy_fp32(m, b, r);  axpy_s32(m, -1.0f, s, r);    /* r    = fp32(b - s0);                    */
  vmul_s32(m, M, r, u);                             /* u    = fp32(M.*r);   % preconditioner   */
  copy_fp32(m, u, p);                               /* p    = u;                               */
  rho  = dot_s32(m, r, u);                          /* rho  = fp32(r'*u);                      */
  res0 = sqrtf(dot_s32(m, r, r));                   /* res0 = fp32(sqrt(fp32(r'*r)));          */
  rnrm = res0;                                      /* rnrm = res0;                            */

  stats->breakdown   = false;
  stats->iter        = 0;
  stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv_s32(m, rows, cols, values, p, s);          /* s   = fp32(spmv(m, rows, cols, values, p)); */
    pAp = dot_s32(m, p, s);                         /* pAp = fp32(p'*s);                       */
    if (pAp <= 0) { stats->breakdown = true; break; }
    alpha = rho_prev / pAp;                         /* alpha = fp32(rho_prev/pAp);             */
    axpy_s32(m,  alpha, p, x);                      /* x     = fp32(x + alpha*p);              */
    axpy_s32(m, -alpha, s, r);                      /* r     = fp32(r - alpha*s);              */
    stats->iter = stats->iter + 1;

    rnrm = nrm2_s32(m, r);                          /* rnrm = fp32(norm(r));                   */
    stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats->convergence) break;

    vmul_s32(m, M, r, u);                           /* u    = fp32(M.*r);                      */
    rho  = dot_s32(m, r, u);                        /* rho  = fp32(r'*u);                      */
    beta = rho / rho_prev;                          /* beta = fp32(rho/rho_prev);              */
    aypx_s32(m, beta, u, p);                        /* p    = fp32(u + beta*p);                */
  }

  /* stats.residual = fp32(norm(fp32(b - fp32(spmv(m, rows, cols, values, x))))); */
  spmv_s32(m, rows, cols, values, x, s);
  copy_fp32(m, b, r);  axpy_s32(m, -1.0f, s, r);
  stats->residual = nrm2_s32(m, r);

  free(r);  free(u);  free(p);  free(s);
}
