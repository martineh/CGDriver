/*
 * cg_mpir_bf16.c -- Mixed-precision iterative refinement with BF16 PCG
 *                   (CG-MP-FP32+16), line by line as cg_mpir_bf16.m.
 *
 *   A, b, x0                          : FP32
 *   Outer residual and solution update: FP32
 *   Inner PCG solve                   : matrix and vectors in BF16, FP32
 *                                       arithmetic (cg_bf16)
 *
 * The same scheme as cg_mpir (FP64 outer, FP32 inner), one precision lower.
 * x is the initial guess on entry and the solution on exit.
 * stats->inner_iter is allocated here; the caller releases it with free().
 * The outer test is done in FP32, as Octave does with single norms.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg_mpir_bf16(int m, const int *rows, const int *cols, const float *values,
                  const float *M, const float *b, float *x,
                  int max_outer, double tol_outer, int max_inner, double tol_inner,
                  const char *conv_criterion, cg_mpir_stats_t *stats)
{
  int        i, k, nnz = rows[m];
  int       *inner_iter;
  float      res0, rnrm, rnrm_prev;
  cg_stats_t inner_stats;

  stats->outer_iter = 0;                            /* stats.outer_iter = 0;   */
  stats->inner_iter = NULL;                         /* stats.inner_iter = [];  */
  stats->converged  = false;
  stats->breakdown  = false;

  /* Initial residual in FP32 */
  float *r = xmalloc((size_t) m * sizeof(float));
  float *y = xmalloc((size_t) m * sizeof(float));
  spmv_fp32(m, rows, cols, values, x, y);
  copy_fp32(m, b, r);  axpy_fp32(m, -1.0f, y, r);   /* r = b - spmv(m, rows, cols, values, x); */
  res0 = nrm2_fp32(m, r);                           /* res0 = norm(r);         */
  rnrm = res0;
  stats->residual = rnrm;

  /* Nothing to do if the initial guess is already exact */
  if (res0 == 0) {
    stats->converged = true;
    free(r);  free(y);
    return;
  }

  /* Convert the matrix once for the inner solver */
  uint16_t *values16 = xmalloc((size_t) nnz * sizeof(uint16_t));
  uint16_t *M16      = xmalloc((size_t) m * sizeof(uint16_t));
  uint16_t *r16      = xmalloc((size_t) m * sizeof(uint16_t));
  uint16_t *y016     = xmalloc((size_t) m * sizeof(uint16_t));
  uint16_t *y16      = xmalloc((size_t) (m + 1) * sizeof(uint16_t));   /* + padding */
  to_bf16(nnz, values, values16);                   /* values16 = single_to_bf16(values); */
  to_bf16(m, M, M16);                               /* M16      = single_to_bf16(M);      */
  y16[m] = 0;

  inner_iter = xmalloc((size_t) (max_outer > 0 ? max_outer : 1) * sizeof(int));
  for (k = 0; k < max_outer; k++) inner_iter[k] = 0;  /* inner_iter = zeros(max_outer, 1); */

  for (i = 0; i < m; i++) r[i] = r[i] / rnrm;       /* r = r / rnrm;  (normalized residual) */

  for (k = 1; k <= max_outer; k++) {

    /* Convert the normalized FP32 residual to BF16 */
    to_bf16(m, r, r16);                             /* r16  = single_to_bf16(r);       */
    for (i = 0; i < m; i++) y016[i] = 0;            /* y016 = zeros(size(r16), 'uint16'); (BF16 zeros) */

    /* Solve A16*y16 = r16 using the BF16 PCG */
    cg_bf16(m, rows, cols, values16, M16, r16, y016,
            max_inner, tol_inner, conv_criterion, y16, &inner_stats);
    inner_iter[k - 1] = inner_stats.iter;           /* inner_iter(k) = inner_stats.iter; */

    /* Record a breakdown in the inner solve (reported by the display routine) */
    if (inner_stats.breakdown) stats->breakdown = true;

    /* Update solution in FP32 (undo the normalization).
     * After a breakdown, y16 is still the last valid iterate of the inner solve. */
    axpy_p16(m, rnrm, y16, x);                      /* x = x + rnrm * bf16_to_single(y16); */

    /* Recompute true residual in FP32 */
    rnrm_prev = rnrm;                               /* rnrm_prev = rnrm;           */
    spmv_fp32(m, rows, cols, values, x, y);
    copy_fp32(m, b, r);  axpy_fp32(m, -1.0f, y, r); /* r = b - spmv(m, rows, cols, values, x); */
    rnrm = nrm2_fp32(m, r);                         /* rnrm = norm(r);             */

    stats->outer_iter = k;
    stats->residual   = rnrm;

    /* Relative residual criterion, in single as in Octave */
    if (rnrm <= (float) tol_outer * res0) {
      stats->converged = true;
      break;
    }

    /* Stop on NaN/Inf or an exactly zero residual before normalizing */
    if (!isfinite(rnrm) || rnrm == 0) break;

    /* Stop if the inner solve broke down and the outer residual did not improve */
    if (inner_stats.breakdown && rnrm >= rnrm_prev) break;

    for (i = 0; i < m; i++) r[i] = r[i] / rnrm;     /* r = r / rnrm;               */
  }

  stats->inner_iter = inner_iter;                   /* stats.inner_iter = inner_iter(1:stats.outer_iter); */

  free(r);  free(y);
  free(values16);  free(M16);  free(r16);  free(y016);  free(y16);
}
