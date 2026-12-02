/*
 * cg_mpir.c -- Mixed-precision iterative refinement with FP32 PCG,
 *              line by line as in cg_mpir.m.
 *
 *   A, b, x0                          : FP64
 *   Outer residual and solution update: FP64
 *   Inner PCG solve                   : FP32 (cg_fp32)
 *
 * x is the initial guess on entry and the solution on exit.
 * stats->inner_iter is allocated here; the caller releases it with free().
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg_mpir(int m, const int *rows, const int *cols, const double *values,
             const double *M, const double *b, double *x,
             int max_outer, double tol_outer, int max_inner, double tol_inner,
             const char *conv_criterion, cg_mpir_stats_t *stats, cg_memspace_t *memspace)
{
  int        i, k, nnz = rows[m];
  int       *inner_iter;
  double     res0, rnrm, rnrm_prev;
  cg_stats_t inner_stats;

  stats->outer_iter = 0;                            /* stats.outer_iter = 0;   */
  stats->inner_iter = NULL;                         /* stats.inner_iter = [];  */
  stats->converged  = false;
  stats->breakdown  = false;

  /* Initial residual in FP64 */
  double *r = xmalloc((size_t) m * sizeof(double));
  double *y = xmalloc((size_t) m * sizeof(double));
  spmv(m, rows, cols, values, x, y);
  copy(m, b, r);  axpy(m, -1.0, y, r);              /* r = b - spmv(m, rows, cols, values, x); */
  res0 = nrm2(m, r);                                /* res0 = norm(r);         */
  rnrm = res0;
  stats->residual = rnrm;

  /* Nothing to do if the initial guess is already exact */
  if (res0 == 0) {
    stats->converged = true;
    free(r);  free(y);
    return;
  }

  /* Convert the matrix once for the inner solver */
  float *values32 = xmalloc((size_t) nnz * sizeof(float));
  float *M32      = xmalloc((size_t) m * sizeof(float));
  float *r32      = xmalloc((size_t) m * sizeof(float));
  float *y032     = xmalloc((size_t) m * sizeof(float));
  float *y32      = xmalloc((size_t) m * sizeof(float));
  to_single(nnz, values, values32);                 /* values32 = single(values); */
  to_single(m, M, M32);                             /* M32      = single(M);      */

  inner_iter = xmalloc((size_t)(max_outer > 0 ? max_outer : 1) * sizeof(int));
  for (k = 0; k < max_outer; k++) inner_iter[k] = 0;  /* inner_iter = zeros(max_outer, 1); */

  for (i = 0; i < m; i++) r[i] = r[i] / rnrm;       /* r = r / rnrm;  (normalized residual) */

  for (k = 1; k <= max_outer; k++) {

    /* Convert the normalized FP64 residual to FP32 */
    to_single(m, r, r32);                           /* r32  = single(r);               */
    for (i = 0; i < m; i++) y032[i] = 0.0f;         /* y032 = zeros(size(r32), 'single'); */

    /* Solve A32*y32 = r32 using FP32 PCG */
    cg_fp32(m, rows, cols, values32, M32, r32, y032,
            max_inner, tol_inner, conv_criterion, y32, &inner_stats, memspace);
    inner_iter[k - 1] = inner_stats.iter;           /* inner_iter(k) = inner_stats.iter; */

    /* Record a breakdown in the inner solve (reported by the display routine) */
    if (inner_stats.breakdown) stats->breakdown = true;

    /* Update solution in FP64 (undo the normalization).
     * After a breakdown, y32 is still the last valid iterate of the inner solve. */
    to_double(m, y32, y);
    axpy(m, rnrm, y, x);                            /* x = x + rnrm * double(y32); */

    /* Recompute true residual in FP64 */
    rnrm_prev = rnrm;                               /* rnrm_prev = rnrm;           */
    spmv(m, rows, cols, values, x, y);
    copy(m, b, r);  axpy(m, -1.0, y, r);            /* r = b - spmv(m, rows, cols, values, x); */
    rnrm = nrm2(m, r);                              /* rnrm = norm(r);             */

    stats->outer_iter = k;
    stats->residual   = rnrm;

    /* Relative residual criterion, the same one used by check_convergence */
    if (rnrm <= tol_outer * res0) {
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
  free(values32);  free(M32);  free(r32);  free(y032);  free(y32);
}
