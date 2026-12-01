/*
 * run_test_cg_mpir_bf16.c -- Mixed-precision iterative refinement with the
 *                            refinement in FP32 and the inner PCG in BF16
 *                            (CG-MP-FP32+16), as run_test_cg_mpir_bf16.m.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void run_test_cg_mpir_bf16(int mat_id, const sparse_t *A, const double *M,
                           int max_iter_outer, double tol_res_outer,
                           int max_iter_inner, double tol_res_inner,
                           double cost_ref, bool xpn)
{
  int             i, k;
  long long       n_inner_spmv;
  double          relerr, relresid, cost;
  cg_mpir_stats_t stats;

  /*
   * Linear system
   */
  int     m    = A->m;                              /* m = size(A, 1);           */
  int     nnz  = A->nnz;
  double *xact = xmalloc((size_t) m * sizeof(double));
  double *b    = xmalloc((size_t) m * sizeof(double));
  double *x    = xmalloc((size_t) m * sizeof(double));
  double *t    = xmalloc((size_t) m * sizeof(double));

  double *tim  = xmalloc((size_t) bench.reps * sizeof(double));
  int     rep;

  for (i = 0; i < m; i++) xact[i] = 1.0 / sqrt((double) m);  /* xact = ones(m, 1) / sqrt(m); */
  spmv_ref(m, A->rows, A->cols, A->values, xact, b);         /* b    = A * xact;  (reference SpMV) */

  /*
   * CG method
   */
  const int *rows = A->rows;                      /* [rows, cols, values] = find(A); */
  const int *cols = A->cols;

  /* FP32 data of the refinement (not timed, as in run_test_cg_reduced) */
  float *values32 = xmalloc((size_t) nnz * sizeof(float));
  float *M32      = xmalloc((size_t) m * sizeof(float));
  float *b32      = xmalloc((size_t) m * sizeof(float));
  float *x32      = xmalloc((size_t) m * sizeof(float));
  to_single_ref(nnz, A->values, values32);        /* values32 = single(values); */
  to_single_ref(m, M, M32);                       /* M32      = single(M);      */
  to_single_ref(m, b, b32);                       /* b32      = single(b);      */

  /* [x, stats] = cg_mpir_bf16(m, rows, cols, values32, M32, b32, x032, ...):
   * x32 enters as x032.  In bench mode the solve is repeated; x32 is reset
   * outside the timing. */
  for (rep = 0; rep < bench.reps; rep++) {
    double t0;
    if (rep > 0) free(stats.inner_iter);
    for (i = 0; i < m; i++) x32[i] = 0.0f;        /* x032 = single(x0);  (zeros) */
    t0 = wtime();
    cg_mpir_bf16(m, rows, cols, values32, M32, b32, x32, max_iter_outer, tol_res_outer,
                 max_iter_inner, tol_res_inner, "", &stats);
    tim[rep] = wtime() - t0;
  }
  to_double_ref(m, x32, x);                       /* x = double(x); */

  copy_ref(m, x, t);  axpy_ref(m, -1.0, xact, t);
  relerr = nrm2_ref(m, t) / nrm2_ref(m, xact);            /* relerr   = norm(x-xact) / norm(xact); */

  spmv_ref(m, rows, cols, A->values, x, t);  axpy_ref(m, -1.0, b, t);
  relresid = nrm2_ref(m, t) / nrm2_ref(m, b);             /* relresid = norm(A*x-b)  / norm(b);    */

  long long nnzA  = A->nnz;                       /* nnzA = numel(values); */
  const int bval4 = 4, bval2 = 2;

  /* iterations + initial SpMV of each inner call */
  n_inner_spmv = stats.outer_iter;                /* numel(stats.inner_iter) */
  for (k = 0; k < stats.outer_iter; k++) n_inner_spmv += stats.inner_iter[k];

  cost = ( (stats.outer_iter + 1) * spmv_bytes(m, 1, &nnzA, &bval4, 4, 4, xpn)
         +  n_inner_spmv          * spmv_bytes(m, 1, &nnzA, &bval2, 2, 2, xpn) ) / cost_ref;

  if (bench.enabled)
    disp_bench(" CG-MP-FP32+16:", mat_id, stats.outer_iter,
               (int) (n_inner_spmv - stats.outer_iter), relerr, relresid,
               stats.breakdown, cost, tim);
  else if (!bench.quiet)
    disp_results_cg_mpir(" CG-MP-FP32+16:", mat_id, stats.outer_iter, stats.inner_iter,
                         relerr, relresid, stats.breakdown, cost);

  free(stats.inner_iter);
  free(values32);  free(M32);  free(b32);  free(x32);
  free(xact);  free(b);  free(x);  free(t);  free(tim);
}
