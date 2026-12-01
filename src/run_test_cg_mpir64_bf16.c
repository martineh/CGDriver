/*
 * run_test_cg_mpir64_bf16.c -- Mixed-precision iterative refinement with the
 *                              refinement in FP64 and the inner PCG in BF16
 *                              (CG-MP-FP64+16), as run_test_cg_mpir64_bf16.m.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void run_test_cg_mpir64_bf16(int mat_id, const sparse_t *A, const double *M,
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
  const int    *rows   = A->rows;                 /* [rows, cols, values] = find(A); */
  const int    *cols   = A->cols;
  const double *values = A->values;

  /* [x, stats] = cg_mpir64_bf16(m, rows, cols, values, M, b, x0, ...): x enters as x0.
   * In bench mode the solve is repeated; x is reset outside the timing. */
  for (rep = 0; rep < bench.reps; rep++) {
    double t0;
    if (rep > 0) free(stats.inner_iter);
    for (i = 0; i < m; i++) x[i] = 0.0;           /* x0   = zeros(m, 1);          */
    t0 = wtime();
    cg_mpir64_bf16(m, rows, cols, values, M, b, x, max_iter_outer, tol_res_outer,
                   max_iter_inner, tol_res_inner, "", &stats);
    tim[rep] = wtime() - t0;
  }

  copy_ref(m, x, t);  axpy_ref(m, -1.0, xact, t);
  relerr = nrm2_ref(m, t) / nrm2_ref(m, xact);            /* relerr   = norm(x-xact) / norm(xact); */

  spmv_ref(m, rows, cols, values, x, t);  axpy_ref(m, -1.0, b, t);
  relresid = nrm2_ref(m, t) / nrm2_ref(m, b);             /* relresid = norm(A*x-b)  / norm(b);    */

  long long nnzA  = A->nnz;                       /* nnzA = numel(values); */
  const int bval8 = 8, bval2 = 2;

  /* iterations + initial SpMV of each inner call */
  n_inner_spmv = stats.outer_iter;                /* numel(stats.inner_iter) */
  for (k = 0; k < stats.outer_iter; k++) n_inner_spmv += stats.inner_iter[k];

  cost = ( (stats.outer_iter + 1) * spmv_bytes(m, 1, &nnzA, &bval8, 8, 8, xpn)
         +  n_inner_spmv          * spmv_bytes(m, 1, &nnzA, &bval2, 2, 2, xpn) ) / cost_ref;

  if (bench.enabled)
    disp_bench(" CG-MP-FP64+16:", mat_id, stats.outer_iter,
               (int) (n_inner_spmv - stats.outer_iter), relerr, relresid,
               stats.breakdown, cost, tim);
  else if (!bench.quiet)
    disp_results_cg_mpir(" CG-MP-FP64+16:", mat_id, stats.outer_iter, stats.inner_iter,
                         relerr, relresid, stats.breakdown, cost);

  free(stats.inner_iter);
  free(xact);  free(b);  free(x);  free(t);  free(tim);
}
