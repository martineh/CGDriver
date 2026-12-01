/*
 * run_test_cg_adaptive.c -- CG with the matrix split by magnitude into FP64,
 *                           FP32 and BF16 parts, as run_test_cg_adaptive.m.
 *
 * The split (adaptive_split), b = A*xact and the error checks are outside
 * the timed region and use the reference kernels; only cg_adaptive is
 * timed.  The cost counts the bytes of the three parts that are not empty:
 *   cost = (iter+1) * spmv_bytes(m, n_k, [8 4 2], 8, 8, xpn) / cost_ref
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void run_test_cg_adaptive(int mat_id, const sparse_t *A, const double *M,
                          int max_iter, double tol_res, double cost_ref, bool xpn)
{
  int        i, nb = 0;
  cg_stats_t stats;
  adaptive_t S;
  long long  n_k[3];
  int        bv[3];
  const int  bval[3] = { 8, 4, 2 };
  double     relerr, relresid, cost;

  /*
   * Linear system
   */
  int     m    = A->m;                              /* m = size(A, 1);           */
  double *xact = xmalloc((size_t) m * sizeof(double));
  double *b    = xmalloc((size_t) m * sizeof(double));
  double *x0   = xmalloc((size_t) m * sizeof(double));
  double *x    = xmalloc((size_t) m * sizeof(double));
  double *t    = xmalloc((size_t) m * sizeof(double));
  double *tim  = xmalloc((size_t) bench.reps * sizeof(double));

  for (i = 0; i < m; i++) xact[i] = 1.0 / sqrt((double) m);  /* xact = ones(m, 1) / sqrt(m); */
  spmv_ref(m, A->rows, A->cols, A->values, xact, b);         /* b    = A * xact;             */
  for (i = 0; i < m; i++) x0[i] = 0.0;                       /* x0   = zeros(m, 1);          */

  /*
   * CG method with adaptive SpMV
   */
  adaptive_split(A, tol_res, &S);                  /* S = A1 + A2 + A3 (see adaptive_split.c) */
  if (backend_spmv_adaptive_is_ref()) adaptive_merge(&S);   /* ref, hwy: Octave's FP64 S */

  TIMED(tim, bench.reps,
        cg_adaptive(m, &S, M, b, x0, max_iter, tol_res, "", x, &stats));

  copy_ref(m, x, t);  axpy_ref(m, -1.0, xact, t);
  relerr = nrm2_ref(m, t) / nrm2_ref(m, xact);                        /* norm(x-xact) / norm(xact) */
  spmv_ref(m, A->rows, A->cols, A->values, x, t);  axpy_ref(m, -1.0, b, t);
  relresid = nrm2_ref(m, t) / nrm2_ref(m, b);                         /* norm(A*x-b)  / norm(b)    */

  for (i = 0; i < 3; i++)                            /* n_k = [sum(m1) sum(m2) sum(m3)];  */
    if (S.n_k[i] > 0) { n_k[nb] = S.n_k[i];  bv[nb] = bval[i];  nb++; }   /* keep = n_k > 0 */
  cost = (stats.iter + 1) * spmv_bytes(m, nb, n_k, bv, 8, 8, xpn) / cost_ref;

  if (bench.enabled)
    disp_bench(" CG-adaptive:  ", mat_id, stats.iter, -1, relerr, relresid, stats.breakdown, cost, tim);
  else if (!bench.quiet)
    disp_results_cg(" CG-adaptive:  ", mat_id, stats.iter, relerr, relresid, stats.breakdown, cost);

  adaptive_free(&S);
  free(xact);  free(b);  free(x0);  free(x);  free(t);  free(tim);
}
