/*
 * run_test_cg_ref.c -- FP64 reference CG, as run_test_cg_ref.m.
 *
 * Builds the system A*x = b with xact = ones(m,1)/sqrt(m), solves it with
 * cg (FP64), prints the result line and returns the bytes moved by the
 * whole FP64 solve.  The other solvers report their cost relative to it.
 *
 * b = A*xact and the error checks always use the reference kernels (_ref),
 * so every backend solves exactly the same system; in Octave these are the
 * built-in A*xact and A*x, not spmv.m.  Only the call to cg is timed
 * (bench mode).
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

double run_test_cg_ref(int mat_id, const sparse_t *A, const double *M,
                       int max_iter, double tol_res, bool xpn)
{
  int        i;
  double     cost_ref, relerr, relresid, cost;
  cg_stats_t stats;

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

  cg_memspace_t *memspace = new_memspace(m);

  for (i = 0; i < m; i++) xact[i] = 1.0 / sqrt((double) m);  /* xact = ones(m, 1) / sqrt(m); */
  spmv_ref(m, A->rows, A->cols, A->values, xact, b);         /* b    = A * xact;             */
  for (i = 0; i < m; i++) x0[i] = 0.0;                       /* x0   = zeros(m, 1);          */
  

  /*
   * CG method
   */
  const int    *rows   = A->rows;                 /* [rows, cols, values] = find(A); */
  const int    *cols   = A->cols;
  const double *values = A->values;
  long long     nnzA   = A->nnz;                  /* nnzA = numel(values);           */
  const int     bval   = 8;

  
  TIMED(tim, bench.reps,
        cg(m, rows, cols, values, M, b, x0, max_iter, tol_res, "", x, &stats, memspace));

  /* bytes of the whole FP64 solve */
  cost_ref = (stats.iter + 1) * spmv_bytes(m, 1, &nnzA, &bval, 8, 8, xpn);

  copy_ref(m, x, t);  axpy_ref(m, -1.0, xact, t);
  relerr = nrm2_ref(m, t) / nrm2_ref(m, xact);            /* relerr   = norm(x-xact) / norm(xact); */

  spmv_ref(m, rows, cols, values, x, t);  axpy_ref(m, -1.0, b, t);
  relresid = nrm2_ref(m, t) / nrm2_ref(m, b);             /* relresid = norm(A*x-b)  / norm(b);    */

  cost = 1;                                       /* = cost_ref / cost_ref */
  if (bench.enabled)
    disp_bench(" CG-FP64:      ", mat_id, stats.iter, -1, relerr, relresid,
               stats.breakdown, cost, tim);
  else if (!bench.quiet)
    disp_results_cg(" CG-FP64:      ", mat_id, stats.iter, relerr, relresid,
                    stats.breakdown, cost);

  free(xact);  free(b);  free(x0);  free(x);  free(t);  free(tim); free_memspace(memspace);
  return cost_ref;
}
