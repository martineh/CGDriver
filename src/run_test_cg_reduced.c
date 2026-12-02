/*
 * run_test_cg_reduced.c -- Reduced-precision CG solvers, as run_test_cg_reduced.m.
 *
 *   CG-FP64-p32:  matrix FP64, p FP32 as operand, y FP64          (cg_p32)
 *   CG-FP64-p16:  matrix FP64, p BF16 as operand, y FP64          (cg_fp64_p16)
 *   CG-FP32:      matrix FP32, x FP32, y FP32                     (cg_fp32)
 *   CG-S32-A64:   matrix, vectors and scalars stored in FP32,
 *                 arithmetic in FP64                              (cg_s32)
 *   CG-FP32-p16:  matrix FP32, p BF16 as operand, y FP32          (cg_p16)
 *
 * Only the solvers selected in bench.run are executed (All_tests sets it).
 * b = A*xact, the FP32 copies and the error checks use the reference kernels
 * (_ref), so all backends solve the same system; only the solver call is
 * timed.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

/* relerr, relresid, cost and the result line of one solve (x in FP64) */
static void finish(const char *name, int mat_id, const sparse_t *A,
                   const double *x, const double *xact, const double *b,
                   double *t, const cg_stats_t *stats, double bytes_per_spmv,
                   double cost_ref, double *tim)
{
  int    m = A->m;
  double relerr, relresid, cost;

  copy_ref(m, x, t);  axpy_ref(m, -1.0, xact, t);
  relerr = nrm2_ref(m, t) / nrm2_ref(m, xact);                        /* norm(x-xact) / norm(xact) */
  spmv_ref(m, A->rows, A->cols, A->values, x, t);  axpy_ref(m, -1.0, b, t);
  relresid = nrm2_ref(m, t) / nrm2_ref(m, b);                         /* norm(A*x-b)  / norm(b)    */
  cost = (stats->iter + 1) * bytes_per_spmv / cost_ref;

  if (bench.enabled)
    disp_bench(name, mat_id, stats->iter, -1, relerr, relresid, stats->breakdown, cost, tim);
  else if (!bench.quiet)
    disp_results_cg(name, mat_id, stats->iter, relerr, relresid, stats->breakdown, cost);
}

void run_test_cg_reduced(int mat_id, const sparse_t *A, const double *M,
                         int max_iter, double tol_res, double cost_ref, bool xpn)
{
  int        i;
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
  cg_memspace_t *memspace =new_memspace(m);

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
  const int     bval8  = 8, bval4 = 4;

  /* CG-FP64-p32:  matrix FP64, p FP32 as operand, y FP64 */
  if (bench.run & SOLVER_FP64_P32) {
    TIMED(tim, bench.reps,
          cg_p32(m, rows, cols, values, M, b, x0, max_iter, tol_res, "", x, &stats, memspace));
    finish(" CG-FP64-p32:  ", mat_id, A, x, xact, b, t, &stats,
           spmv_bytes(m, 1, &nnzA, &bval8, 4, 8, xpn), cost_ref, tim);
  }

  /* CG-FP64-p16:  matrix FP64, p BF16 as operand, y FP64 */
  if (bench.run & SOLVER_FP64_P16) {
    TIMED(tim, bench.reps,
          cg_fp64_p16(m, rows, cols, values, M, b, x0, max_iter, tol_res, "", x, &stats));
    finish(" CG-FP64-p16:  ", mat_id, A, x, xact, b, t, &stats,
           spmv_bytes(m, 1, &nnzA, &bval8, 2, 8, xpn), cost_ref, tim);
  }

  /* CG-FP32, CG-S32-A64 and CG-FP32-p16 work on FP32 copies of the data */
  if (bench.run & (SOLVER_FP32 | SOLVER_S32_A64 | SOLVER_FP32_P16)) {
    float *values32 = xmalloc((size_t) nnzA * sizeof(float));
    float *M32      = xmalloc((size_t) m * sizeof(float));
    float *b32      = xmalloc((size_t) m * sizeof(float));
    float *x032     = xmalloc((size_t) m * sizeof(float));
    float *x32      = xmalloc((size_t) m * sizeof(float));
    to_single_ref((int) nnzA, values, values32);      /* values32 = single(values); */
    to_single_ref(m, M, M32);                         /* M32 = single(M);           */
    to_single_ref(m, b, b32);                         /* b32 = single(b);           */
    to_single_ref(m, x0, x032);                       /* x032 = single(x0);         */

    /* CG-FP32:      matrix FP32, x FP32, y FP32 */
    if (bench.run & SOLVER_FP32) {
      TIMED(tim, bench.reps,
            cg_fp32(m, rows, cols, values32, M32, b32, x032, max_iter, tol_res, "", x32, &stats, memspace));
      to_double_ref(m, x32, x);                       /* x = double(x);             */
      finish(" CG-FP32:      ", mat_id, A, x, xact, b, t, &stats,
             spmv_bytes(m, 1, &nnzA, &bval4, 4, 4, xpn), cost_ref, tim);
    }

    /* CG-S32-A64:   matrix, vectors and scalars stored in FP32, arithmetic in FP64 */
    if (bench.run & SOLVER_S32_A64) {
      TIMED(tim, bench.reps,
            cg_s32(m, rows, cols, values32, M32, b32, x032, max_iter, tol_res, "", x32, &stats, memspace));
      to_double_ref(m, x32, x);                       /* x = double(x);             */
      finish(" CG-S32-A64:   ", mat_id, A, x, xact, b, t, &stats,
             spmv_bytes(m, 1, &nnzA, &bval4, 4, 4, xpn), cost_ref, tim);
    }

    /* CG-FP32-p16:  matrix FP32, p BF16 as operand, y FP32
     * (run_test_cg_reduced.m sets xpn = false before this cost)            */
    if (bench.run & SOLVER_FP32_P16) {
      TIMED(tim, bench.reps,
            cg_p16(m, rows, cols, values32, M32, b32, x032, max_iter, tol_res, "", x32, &stats));
      to_double_ref(m, x32, x);                       /* x = double(x);             */
      finish(" CG-FP32-p16:  ", mat_id, A, x, xact, b, t, &stats,
             spmv_bytes(m, 1, &nnzA, &bval4, 2, 4, false), cost_ref, tim);
    }

    free(values32);  free(M32);  free(b32);  free(x032);  free(x32);
  }

  free(xact);  free(b);  free(x0);  free(x);  free(t);  free(tim); free_memspace(memspace);
}
