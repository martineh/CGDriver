/*
 * spmv.c -- Reference SpMV kernels, y = A*x with A in CSR
 *           (rows = row pointer, cols, values).
 *
 * These are the baseline ("ref" backend).  The solvers call spmv,
 * spmv_fp32, spmv_p32 and spmv_s32, which backend.c sends to the active
 * backend; a backend without its own version of a kernel uses these.
 *
 * Octave counterpart (spmv.m), with A given as COO triplets from find(A):
 *     products = values .* x(cols);
 *     y = accumarray(rows, products, [m, 1], @(v) sum(v, "native"), 0);
 *
 * Both versions add the products of a row in increasing column order,
 * starting from 0, so they round identically.
 *
 *   spmv_ref       FP64 matrix, operand and arithmetic
 *   spmv_fp32_ref  FP32 matrix, operand and arithmetic (like sum(v, "native")
 *                  on single data)
 *   spmv_p32_ref   FP64 matrix, FP32 operand (p), FP64 arithmetic and result
 *   spmv_s32_ref   FP32 matrix and operand, FP64 arithmetic, result rounded
 *                  to FP32 once per row
 */
#include "cg_tests.h"

void spmv_ref(int m, const int *rows, const int *cols, const double *values,
          const double *x, double *y)
{
  int i, k;

  for (i = 0; i < m; i++) {
    double t = 0.0;
    for (k = rows[i]; k < rows[i + 1]; k++) t += values[k] * x[cols[k]];
    y[i] = t;
  }
}

void spmv_fp32_ref(int m, const int *rows, const int *cols, const float *values,
               const float *x, float *y)
{
  int i, k;

  for (i = 0; i < m; i++) {
    float t = 0.0f;
    for (k = rows[i]; k < rows[i + 1]; k++) t += values[k] * x[cols[k]];
    y[i] = t;
  }
}

void spmv_p32_ref(int m, const int *rows, const int *cols, const double *values,
              const float *x, double *y)
{
  int i, k;

  for (i = 0; i < m; i++) {
    double t = 0.0;
    for (k = rows[i]; k < rows[i + 1]; k++) t += values[k] * (double) x[cols[k]];
    y[i] = t;
  }
}

void spmv_s32_ref(int m, const int *rows, const int *cols, const float *values,
              const float *x, float *y)
{
  int i, k;

  for (i = 0; i < m; i++) {
    double t = 0.0;
    for (k = rows[i]; k < rows[i + 1]; k++) t += (double) values[k] * (double) x[cols[k]];
    y[i] = (float) t;
  }
}
