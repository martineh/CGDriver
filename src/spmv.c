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
 *   spmv_p16_ref   FP32 matrix, BF16 operand (p of CG-FP32-p16), FP32
 *                  arithmetic and result.  Octave gets the same numbers by
 *                  calling spmv with p = bf16_to_single(single_to_bf16(...)).
 *   spmv_p16d_ref  FP64 matrix, BF16 operand (p of CG-FP64-p16), FP64
 *                  arithmetic and result (Octave: spmv with the FP64 p
 *                  holding BF16 values)
 *   spmv_bf16_ref  BF16 matrix and operand (cg_bf16), FP32 arithmetic (each
 *                  product is exact), result rounded to BF16.  Octave:
 *                  bf16_to_single(single_to_bf16(spmv(...))) with the BF16
 *                  values and operand converted to single.
 *   spmv_adaptive_ref  y = S*x for the split matrix of CG-adaptive, as
 *                  Octave's S*x with S = sparse(A1) + sparse(A2) + sparse(A3)
 *                  (run_test_cg_adaptive.m and spmv_adaptive.m): every entry
 *                  of row i, whatever its part, is added in increasing column
 *                  order in FP64, so the three parts (each with its columns
 *                  in increasing order) are merged column by column.  The
 *                  values stay in their storage precision (FP64, FP32, BF16)
 *                  and are widened exactly to FP64.
 */
#include <limits.h>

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

void spmv_p16_ref(int m, const int *rows, const int *cols, const float *values,
                  const uint16_t *x, float *y)
{
  int i, k;

  for (i = 0; i < m; i++) {
    float t = 0.0f;
    for (k = rows[i]; k < rows[i + 1]; k++) t += values[k] * bf16_to_float(x[cols[k]]);
    y[i] = t;
  }
}

void spmv_adaptive_ref(const adaptive_t *S, const double *x, double *y)
{
  int i;

  /* S merged once (adaptive_merge): an FP64 SpMV, Octave's S*x */
  if (S->values_s != NULL) {
    spmv_ref(S->m, S->rows_s, S->cols_s, S->values_s, x, y);
    return;
  }

  for (i = 0; i < S->m; i++) {
    int    k1 = S->rows1[i], e1 = S->rows1[i + 1];
    int    k2 = S->rows2[i], e2 = S->rows2[i + 1];
    int    k3 = S->rows3[i], e3 = S->rows3[i + 1];
    double t  = 0.0;

    /* Merge the three parts of row i by column: each column is in one part */
    for (;;) {
      int c1 = k1 < e1 ? S->cols1[k1] : INT_MAX;
      int c2 = k2 < e2 ? S->cols2[k2] : INT_MAX;
      int c3 = k3 < e3 ? S->cols3[k3] : INT_MAX;

      if (c1 < c2 && c1 < c3) {
        t += S->values1[k1++] * x[c1];                              /* FP64 */
      } else if (c2 < c3) {
        t += (double) S->values2[k2++] * x[c2];                     /* FP32 */
      } else if (c3 != INT_MAX) {
        t += (double) bf16_to_float(S->values3[k3++]) * x[c3];      /* BF16 */
      } else {
        break;                                                      /* row done */
      }
    }
    y[i] = t;
  }
}

void spmv_bf16_ref(int m, const int *rows, const int *cols, const uint16_t *values,
                   const uint16_t *x, uint16_t *y)
{
  int i, k;

  for (i = 0; i < m; i++) {
    float t = 0.0f;
    for (k = rows[i]; k < rows[i + 1]; k++)
      t += bf16_to_float(values[k]) * bf16_to_float(x[cols[k]]);
    y[i] = float_to_bf16(t);
  }
}

void spmv_p16d_ref(int m, const int *rows, const int *cols, const double *values,
                   const uint16_t *x, double *y)
{
  int i, k;

  for (i = 0; i < m; i++) {
    double t = 0.0;
    for (k = rows[i]; k < rows[i + 1]; k++) t += values[k] * (double) bf16_to_float(x[cols[k]]);
    y[i] = t;
  }
}
