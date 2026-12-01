#if defined(__aarch64__) && defined(__ARM_NEON)   /* NEON backend: only on AArch64 */
/*
 * spmv_neon.c -- SpMV kernels with NEON intrinsics ("neon" backend),
 *                y = A*x with A in CSR (rows, cols, values).
 *
 * Same scheme as spmv_rvv.c, one function per type combination:
 *
 *   spmv_neon       FP64 matrix, operand, accumulation and result
 *   spmv_fp32_neon  FP32 matrix, operand, accumulation and result
 *   spmv_p32_neon   FP64 matrix, FP32 operand (CG-FP64-p32's p), FP64
 *                   accumulation and result: x is widened (exact)
 *   spmv_s32_neon   FP32 matrix and operand, FP64 accumulation (both widened,
 *                   the product is exact), result rounded to FP32
 *   spmv_p16d_neon  FP64 matrix, BF16 operand (CG-FP64-p16's p) widened to
 *                   FP64 (exact), FP64 accumulation and result
 *   spmv_p16_neon   FP32 matrix, BF16 operand (CG-FP32-p16's p), FP32
 *                   accumulation and result
 *   spmv_bf16_neon  BF16 matrix and operand (cg_bf16), FP32 accumulation
 *                   (each product is exact), result rounded to BF16
 *   spmv_adaptive_neon  A1*x + A2*x + A3*x with A1 in FP64, A2 in FP32, A3
 *                   in BF16 (CG-adaptive), FP64 operand and accumulation
 *
 * BF16 numbers are widened to FP32 with vshll_n_u16(h, 16) (exact): NEON of
 * ARMv8.0 has no BF16 instructions.  The BF16 operand is gathered 16 bits
 * per lane, so it needs no padding here.
 *
 * NEON has no gather instruction, so the x(cols) of each strip are loaded
 * lane by lane (vld1q_dup + vld1q_lane) into a vector.  The values of a row
 * are loaded as vectors, multiplied by the gathered x and added with an FMA
 * into two vector accumulators; their lanes are added at the end of the
 * row (vaddvq), and the last entries of a row are done one by one.
 * Single-threaded, like the rvv backend.
 */
#include <arm_neon.h>
#include <math.h>

#include "cg_tests.h"

/* x(c[0]), x(c[1]) as a vector of 2 doubles */
static inline float64x2_t gather2_f64(const double *x, const int *c)
{
  float64x2_t v = vld1q_dup_f64(x + c[0]);
  return vld1q_lane_f64(x + c[1], v, 1);
}

/* x(c[0..3]) as a vector of 4 floats */
static inline float32x4_t gather4_f32(const float *x, const int *c)
{
  float32x4_t v = vld1q_dup_f32(x + c[0]);
  v = vld1q_lane_f32(x + c[1], v, 1);
  v = vld1q_lane_f32(x + c[2], v, 2);
  return vld1q_lane_f32(x + c[3], v, 3);
}

/* x(c[0..3]) of a BF16 vector, widened to 4 floats (exact) */
static inline float32x4_t gather4_bf16(const uint16_t *x, const int *c)
{
  uint16x4_t h = vld1_dup_u16(x + c[0]);
  h = vld1_lane_u16(x + c[1], h, 1);
  h = vld1_lane_u16(x + c[2], h, 2);
  h = vld1_lane_u16(x + c[3], h, 3);
  return vreinterpretq_f32_u32(vshll_n_u16(h, 16));
}

/* 4 BF16 patterns -> 4 floats (exact) */
static inline float32x4_t bf16x4_to_f32(uint16x4_t h)
{
  return vreinterpretq_f32_u32(vshll_n_u16(h, 16));
}

/* x(c[0]), x(c[1]) in FP32, widened to 2 doubles (exact) */
static inline float64x2_t gather2_f32_to_f64(const float *x, const int *c)
{
  float32x2_t v = vld1_dup_f32(x + c[0]);
  return vcvt_f64_f32(vld1_lane_f32(x + c[1], v, 1));
}

void spmv_neon(int m, const int *rows, const int *cols, const double *values,
               const double *x, double *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0;
    double t;

    for (; k + 4 <= end; k += 4) {
      a0 = vfmaq_f64(a0, vld1q_f64(values + k),     gather2_f64(x, cols + k));
      a1 = vfmaq_f64(a1, vld1q_f64(values + k + 2), gather2_f64(x, cols + k + 2));
    }
    if (k + 2 <= end) {
      a0 = vfmaq_f64(a0, vld1q_f64(values + k), gather2_f64(x, cols + k));
      k += 2;
    }
    t = vaddvq_f64(vaddq_f64(a0, a1));
    if (k < end) t = fma(values[k], x[cols[k]], t);
    y[row] = t;
  }
}

void spmv_fp32_neon(int m, const int *rows, const int *cols, const float *values,
                    const float *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    float t;

    for (; k + 8 <= end; k += 8) {
      a0 = vfmaq_f32(a0, vld1q_f32(values + k),     gather4_f32(x, cols + k));
      a1 = vfmaq_f32(a1, vld1q_f32(values + k + 4), gather4_f32(x, cols + k + 4));
    }
    if (k + 4 <= end) {
      a0 = vfmaq_f32(a0, vld1q_f32(values + k), gather4_f32(x, cols + k));
      k += 4;
    }
    t = vaddvq_f32(vaddq_f32(a0, a1));
    for (; k < end; k++) t = fmaf(values[k], x[cols[k]], t);
    y[row] = t;
  }
}

void spmv_p32_neon(int m, const int *rows, const int *cols, const double *values,
                   const float *x, double *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0;
    double t;

    for (; k + 4 <= end; k += 4) {
      a0 = vfmaq_f64(a0, vld1q_f64(values + k),     gather2_f32_to_f64(x, cols + k));
      a1 = vfmaq_f64(a1, vld1q_f64(values + k + 2), gather2_f32_to_f64(x, cols + k + 2));
    }
    if (k + 2 <= end) {
      a0 = vfmaq_f64(a0, vld1q_f64(values + k), gather2_f32_to_f64(x, cols + k));
      k += 2;
    }
    t = vaddvq_f64(vaddq_f64(a0, a1));
    if (k < end) t = fma(values[k], (double) x[cols[k]], t);
    y[row] = t;
  }
}

void spmv_s32_neon(int m, const int *rows, const int *cols, const float *values,
                   const float *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0;          /* FP64 accumulators */
    double t;

    for (; k + 4 <= end; k += 4) {
      float32x4_t va = vld1q_f32(values + k);
      float32x4_t vx = gather4_f32(x, cols + k);
      /* FP32 operands widened to FP64: product exact, sum in FP64 */
      a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(va)), vcvt_f64_f32(vget_low_f32(vx)));
      a1 = vfmaq_f64(a1, vcvt_high_f64_f32(va),          vcvt_high_f64_f32(vx));
    }
    t = vaddvq_f64(vaddq_f64(a0, a1));
    for (; k < end; k++) t = fma((double) values[k], (double) x[cols[k]], t);
    y[row] = (float) t;
  }
}

void spmv_p16_neon(int m, const int *rows, const int *cols, const float *values,
                   const uint16_t *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    float t;

    for (; k + 8 <= end; k += 8) {
      a0 = vfmaq_f32(a0, vld1q_f32(values + k),     gather4_bf16(x, cols + k));
      a1 = vfmaq_f32(a1, vld1q_f32(values + k + 4), gather4_bf16(x, cols + k + 4));
    }
    if (k + 4 <= end) {
      a0 = vfmaq_f32(a0, vld1q_f32(values + k), gather4_bf16(x, cols + k));
      k += 4;
    }
    t = vaddvq_f32(vaddq_f32(a0, a1));
    for (; k < end; k++) t = fmaf(values[k], bf16_to_float(x[cols[k]]), t);
    y[row] = t;
  }
}

void spmv_bf16_neon(int m, const int *rows, const int *cols, const uint16_t *values,
                    const uint16_t *x, uint16_t *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    float t;

    for (; k + 8 <= end; k += 8) {
      uint16x8_t h = vld1q_u16(values + k);
      a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)),
                     gather4_bf16(x, cols + k));
      a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(h, 16)),
                     gather4_bf16(x, cols + k + 4));
    }
    if (k + 4 <= end) {
      a0 = vfmaq_f32(a0, bf16x4_to_f32(vld1_u16(values + k)), gather4_bf16(x, cols + k));
      k += 4;
    }
    t = vaddvq_f32(vaddq_f32(a0, a1));
    for (; k < end; k++) t = fmaf(bf16_to_float(values[k]), bf16_to_float(x[cols[k]]), t);
    y[row] = float_to_bf16(t);
  }
}

void spmv_adaptive_neon(const adaptive_t *S, const double *x, double *y)
{
  for (int row = 0; row < S->m; ++row) {
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0;
    double t = 0.0;
    int    k, end;

    /* A1: FP64 values */
    for (k = S->rows1[row], end = S->rows1[row + 1]; k + 4 <= end; k += 4) {
      a0 = vfmaq_f64(a0, vld1q_f64(S->values1 + k),     gather2_f64(x, S->cols1 + k));
      a1 = vfmaq_f64(a1, vld1q_f64(S->values1 + k + 2), gather2_f64(x, S->cols1 + k + 2));
    }
    for (; k < end; k++) t = fma(S->values1[k], x[S->cols1[k]], t);

    /* A2: FP32 values, widened (exact) */
    for (k = S->rows2[row], end = S->rows2[row + 1]; k + 4 <= end; k += 4) {
      float32x4_t v = vld1q_f32(S->values2 + k);
      a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(v)), gather2_f64(x, S->cols2 + k));
      a1 = vfmaq_f64(a1, vcvt_high_f64_f32(v),          gather2_f64(x, S->cols2 + k + 2));
    }
    for (; k < end; k++) t = fma((double) S->values2[k], x[S->cols2[k]], t);

    /* A3: BF16 values, widened to FP32 and then FP64 (exact) */
    for (k = S->rows3[row], end = S->rows3[row + 1]; k + 4 <= end; k += 4) {
      float32x4_t v = bf16x4_to_f32(vld1_u16(S->values3 + k));
      a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(v)), gather2_f64(x, S->cols3 + k));
      a1 = vfmaq_f64(a1, vcvt_high_f64_f32(v),          gather2_f64(x, S->cols3 + k + 2));
    }
    for (; k < end; k++) t = fma((double) bf16_to_float(S->values3[k]), x[S->cols3[k]], t);

    y[row] = vaddvq_f64(vaddq_f64(a0, a1)) + t;
  }
}

void spmv_p16d_neon(int m, const int *rows, const int *cols, const double *values,
                    const uint16_t *x, double *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0;
    double t;

    for (; k + 4 <= end; k += 4) {
      float32x4_t v = gather4_bf16(x, cols + k);
      a0 = vfmaq_f64(a0, vld1q_f64(values + k),     vcvt_f64_f32(vget_low_f32(v)));
      a1 = vfmaq_f64(a1, vld1q_f64(values + k + 2), vcvt_high_f64_f32(v));
    }
    t = vaddvq_f64(vaddq_f64(a0, a1));
    for (; k < end; k++) t = fma(values[k], (double) bf16_to_float(x[cols[k]]), t);
    y[row] = t;
  }
}
#endif
