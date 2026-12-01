#if defined(__aarch64__) && defined(__ARM_NEON)   /* NEON backend: only on AArch64 */
/*
 * kernels_neon.c -- Vector kernels of CG with NEON intrinsics ("neon" backend).
 *
 * Same operations and names as the reference kernels in kernels.c, with the
 * suffix _neon, written directly with the AArch64 NEON intrinsics of
 * <arm_neon.h> (the counterpart of kernels_rvv.c on ARM).  NEON registers
 * are 128 bits: float64x2_t holds 2 doubles and float32x4_t 4 floats.
 * Single-threaded, like the rvv backend.
 *
 *   axpy  y = y + alpha*x    vfmaq (fused multiply-add)
 *   aypx  y = x + alpha*y    vfmaq
 *   dot   x'*y               vfmaq into 4 vector accumulators (to hide the
 *                            FMA latency), one vaddvq at the end
 *   nrm2  sqrt(x'*x)         as the rvv backend; if the sum of squares
 *                            overflows or underflows, the scaled reference
 *                            nrm2 is used
 *
 * p32 variants (FP64 arithmetic, the operand p stored in FP32): p is widened
 * with vcvt_f64_f32 / vcvt_high_f64_f32 (exact) and narrowed with
 * vcvt_f32_f64 / vcvt_high_f32_f64 (round to nearest).
 * s32 variants (FP32 storage, FP64 arithmetic): the floats are widened to
 * FP64 and combined with an FMA (the product of two floats is exact in
 * FP64, so the FMA rounds exactly like the reference), and the result is
 * narrowed to FP32 once.  vmul_s32 multiplies in FP32: the product of two
 * floats is exact in FP64, so rounding it to FP32 gives the same value.
 *
 * p16d variants (FP64 arithmetic, p stored in BF16; FP64 -> BF16 is
 * round_to_bf16 on the 64-bit pattern, then an exact conversion to FP32 and
 * BF16), p16 variants (FP32 arithmetic, the operand p stored in BF16) and bf16
 * variants (every vector in BF16, FP32 arithmetic): ARMv8.0 (Cortex-A57 of
 * the Jetson Nano) has no BF16 instructions, so the conversions are integer
 * operations, as in single_to_bf16.m / bf16_to_single.m:
 *   BF16 -> FP32  vshll_n_u16(h, 16): the pattern becomes the upper half of
 *                 a 32-bit word (exact)
 *   FP32 -> BF16  add 0x7FFF plus the lowest kept bit, keep the upper half
 *                 with vshrn_n_u32 (round to nearest, ties to even)
 * The product of two BF16 numbers is exact in FP32, so in vmul_bf16 and
 * dot_bf16 only the sums and the final rounding to BF16 can differ.
 *
 * The main loops take 4 (FP64) or 8 (FP32, BF16) elements per iteration;
 * the last elements are done one by one.  These kernels use FMA, and
 * dot/nrm2 add in a different order than the reference, so results differ
 * from it in the last bits.
 */
#include <arm_neon.h>
#include <float.h>
#include <math.h>

#include "cg_tests.h"

/* Sum of 4 accumulators of 2 doubles */
static inline double sum4_f64(float64x2_t a0, float64x2_t a1, float64x2_t a2, float64x2_t a3)
{
  return vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
}

/* 4 floats -> 2 + 2 doubles (exact) */
#define WIDEN_LO(v) vcvt_f64_f32(vget_low_f32(v))
#define WIDEN_HI(v) vcvt_high_f64_f32(v)

/* 2 + 2 doubles -> 4 floats (round to nearest) */
#define NARROW(lo, hi) vcvt_high_f32_f64(vcvt_f32_f64(lo), hi)

/* ---- BF16 <-> FP32 ------------------------------------------------------ */

/* 4 BF16 patterns -> 4 floats (exact) */
static inline float32x4_t bf16x4_to_f32(uint16x4_t h)
{
  return vreinterpretq_f32_u32(vshll_n_u16(h, 16));
}

/* 4 floats -> 4 BF16 patterns, round to nearest, ties to even */
static inline uint16x4_t f32_to_bf16x4(float32x4_t v)
{
  uint32x4_t u   = vreinterpretq_u32_f32(v);
  uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
  u = vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7FFF)), lsb);
  return vshrn_n_u32(u, 16);
}

/* 8 BF16 patterns (one uint16x8_t) -> elements 0..3 and 4..7 as floats */
#define BF16_LO(h) vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16))
#define BF16_HI(h) vreinterpretq_f32_u32(vshll_high_n_u16((h), 16))

/* 4 + 4 floats -> 8 BF16 patterns stored at p */
#define STORE8_BF16(p, lo, hi) vst1q_u16((p), vcombine_u16(f32_to_bf16x4(lo), f32_to_bf16x4(hi)))

/* 2 doubles rounded to BF16 precision (round_to_bf16.m), still doubles */
static inline float64x2_t round_f64_bf16(float64x2_t v)
{
  uint64x2_t u   = vreinterpretq_u64_f64(v);
  uint64x2_t lsb = vandq_u64(vshrq_n_u64(u, 45), vdupq_n_u64(1));
  u = vaddq_u64(vaddq_u64(u, vdupq_n_u64((UINT64_C(1) << 44) - 1)), lsb);
  u = vandq_u64(u, vdupq_n_u64(~((UINT64_C(1) << 45) - 1)));
  return vreinterpretq_f64_u64(u);
}

/* 2 + 2 doubles -> 4 BF16 patterns, rounded once (double_to_bf16.m): the
 * rounded doubles convert to FP32 exactly, then to BF16 exactly */
static inline uint16x4_t f64_to_bf16x4(float64x2_t lo, float64x2_t hi)
{
  return f32_to_bf16x4(vcvt_high_f32_f64(vcvt_f32_f64(round_f64_bf16(lo)), round_f64_bf16(hi)));
}

/* ---------------------------------------------------------------- FP64 -- */

void copy_neon(int n, const double *x, double *y)
{
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    vst1q_f64(y + i,     vld1q_f64(x + i));
    vst1q_f64(y + i + 2, vld1q_f64(x + i + 2));
  }
  for (; i < n; i++) y[i] = x[i];
}

void axpy_neon(int n, double alpha, const double *x, double *y)
{
  const float64x2_t va = vdupq_n_f64(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float64x2_t y0 = vld1q_f64(y + i), y1 = vld1q_f64(y + i + 2);
    y0 = vfmaq_f64(y0, vld1q_f64(x + i),     va);              /* y + x*alpha */
    y1 = vfmaq_f64(y1, vld1q_f64(x + i + 2), va);
    vst1q_f64(y + i, y0);  vst1q_f64(y + i + 2, y1);
  }
  for (; i < n; i++) y[i] = fma(alpha, x[i], y[i]);
}

void aypx_neon(int n, double alpha, const double *x, double *y)
{
  const float64x2_t va = vdupq_n_f64(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float64x2_t r0 = vfmaq_f64(vld1q_f64(x + i),     vld1q_f64(y + i),     va);  /* x + y*alpha */
    float64x2_t r1 = vfmaq_f64(vld1q_f64(x + i + 2), vld1q_f64(y + i + 2), va);
    vst1q_f64(y + i, r0);  vst1q_f64(y + i + 2, r1);
  }
  for (; i < n; i++) y[i] = fma(alpha, y[i], x[i]);
}

double dot_neon(int n, const double *x, const double *y)
{
  float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    a0 = vfmaq_f64(a0, vld1q_f64(x + i),     vld1q_f64(y + i));
    a1 = vfmaq_f64(a1, vld1q_f64(x + i + 2), vld1q_f64(y + i + 2));
    a2 = vfmaq_f64(a2, vld1q_f64(x + i + 4), vld1q_f64(y + i + 4));
    a3 = vfmaq_f64(a3, vld1q_f64(x + i + 6), vld1q_f64(y + i + 6));
  }
  for (; i + 2 <= n; i += 2) a0 = vfmaq_f64(a0, vld1q_f64(x + i), vld1q_f64(y + i));
  s = sum4_f64(a0, a1, a2, a3);
  for (; i < n; i++) s = fma(x[i], y[i], s);
  return s;
}

double nrm2_neon(int n, const double *x)
{
  double ss = dot_neon(n, x, x);
  if (ss >= DBL_MIN / DBL_EPSILON && ss <= DBL_MAX) return sqrt(ss);
  return nrm2_ref(n, x);                  /* zero, tiny, huge, Inf or NaN */
}

void vmul_neon(int n, const double *x, const double *y, double *z)
{
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    vst1q_f64(z + i,     vmulq_f64(vld1q_f64(x + i),     vld1q_f64(y + i)));
    vst1q_f64(z + i + 2, vmulq_f64(vld1q_f64(x + i + 2), vld1q_f64(y + i + 2)));
  }
  for (; i < n; i++) z[i] = x[i] * y[i];
}

/* ---------------------------------------------------------------- FP32 -- */

void copy_fp32_neon(int n, const float *x, float *y)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(y + i,     vld1q_f32(x + i));
    vst1q_f32(y + i + 4, vld1q_f32(x + i + 4));
  }
  for (; i < n; i++) y[i] = x[i];
}

void axpy_fp32_neon(int n, float alpha, const float *x, float *y)
{
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t y0 = vld1q_f32(y + i), y1 = vld1q_f32(y + i + 4);
    y0 = vfmaq_f32(y0, vld1q_f32(x + i),     va);
    y1 = vfmaq_f32(y1, vld1q_f32(x + i + 4), va);
    vst1q_f32(y + i, y0);  vst1q_f32(y + i + 4, y1);
  }
  for (; i < n; i++) y[i] = fmaf(alpha, x[i], y[i]);
}

void aypx_fp32_neon(int n, float alpha, const float *x, float *y)
{
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t r0 = vfmaq_f32(vld1q_f32(x + i),     vld1q_f32(y + i),     va);
    float32x4_t r1 = vfmaq_f32(vld1q_f32(x + i + 4), vld1q_f32(y + i + 4), va);
    vst1q_f32(y + i, r0);  vst1q_f32(y + i + 4, r1);
  }
  for (; i < n; i++) y[i] = fmaf(alpha, y[i], x[i]);
}

float dot_fp32_neon(int n, const float *x, const float *y)
{
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
  float s;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    a0 = vfmaq_f32(a0, vld1q_f32(x + i),      vld1q_f32(y + i));
    a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4),  vld1q_f32(y + i + 4));
    a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8),  vld1q_f32(y + i + 8));
    a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12), vld1q_f32(y + i + 12));
  }
  for (; i + 4 <= n; i += 4) a0 = vfmaq_f32(a0, vld1q_f32(x + i), vld1q_f32(y + i));
  s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
  for (; i < n; i++) s = fmaf(x[i], y[i], s);
  return s;
}

float nrm2_fp32_neon(int n, const float *x)
{
  float ss = dot_fp32_neon(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_fp32_ref(n, x);
}

void vmul_fp32_neon(int n, const float *x, const float *y, float *z)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(z + i,     vmulq_f32(vld1q_f32(x + i),     vld1q_f32(y + i)));
    vst1q_f32(z + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vld1q_f32(y + i + 4)));
  }
  for (; i < n; i++) z[i] = x[i] * y[i];
}

/* ------------------------------------------- p32: FP64, p stored in FP32 -- */

/* y = y + alpha*x, x in FP32 */
void axpy_p32_neon(int n, double alpha, const float *x, double *y)
{
  const float64x2_t va = vdupq_n_f64(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t x32 = vld1q_f32(x + i);
    float64x2_t y0 = vfmaq_f64(vld1q_f64(y + i),     WIDEN_LO(x32), va);
    float64x2_t y1 = vfmaq_f64(vld1q_f64(y + i + 2), WIDEN_HI(x32), va);
    vst1q_f64(y + i, y0);  vst1q_f64(y + i + 2, y1);
  }
  for (; i < n; i++) y[i] = fma(alpha, (double) x[i], y[i]);
}

/* y = single(x + alpha*y), y in FP32, computed in FP64 */
void aypx_p32_neon(int n, double alpha, const double *x, float *y)
{
  const float64x2_t va = vdupq_n_f64(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t y32 = vld1q_f32(y + i);
    float64x2_t r0 = vfmaq_f64(vld1q_f64(x + i),     WIDEN_LO(y32), va);
    float64x2_t r1 = vfmaq_f64(vld1q_f64(x + i + 2), WIDEN_HI(y32), va);
    vst1q_f32(y + i, NARROW(r0, r1));
  }
  for (; i < n; i++) y[i] = (float) fma(alpha, (double) y[i], x[i]);
}

/* x'*y, x in FP32, sum in FP64 */
double dot_p32_neon(int n, const float *x, const double *y)
{
  float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
    a0 = vfmaq_f64(a0, WIDEN_LO(x0), vld1q_f64(y + i));
    a1 = vfmaq_f64(a1, WIDEN_HI(x0), vld1q_f64(y + i + 2));
    a2 = vfmaq_f64(a2, WIDEN_LO(x1), vld1q_f64(y + i + 4));
    a3 = vfmaq_f64(a3, WIDEN_HI(x1), vld1q_f64(y + i + 6));
  }
  s = sum4_f64(a0, a1, a2, a3);
  for (; i < n; i++) s = fma((double) x[i], y[i], s);
  return s;
}

/* ------------------------- s32: FP32 storage, FP64 arithmetic, FP32 result -- */

void axpy_s32_neon(int n, float alpha, const float *x, float *y)
{
  const float64x2_t va = vdupq_n_f64((double) alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t x32 = vld1q_f32(x + i), y32 = vld1q_f32(y + i);
    float64x2_t r0 = vfmaq_f64(WIDEN_LO(y32), WIDEN_LO(x32), va);   /* y + x*alpha */
    float64x2_t r1 = vfmaq_f64(WIDEN_HI(y32), WIDEN_HI(x32), va);
    vst1q_f32(y + i, NARROW(r0, r1));
  }
  for (; i < n; i++) y[i] = (float) fma((double) alpha, (double) x[i], (double) y[i]);
}

void aypx_s32_neon(int n, float alpha, const float *x, float *y)
{
  const float64x2_t va = vdupq_n_f64((double) alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t x32 = vld1q_f32(x + i), y32 = vld1q_f32(y + i);
    float64x2_t r0 = vfmaq_f64(WIDEN_LO(x32), WIDEN_LO(y32), va);   /* x + y*alpha */
    float64x2_t r1 = vfmaq_f64(WIDEN_HI(x32), WIDEN_HI(y32), va);
    vst1q_f32(y + i, NARROW(r0, r1));
  }
  for (; i < n; i++) y[i] = (float) fma((double) alpha, (double) y[i], (double) x[i]);
}

/* x'*y with FP32 data, sum in FP64 (not rounded) */
static double dot_s32_fp64_neon(int n, const float *x, const float *y)
{
  float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
    float32x4_t y0 = vld1q_f32(y + i), y1 = vld1q_f32(y + i + 4);
    a0 = vfmaq_f64(a0, WIDEN_LO(x0), WIDEN_LO(y0));
    a1 = vfmaq_f64(a1, WIDEN_HI(x0), WIDEN_HI(y0));
    a2 = vfmaq_f64(a2, WIDEN_LO(x1), WIDEN_LO(y1));
    a3 = vfmaq_f64(a3, WIDEN_HI(x1), WIDEN_HI(y1));
  }
  s = sum4_f64(a0, a1, a2, a3);
  for (; i < n; i++) s = fma((double) x[i], (double) y[i], s);
  return s;
}

float dot_s32_neon(int n, const float *x, const float *y)
{
  return (float) dot_s32_fp64_neon(n, x, y);
}

/* squares of floats cannot overflow or underflow in FP64: no fallback needed */
float nrm2_s32_neon(int n, const float *x)
{
  return (float) sqrt(dot_s32_fp64_neon(n, x, x));
}

void vmul_s32_neon(int n, const float *x, const float *y, float *z)
{
  vmul_fp32_neon(n, x, y, z);             /* same result, see the header */
}

/* --------------------------------------------------------- Conversions -- */

void to_single_neon(int n, const double *x, float *x32)
{
  int i = 0;
  for (; i + 4 <= n; i += 4)
    vst1q_f32(x32 + i, NARROW(vld1q_f64(x + i), vld1q_f64(x + i + 2)));
  for (; i < n; i++) x32[i] = (float) x[i];
}

void to_double_neon(int n, const float *x32, double *x)
{
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t v = vld1q_f32(x32 + i);
    vst1q_f64(x + i,     WIDEN_LO(v));
    vst1q_f64(x + i + 2, WIDEN_HI(v));
  }
  for (; i < n; i++) x[i] = (double) x32[i];
}

/* ------------------------------------------ p16: FP32, p stored in BF16 -- */

/* x16 = single_to_bf16(x) */
void to_bf16_neon(int n, const float *x, uint16_t *x16)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) STORE8_BF16(x16 + i, vld1q_f32(x + i), vld1q_f32(x + i + 4));
  for (; i < n; i++) x16[i] = float_to_bf16(x[i]);
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16_neon(int n, float alpha, const uint16_t *x, float *y)
{
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    uint16x8_t  h  = vld1q_u16(x + i);
    float32x4_t y0 = vfmaq_f32(vld1q_f32(y + i),     BF16_LO(h), va);   /* y + x*alpha */
    float32x4_t y1 = vfmaq_f32(vld1q_f32(y + i + 4), BF16_HI(h), va);
    vst1q_f32(y + i, y0);  vst1q_f32(y + i + 4, y1);
  }
  for (; i < n; i++) y[i] = fmaf(alpha, bf16_to_float(x[i]), y[i]);
}

/* y = single_to_bf16(x + alpha*y), y in BF16, computed in FP32 */
void aypx_p16_neon(int n, float alpha, const float *x, uint16_t *y)
{
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    uint16x8_t  h  = vld1q_u16(y + i);
    float32x4_t r0 = vfmaq_f32(vld1q_f32(x + i),     BF16_LO(h), va);   /* x + y*alpha */
    float32x4_t r1 = vfmaq_f32(vld1q_f32(x + i + 4), BF16_HI(h), va);
    STORE8_BF16(y + i, r0, r1);
  }
  for (; i < n; i++) y[i] = float_to_bf16(fmaf(alpha, bf16_to_float(y[i]), x[i]));
}

/* x'*y, x in BF16, sum in FP32 */
float dot_p16_neon(int n, const uint16_t *x, const float *y)
{
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
  float s;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    uint16x8_t h0 = vld1q_u16(x + i), h1 = vld1q_u16(x + i + 8);
    a0 = vfmaq_f32(a0, BF16_LO(h0), vld1q_f32(y + i));
    a1 = vfmaq_f32(a1, BF16_HI(h0), vld1q_f32(y + i + 4));
    a2 = vfmaq_f32(a2, BF16_LO(h1), vld1q_f32(y + i + 8));
    a3 = vfmaq_f32(a3, BF16_HI(h1), vld1q_f32(y + i + 12));
  }
  for (; i + 4 <= n; i += 4) a0 = vfmaq_f32(a0, bf16x4_to_f32(vld1_u16(x + i)), vld1q_f32(y + i));
  s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
  for (; i < n; i++) s = fmaf(bf16_to_float(x[i]), y[i], s);
  return s;
}

/* ------------------------ bf16: every vector in BF16, FP32 arithmetic -- */

/* y = x (bit patterns) */
void copy_bf16_neon(int n, const uint16_t *x, uint16_t *y)
{
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_u16(y + i,     vld1q_u16(x + i));
    vst1q_u16(y + i + 8, vld1q_u16(x + i + 8));
  }
  for (; i < n; i++) y[i] = x[i];
}

/* y = bf16(y + alpha*x) */
void axpy_bf16_neon(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    uint16x8_t  hx = vld1q_u16(x + i), hy = vld1q_u16(y + i);
    float32x4_t r0 = vfmaq_f32(BF16_LO(hy), BF16_LO(hx), va);           /* y + x*alpha */
    float32x4_t r1 = vfmaq_f32(BF16_HI(hy), BF16_HI(hx), va);
    STORE8_BF16(y + i, r0, r1);
  }
  for (; i < n; i++) y[i] = float_to_bf16(fmaf(alpha, bf16_to_float(x[i]), bf16_to_float(y[i])));
}

/* y = bf16(x + alpha*y) */
void aypx_bf16_neon(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  const float32x4_t va = vdupq_n_f32(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    uint16x8_t  hx = vld1q_u16(x + i), hy = vld1q_u16(y + i);
    float32x4_t r0 = vfmaq_f32(BF16_LO(hx), BF16_LO(hy), va);           /* x + y*alpha */
    float32x4_t r1 = vfmaq_f32(BF16_HI(hx), BF16_HI(hy), va);
    STORE8_BF16(y + i, r0, r1);
  }
  for (; i < n; i++) y[i] = float_to_bf16(fmaf(alpha, bf16_to_float(y[i]), bf16_to_float(x[i])));
}

/* x'*y, sum in FP32 (each product is exact in FP32) */
float dot_bf16_neon(int n, const uint16_t *x, const uint16_t *y)
{
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
  float s;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    uint16x8_t x0 = vld1q_u16(x + i), x1 = vld1q_u16(x + i + 8);
    uint16x8_t y0 = vld1q_u16(y + i), y1 = vld1q_u16(y + i + 8);
    a0 = vfmaq_f32(a0, BF16_LO(x0), BF16_LO(y0));
    a1 = vfmaq_f32(a1, BF16_HI(x0), BF16_HI(y0));
    a2 = vfmaq_f32(a2, BF16_LO(x1), BF16_LO(y1));
    a3 = vfmaq_f32(a3, BF16_HI(x1), BF16_HI(y1));
  }
  for (; i + 4 <= n; i += 4)
    a0 = vfmaq_f32(a0, bf16x4_to_f32(vld1_u16(x + i)), bf16x4_to_f32(vld1_u16(y + i)));
  s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
  for (; i < n; i++) s = fmaf(bf16_to_float(x[i]), bf16_to_float(y[i]), s);
  return s;
}

float nrm2_bf16_neon(int n, const uint16_t *x)
{
  float ss = dot_bf16_neon(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_bf16_ref(n, x);             /* zero, tiny, huge, Inf or NaN */
}

/* z = bf16(x.*y): the product is exact in FP32, so z equals the reference */
void vmul_bf16_neon(int n, const uint16_t *x, const uint16_t *y, uint16_t *z)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    uint16x8_t hx = vld1q_u16(x + i), hy = vld1q_u16(y + i);
    STORE8_BF16(z + i, vmulq_f32(BF16_LO(hx), BF16_LO(hy)), vmulq_f32(BF16_HI(hx), BF16_HI(hy)));
  }
  for (; i < n; i++) z[i] = float_to_bf16(bf16_to_float(x[i]) * bf16_to_float(y[i]));
}

/* --------------------------- p16d: FP64 arithmetic, p stored in BF16 -- */

/* x16 = double_to_bf16(x) */
void to_bf16d_neon(int n, const double *x, uint16_t *x16)
{
  int i = 0;
  for (; i + 4 <= n; i += 4) vst1_u16(x16 + i, f64_to_bf16x4(vld1q_f64(x + i), vld1q_f64(x + i + 2)));
  for (; i < n; i++) x16[i] = double_to_bf16(x[i]);
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16d_neon(int n, double alpha, const uint16_t *x, double *y)
{
  const float64x2_t va = vdupq_n_f64(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t v  = bf16x4_to_f32(vld1_u16(x + i));
    float64x2_t y0 = vfmaq_f64(vld1q_f64(y + i),     vcvt_f64_f32(vget_low_f32(v)), va);
    float64x2_t y1 = vfmaq_f64(vld1q_f64(y + i + 2), vcvt_high_f64_f32(v),          va);
    vst1q_f64(y + i, y0);  vst1q_f64(y + i + 2, y1);
  }
  for (; i < n; i++) y[i] = fma(alpha, (double) bf16_to_float(x[i]), y[i]);
}

/* y = double_to_bf16(x + alpha*y), y in BF16, computed in FP64 */
void aypx_p16d_neon(int n, double alpha, const double *x, uint16_t *y)
{
  const float64x2_t va = vdupq_n_f64(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t v  = bf16x4_to_f32(vld1_u16(y + i));
    float64x2_t r0 = vfmaq_f64(vld1q_f64(x + i),     vcvt_f64_f32(vget_low_f32(v)), va);
    float64x2_t r1 = vfmaq_f64(vld1q_f64(x + i + 2), vcvt_high_f64_f32(v),          va);
    vst1_u16(y + i, f64_to_bf16x4(r0, r1));
  }
  for (; i < n; i++) y[i] = double_to_bf16(fma(alpha, (double) bf16_to_float(y[i]), x[i]));
}

/* x'*y, x in BF16, in FP64 */
double dot_p16d_neon(int n, const uint16_t *x, const double *y)
{
  float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    uint16x8_t  h  = vld1q_u16(x + i);
    float32x4_t lo = BF16_LO(h), hi = BF16_HI(h);
    a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(lo)), vld1q_f64(y + i));
    a1 = vfmaq_f64(a1, vcvt_high_f64_f32(lo),          vld1q_f64(y + i + 2));
    a2 = vfmaq_f64(a2, vcvt_f64_f32(vget_low_f32(hi)), vld1q_f64(y + i + 4));
    a3 = vfmaq_f64(a3, vcvt_high_f64_f32(hi),          vld1q_f64(y + i + 6));
  }
  s = sum4_f64(a0, a1, a2, a3);
  for (; i < n; i++) s = fma((double) bf16_to_float(x[i]), y[i], s);
  return s;
}
#endif
