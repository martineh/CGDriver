#if defined(__AVX2__) && defined(__FMA__)   /* AVX2 backend: x86-64 with AVX2 and FMA */
/*
 * kernels_avx2.c -- Vector kernels of CG with AVX2 intrinsics ("avx2" backend).
 *
 * Same operations and names as the reference kernels in kernels.c, with the
 * suffix _avx2, written with the AVX2 and FMA intrinsics of <immintrin.h>
 * (Haswell and later, Zen and later).  Registers are 256 bits: __m256d
 * holds 4 doubles and __m256 8 floats.  Single-threaded, like the rvv,
 * neon and avx512 backends.  It is also compiled with SIMD = AVX512, so
 * avx2 and avx512 can be compared on the same machine.
 *
 * The main loops take 8 (FP64) or 16 (FP32) elements per iteration in two
 * or four independent vectors; the last elements are done one by one, with
 * fma() so they round like the vector part.  dot uses 4 accumulators to
 * hide the FMA latency, and the lanes are added once at the end.
 *
 *   p32  p stored in FP32, FP64 arithmetic: _mm256_cvtps_pd widens 4 floats
 *        (exact), _mm256_cvtpd_ps narrows 4 doubles (round to nearest).
 *   s32  FP32 storage, FP64 arithmetic: the same conversions; the product
 *        of two floats is exact in FP64, so the FMA rounds like the
 *        reference, and the result is rounded to FP32 once.
 *   p16  p stored in BF16, FP32 arithmetic.  AVX2 has no BF16 instructions:
 *        BF16 -> FP32 is a 16-bit shift of the zero-extended pattern
 *        (exact), FP32 -> BF16 the integer rounding of single_to_bf16.m
 *        (round to nearest, ties to even).
 *   p16d FP64 arithmetic, p stored in BF16 (cg_fp64_p16): FP64 -> BF16 is
 *        round_to_bf16 on the 64-bit pattern, then exact conversions.
 *   bf16 every vector stored in BF16, FP32 arithmetic (cg_bf16): the same
 *        conversions around FP32 operations.  The product of two BF16
 *        numbers is exact in FP32, so vmul_bf16 equals the reference and
 *        dot_bf16 differs only in the order of the sums.
 *
 * These kernels use FMA and add in a different order than the reference,
 * so results differ from it in the last bits (check_kernels bounds it).
 */
#include <float.h>
#include <immintrin.h>
#include <math.h>

#include "cg_tests.h"

/* Sum of the lanes */
static inline double hsum_pd(__m256d v)
{
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
static inline float hsum_ps(__m256 v)
{
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

/* 4 floats <-> 4 doubles */
#define LOAD_PS_AS_PD(p)      _mm256_cvtps_pd(_mm_loadu_ps(p))
#define STORE_PD_AS_PS(p, v)  _mm_storeu_ps((p), _mm256_cvtpd_ps(v))

/* ---- BF16 <-> FP32 ------------------------------------------------------ */

/* 8 BF16 patterns -> 8 floats (exact) */
static inline __m256 load_bf16x8(const uint16_t *p)
{
  __m128i h = _mm_loadu_si128((const __m128i *) p);
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

/* 8 floats -> 8 BF16 patterns, round to nearest, ties to even */
static inline void store_bf16x8(uint16_t *p, __m256 v)
{
  __m256i u   = _mm256_castps_si256(v);
  __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  u = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), lsb), 16);
  /* 8 x 32-bit (each < 65536) -> 8 x 16-bit, in order */
  _mm_storeu_si128((__m128i *) p, _mm_packus_epi32(_mm256_castsi256_si128(u),
                                                   _mm256_extracti128_si256(u, 1)));
}

/* 4 BF16 patterns -> 4 doubles (exact) */
static inline __m256d load_bf16x4_pd(const uint16_t *p)
{
  __m128i h = _mm_loadl_epi64((const __m128i *) p);             /* 4 x 16 bits */
  return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(h), 16)));
}

/* 4 doubles rounded to BF16 precision (round_to_bf16.m), still doubles */
static inline __m256d round_pd_bf16(__m256d v)
{
  __m256i u   = _mm256_castpd_si256(v);
  __m256i lsb = _mm256_and_si256(_mm256_srli_epi64(u, 45), _mm256_set1_epi64x(1));
  u = _mm256_add_epi64(_mm256_add_epi64(u, _mm256_set1_epi64x((INT64_C(1) << 44) - 1)), lsb);
  return _mm256_castsi256_pd(_mm256_and_si256(u, _mm256_set1_epi64x(~((INT64_C(1) << 45) - 1))));
}

/* 4 + 4 doubles -> 8 BF16 patterns, rounded once (double_to_bf16.m): the
 * rounded doubles convert to FP32 exactly, then to BF16 exactly */
static inline void store_bf16x8_pd(uint16_t *p, __m256d lo, __m256d hi)
{
  store_bf16x8(p, _mm256_set_m128(_mm256_cvtpd_ps(round_pd_bf16(hi)),
                                  _mm256_cvtpd_ps(round_pd_bf16(lo))));
}

/* ---------------------------------------------------------------- FP64 -- */

void copy_avx2(int n, const double *x, double *y)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(y + i,     _mm256_loadu_pd(x + i));
    _mm256_storeu_pd(y + i + 4, _mm256_loadu_pd(x + i + 4));
  }
  for (; i < n; i++) y[i] = x[i];
}

void axpy_avx2(int n, double alpha, const double *x, double *y)
{
  const __m256d va = _mm256_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(y + i,     _mm256_fmadd_pd(_mm256_loadu_pd(x + i),     va, _mm256_loadu_pd(y + i)));
    _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4), va, _mm256_loadu_pd(y + i + 4)));
  }
  for (; i < n; i++) y[i] = fma(alpha, x[i], y[i]);
}

void aypx_avx2(int n, double alpha, const double *x, double *y)
{
  const __m256d va = _mm256_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(y + i,     _mm256_fmadd_pd(_mm256_loadu_pd(y + i),     va, _mm256_loadu_pd(x + i)));
    _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(_mm256_loadu_pd(y + i + 4), va, _mm256_loadu_pd(x + i + 4)));
  }
  for (; i < n; i++) y[i] = fma(alpha, y[i], x[i]);
}

double dot_avx2(int n, const double *x, const double *y)
{
  __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i),      _mm256_loadu_pd(y + i),      a0);
    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4),  _mm256_loadu_pd(y + i + 4),  a1);
    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 8),  _mm256_loadu_pd(y + i + 8),  a2);
    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 12), _mm256_loadu_pd(y + i + 12), a3);
  }
  for (; i + 4 <= n; i += 4) a0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), a0);
  s = hsum_pd(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
  for (; i < n; i++) s = fma(x[i], y[i], s);
  return s;
}

double nrm2_avx2(int n, const double *x)
{
  double ss = dot_avx2(n, x, x);
  if (ss >= DBL_MIN / DBL_EPSILON && ss <= DBL_MAX) return sqrt(ss);
  return nrm2_ref(n, x);                  /* zero, tiny, huge, Inf or NaN */
}

void vmul_avx2(int n, const double *x, const double *y, double *z)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(z + i,     _mm256_mul_pd(_mm256_loadu_pd(x + i),     _mm256_loadu_pd(y + i)));
    _mm256_storeu_pd(z + i + 4, _mm256_mul_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
  }
  for (; i < n; i++) z[i] = x[i] * y[i];
}

/* ---------------------------------------------------------------- FP32 -- */

void copy_fp32_avx2(int n, const float *x, float *y)
{
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_ps(y + i,     _mm256_loadu_ps(x + i));
    _mm256_storeu_ps(y + i + 8, _mm256_loadu_ps(x + i + 8));
  }
  for (; i < n; i++) y[i] = x[i];
}

void axpy_fp32_avx2(int n, float alpha, const float *x, float *y)
{
  const __m256 va = _mm256_set1_ps(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_ps(y + i,     _mm256_fmadd_ps(_mm256_loadu_ps(x + i),     va, _mm256_loadu_ps(y + i)));
    _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), va, _mm256_loadu_ps(y + i + 8)));
  }
  for (; i < n; i++) y[i] = fmaf(alpha, x[i], y[i]);
}

void aypx_fp32_avx2(int n, float alpha, const float *x, float *y)
{
  const __m256 va = _mm256_set1_ps(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_ps(y + i,     _mm256_fmadd_ps(_mm256_loadu_ps(y + i),     va, _mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(_mm256_loadu_ps(y + i + 8), va, _mm256_loadu_ps(x + i + 8)));
  }
  for (; i < n; i++) y[i] = fmaf(alpha, y[i], x[i]);
}

float dot_fp32_avx2(int n, const float *x, const float *y)
{
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  float s;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i),      a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8),  a1);
    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16), a2);
    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24), a3);
  }
  for (; i + 8 <= n; i += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), a0);
  s = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  for (; i < n; i++) s = fmaf(x[i], y[i], s);
  return s;
}

float nrm2_fp32_avx2(int n, const float *x)
{
  float ss = dot_fp32_avx2(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_fp32_ref(n, x);
}

void vmul_fp32_avx2(int n, const float *x, const float *y, float *z)
{
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_ps(z + i,     _mm256_mul_ps(_mm256_loadu_ps(x + i),     _mm256_loadu_ps(y + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
  }
  for (; i < n; i++) z[i] = x[i] * y[i];
}

/* ------------------------------------------- p32: FP64, p stored in FP32 -- */

/* y = y + alpha*x, x in FP32 */
void axpy_p32_avx2(int n, double alpha, const float *x, double *y)
{
  const __m256d va = _mm256_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(y + i,     _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i),     va, _mm256_loadu_pd(y + i)));
    _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 4), va, _mm256_loadu_pd(y + i + 4)));
  }
  for (; i < n; i++) y[i] = fma(alpha, (double) x[i], y[i]);
}

/* y = single(x + alpha*y), y in FP32, computed in FP64 */
void aypx_p32_avx2(int n, double alpha, const double *x, float *y)
{
  const __m256d va = _mm256_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256d r0 = _mm256_fmadd_pd(LOAD_PS_AS_PD(y + i),     va, _mm256_loadu_pd(x + i));
    __m256d r1 = _mm256_fmadd_pd(LOAD_PS_AS_PD(y + i + 4), va, _mm256_loadu_pd(x + i + 4));
    STORE_PD_AS_PS(y + i, r0);  STORE_PD_AS_PS(y + i + 4, r1);
  }
  for (; i < n; i++) y[i] = (float) fma(alpha, (double) y[i], x[i]);
}

/* x'*y, x in FP32, sum in FP64 */
double dot_p32_avx2(int n, const float *x, const double *y)
{
  __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    a0 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i),      _mm256_loadu_pd(y + i),      a0);
    a1 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 4),  _mm256_loadu_pd(y + i + 4),  a1);
    a2 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 8),  _mm256_loadu_pd(y + i + 8),  a2);
    a3 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 12), _mm256_loadu_pd(y + i + 12), a3);
  }
  s = hsum_pd(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
  for (; i < n; i++) s = fma((double) x[i], y[i], s);
  return s;
}

/* ------------------------- s32: FP32 storage, FP64 arithmetic, FP32 result -- */

void axpy_s32_avx2(int n, float alpha, const float *x, float *y)
{
  const __m256d va = _mm256_set1_pd((double) alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256d r0 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i),     va, LOAD_PS_AS_PD(y + i));     /* y + x*alpha */
    __m256d r1 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 4), va, LOAD_PS_AS_PD(y + i + 4));
    STORE_PD_AS_PS(y + i, r0);  STORE_PD_AS_PS(y + i + 4, r1);
  }
  for (; i < n; i++) y[i] = (float) fma((double) alpha, (double) x[i], (double) y[i]);
}

void aypx_s32_avx2(int n, float alpha, const float *x, float *y)
{
  const __m256d va = _mm256_set1_pd((double) alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256d r0 = _mm256_fmadd_pd(LOAD_PS_AS_PD(y + i),     va, LOAD_PS_AS_PD(x + i));     /* x + y*alpha */
    __m256d r1 = _mm256_fmadd_pd(LOAD_PS_AS_PD(y + i + 4), va, LOAD_PS_AS_PD(x + i + 4));
    STORE_PD_AS_PS(y + i, r0);  STORE_PD_AS_PS(y + i + 4, r1);
  }
  for (; i < n; i++) y[i] = (float) fma((double) alpha, (double) y[i], (double) x[i]);
}

/* x'*y with FP32 data, sum in FP64 (not rounded) */
static double dot_s32_fp64_avx2(int n, const float *x, const float *y)
{
  __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    a0 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i),      LOAD_PS_AS_PD(y + i),      a0);
    a1 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 4),  LOAD_PS_AS_PD(y + i + 4),  a1);
    a2 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 8),  LOAD_PS_AS_PD(y + i + 8),  a2);
    a3 = _mm256_fmadd_pd(LOAD_PS_AS_PD(x + i + 12), LOAD_PS_AS_PD(y + i + 12), a3);
  }
  s = hsum_pd(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
  for (; i < n; i++) s = fma((double) x[i], (double) y[i], s);
  return s;
}

float dot_s32_avx2(int n, const float *x, const float *y)
{
  return (float) dot_s32_fp64_avx2(n, x, y);
}

/* squares of floats cannot overflow or underflow in FP64: no fallback needed */
float nrm2_s32_avx2(int n, const float *x)
{
  return (float) sqrt(dot_s32_fp64_avx2(n, x, x));
}

void vmul_s32_avx2(int n, const float *x, const float *y, float *z)
{
  vmul_fp32_avx2(n, x, y, z);             /* same result, see kernels_neon.c */
}

/* --------------------------------------------------------- Conversions -- */

void to_single_avx2(int n, const double *x, float *x32)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    STORE_PD_AS_PS(x32 + i,     _mm256_loadu_pd(x + i));
    STORE_PD_AS_PS(x32 + i + 4, _mm256_loadu_pd(x + i + 4));
  }
  for (; i < n; i++) x32[i] = (float) x[i];
}

void to_double_avx2(int n, const float *x32, double *x)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(x + i,     LOAD_PS_AS_PD(x32 + i));
    _mm256_storeu_pd(x + i + 4, LOAD_PS_AS_PD(x32 + i + 4));
  }
  for (; i < n; i++) x[i] = (double) x32[i];
}

/* ------------------------------------------ p16: FP32, p stored in BF16 -- */

/* x16 = single_to_bf16(x) */
void to_bf16_avx2(int n, const float *x, uint16_t *x16)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) store_bf16x8(x16 + i, _mm256_loadu_ps(x + i));
  for (; i < n; i++) x16[i] = float_to_bf16(x[i]);
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16_avx2(int n, float alpha, const uint16_t *x, float *y)
{
  const __m256 va = _mm256_set1_ps(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(load_bf16x8(x + i), va, _mm256_loadu_ps(y + i)));
  for (; i < n; i++) y[i] = fmaf(alpha, bf16_to_float(x[i]), y[i]);
}

/* y = single_to_bf16(x + alpha*y), y in BF16, computed in FP32 */
void aypx_p16_avx2(int n, float alpha, const float *x, uint16_t *y)
{
  const __m256 va = _mm256_set1_ps(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    store_bf16x8(y + i, _mm256_fmadd_ps(load_bf16x8(y + i), va, _mm256_loadu_ps(x + i)));
  for (; i < n; i++) y[i] = float_to_bf16(fmaf(alpha, bf16_to_float(y[i]), x[i]));
}

/* x'*y, x in BF16, sum in FP32 */
float dot_p16_avx2(int n, const uint16_t *x, const float *y)
{
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  float s;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    a0 = _mm256_fmadd_ps(load_bf16x8(x + i),      _mm256_loadu_ps(y + i),      a0);
    a1 = _mm256_fmadd_ps(load_bf16x8(x + i + 8),  _mm256_loadu_ps(y + i + 8),  a1);
    a2 = _mm256_fmadd_ps(load_bf16x8(x + i + 16), _mm256_loadu_ps(y + i + 16), a2);
    a3 = _mm256_fmadd_ps(load_bf16x8(x + i + 24), _mm256_loadu_ps(y + i + 24), a3);
  }
  for (; i + 8 <= n; i += 8) a0 = _mm256_fmadd_ps(load_bf16x8(x + i), _mm256_loadu_ps(y + i), a0);
  s = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  for (; i < n; i++) s = fmaf(bf16_to_float(x[i]), y[i], s);
  return s;
}

/* ------------------------ bf16: every vector in BF16, FP32 arithmetic -- */

/* y = x (bit patterns) */
void copy_bf16_avx2(int n, const uint16_t *x, uint16_t *y)
{
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_si256((__m256i *) (y + i),      _mm256_loadu_si256((const __m256i *) (x + i)));
    _mm256_storeu_si256((__m256i *) (y + i + 16), _mm256_loadu_si256((const __m256i *) (x + i + 16)));
  }
  for (; i < n; i++) y[i] = x[i];
}

/* y = bf16(y + alpha*x) */
void axpy_bf16_avx2(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  const __m256 va = _mm256_set1_ps(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    store_bf16x8(y + i, _mm256_fmadd_ps(load_bf16x8(x + i), va, load_bf16x8(y + i)));
  for (; i < n; i++) y[i] = float_to_bf16(fmaf(alpha, bf16_to_float(x[i]), bf16_to_float(y[i])));
}

/* y = bf16(x + alpha*y) */
void aypx_bf16_avx2(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  const __m256 va = _mm256_set1_ps(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    store_bf16x8(y + i, _mm256_fmadd_ps(load_bf16x8(y + i), va, load_bf16x8(x + i)));
  for (; i < n; i++) y[i] = float_to_bf16(fmaf(alpha, bf16_to_float(y[i]), bf16_to_float(x[i])));
}

/* x'*y, sum in FP32 (each product is exact in FP32) */
float dot_bf16_avx2(int n, const uint16_t *x, const uint16_t *y)
{
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  float s;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    a0 = _mm256_fmadd_ps(load_bf16x8(x + i),      load_bf16x8(y + i),      a0);
    a1 = _mm256_fmadd_ps(load_bf16x8(x + i + 8),  load_bf16x8(y + i + 8),  a1);
    a2 = _mm256_fmadd_ps(load_bf16x8(x + i + 16), load_bf16x8(y + i + 16), a2);
    a3 = _mm256_fmadd_ps(load_bf16x8(x + i + 24), load_bf16x8(y + i + 24), a3);
  }
  for (; i + 8 <= n; i += 8) a0 = _mm256_fmadd_ps(load_bf16x8(x + i), load_bf16x8(y + i), a0);
  s = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  for (; i < n; i++) s = fmaf(bf16_to_float(x[i]), bf16_to_float(y[i]), s);
  return s;
}

float nrm2_bf16_avx2(int n, const uint16_t *x)
{
  float ss = dot_bf16_avx2(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_bf16_ref(n, x);             /* zero, tiny, huge, Inf or NaN */
}

/* z = bf16(x.*y): the product is exact in FP32, so z equals the reference */
void vmul_bf16_avx2(int n, const uint16_t *x, const uint16_t *y, uint16_t *z)
{
  int i = 0;
  for (; i + 8 <= n; i += 8)
    store_bf16x8(z + i, _mm256_mul_ps(load_bf16x8(x + i), load_bf16x8(y + i)));
  for (; i < n; i++) z[i] = float_to_bf16(bf16_to_float(x[i]) * bf16_to_float(y[i]));
}

/* --------------------------- p16d: FP64 arithmetic, p stored in BF16 -- */

/* x16 = double_to_bf16(x) */
void to_bf16d_avx2(int n, const double *x, uint16_t *x16)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) store_bf16x8_pd(x16 + i, _mm256_loadu_pd(x + i), _mm256_loadu_pd(x + i + 4));
  for (; i < n; i++) x16[i] = double_to_bf16(x[i]);
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16d_avx2(int n, double alpha, const uint16_t *x, double *y)
{
  const __m256d va = _mm256_set1_pd(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4)
    _mm256_storeu_pd(y + i, _mm256_fmadd_pd(load_bf16x4_pd(x + i), va, _mm256_loadu_pd(y + i)));
  for (; i < n; i++) y[i] = fma(alpha, (double) bf16_to_float(x[i]), y[i]);
}

/* y = double_to_bf16(x + alpha*y), y in BF16, computed in FP64 */
void aypx_p16d_avx2(int n, double alpha, const double *x, uint16_t *y)
{
  const __m256d va = _mm256_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256d r0 = _mm256_fmadd_pd(load_bf16x4_pd(y + i),     va, _mm256_loadu_pd(x + i));
    __m256d r1 = _mm256_fmadd_pd(load_bf16x4_pd(y + i + 4), va, _mm256_loadu_pd(x + i + 4));
    store_bf16x8_pd(y + i, r0, r1);
  }
  for (; i < n; i++) y[i] = double_to_bf16(fma(alpha, (double) bf16_to_float(y[i]), x[i]));
}

/* x'*y, x in BF16, in FP64 */
double dot_p16d_avx2(int n, const uint16_t *x, const double *y)
{
  __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  double s;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    a0 = _mm256_fmadd_pd(load_bf16x4_pd(x + i),      _mm256_loadu_pd(y + i),      a0);
    a1 = _mm256_fmadd_pd(load_bf16x4_pd(x + i + 4),  _mm256_loadu_pd(y + i + 4),  a1);
    a2 = _mm256_fmadd_pd(load_bf16x4_pd(x + i + 8),  _mm256_loadu_pd(y + i + 8),  a2);
    a3 = _mm256_fmadd_pd(load_bf16x4_pd(x + i + 12), _mm256_loadu_pd(y + i + 12), a3);
  }
  for (; i + 4 <= n; i += 4) a0 = _mm256_fmadd_pd(load_bf16x4_pd(x + i), _mm256_loadu_pd(y + i), a0);
  s = hsum_pd(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
  for (; i < n; i++) s = fma((double) bf16_to_float(x[i]), y[i], s);
  return s;
}
#endif
