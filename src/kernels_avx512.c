#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
/*
 * kernels_avx512.c -- Vector kernels of CG with AVX-512 intrinsics
 *                     ("avx512" backend).
 *
 * Same operations and names as the reference kernels in kernels.c, with the
 * suffix _avx512, written with the intrinsics of <immintrin.h>.  Registers
 * are 512 bits: __m512d holds 8 doubles and __m512 16 floats.  Needs
 * AVX-512F, BW, DQ and VL (Skylake-SP and later, Zen 4 and later).
 * Single-threaded, like the rvv and neon backends.
 *
 * The last elements of a vector are done with masked loads and stores
 * (_mm512_maskz_loadu_pd, _mm512_mask_storeu_pd, ...), so there are no
 * scalar tail loops.  dot and the p32/s32/p16 dots use 4 accumulators to
 * hide the FMA latency; _mm512_reduce_add adds the lanes at the end.
 *
 *   p32  p stored in FP32, FP64 arithmetic: _mm512_cvtps_pd widens 8 floats
 *        (exact), _mm512_cvtpd_ps narrows 8 doubles (round to nearest).
 *   s32  FP32 storage, FP64 arithmetic: the same conversions; the product
 *        of two floats is exact in FP64, so the FMA rounds like the
 *        reference, and the result is rounded to FP32 once.
 *   p16  p stored in BF16, FP32 arithmetic.  BF16 -> FP32 is a 16-bit shift
 *        of the zero-extended pattern (exact).  FP32 -> BF16 is
 *        _mm512_cvtneps_pbh (VCVTNEPS2BF16) when the compiler targets
 *        AVX512-BF16 (-mavx512bf16: Cooper Lake, Sapphire Rapids, Zen 4),
 *        and otherwise the integer rounding of single_to_bf16.m (round to
 *        nearest, ties to even).  VCVTNEPS2BF16 rounds the same way, but
 *        flushes FP32 subnormals (|x| < 2^-126) to zero.
 *   p16d FP64 arithmetic, p stored in BF16 (cg_fp64_p16): FP64 -> BF16 is
 *        round_to_bf16 on the 64-bit pattern, then exact conversions to
 *        FP32 and BF16; 8 elements per step, masked tails.
 *   bf16 every vector stored in BF16, FP32 arithmetic (cg_bf16): the same
 *        conversions around FP32 operations.  With AVX512-BF16, dot_bf16
 *        (and nrm2_bf16) uses VDPBF16PS (_mm512_dpbf16_ps), which multiplies
 *        pairs of BF16 numbers and adds them to 16 FP32 accumulators: the
 *        products are exact in FP32, so only the order of the sums changes
 *        (it also treats subnormal inputs as zero).
 *
 * These kernels use FMA and add in a different order than the reference,
 * so results differ from it in the last bits (check_kernels bounds it).
 */
#include <float.h>
#include <immintrin.h>
#include <math.h>

#include "cg_tests.h"

/* Masks of the first r lanes (0 <= r <= 8 or 16) */
static inline __mmask8  mask8 (int r) { return (__mmask8)  ((1u << r) - 1u); }
static inline __mmask16 mask16(int r) { return (__mmask16) ((1u << r) - 1u); }
static inline __mmask32 mask32(int r) { return (__mmask32) ((1ull << r) - 1ull); }

/* ---- BF16 <-> FP32 ------------------------------------------------------ */

/* 16 BF16 patterns -> 16 floats (exact) */
static inline __m512 bf16x16_to_ps(__m256i h)
{
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

/* 16 floats -> 16 BF16 patterns, round to nearest, ties to even */
static inline __m256i ps_to_bf16x16(__m512 v)
{
#if defined(__AVX512BF16__)
  return (__m256i) _mm512_cvtneps_pbh(v);
#else
  __m512i u   = _mm512_castps_si512(v);
  __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  u = _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), lsb);
  return _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16));
#endif
}

static inline __m512 load_bf16x16(const uint16_t *p)
{
  return bf16x16_to_ps(_mm256_loadu_si256((const __m256i *) p));
}
static inline __m512 maskz_load_bf16x16(__mmask16 k, const uint16_t *p)
{
  return bf16x16_to_ps(_mm256_maskz_loadu_epi16(k, p));
}

/* 8 BF16 patterns -> 8 doubles (exact) */
static inline __m512d bf16x8_to_pd(__m128i h)
{
  return _mm512_cvtps_pd(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)));
}

/* 8 doubles -> 8 BF16 patterns, rounded once (double_to_bf16.m):
 * round_to_bf16 on the 64-bit pattern, then FP64 -> FP32 (exact for these
 * values) and FP32 -> BF16 (VCVTNEPS2BF16 with AVX512-BF16) */
static inline __m128i pd_to_bf16x8(__m512d v)
{
  __m512i u   = _mm512_castpd_si512(v);
  __m512i lsb = _mm512_and_si512(_mm512_srli_epi64(u, 45), _mm512_set1_epi64(1));
  u = _mm512_add_epi64(_mm512_add_epi64(u, _mm512_set1_epi64((INT64_C(1) << 44) - 1)), lsb);
  u = _mm512_and_si512(u, _mm512_set1_epi64(~((INT64_C(1) << 45) - 1)));
  __m256 f = _mm512_cvtpd_ps(_mm512_castsi512_pd(u));
#if defined(__AVX512BF16__)
  return (__m128i) _mm256_cvtneps_pbh(f);
#else
  __m256i w   = _mm256_castps_si256(f);
  __m256i l2  = _mm256_and_si256(_mm256_srli_epi32(w, 16), _mm256_set1_epi32(1));
  w = _mm256_add_epi32(_mm256_add_epi32(w, _mm256_set1_epi32(0x7FFF)), l2);
  return _mm256_cvtepi32_epi16(_mm256_srli_epi32(w, 16));
#endif
}

/* ---------------------------------------------------------------- FP64 -- */

void copy_avx512(int n, const double *x, double *y)
{
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_pd(y + i,     _mm512_loadu_pd(x + i));
    _mm512_storeu_pd(y + i + 8, _mm512_loadu_pd(x + i + 8));
  }
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    _mm512_mask_storeu_pd(y + i, k, _mm512_maskz_loadu_pd(k, x + i));
  }
}

void axpy_avx512(int n, double alpha, const double *x, double *y)
{
  const __m512d va = _mm512_set1_pd(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_pd(y + i,     _mm512_fmadd_pd(_mm512_loadu_pd(x + i),     va, _mm512_loadu_pd(y + i)));
    _mm512_storeu_pd(y + i + 8, _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 8), va, _mm512_loadu_pd(y + i + 8)));
  }
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    _mm512_mask_storeu_pd(y + i, k, _mm512_fmadd_pd(_mm512_maskz_loadu_pd(k, x + i), va,
                                                    _mm512_maskz_loadu_pd(k, y + i)));
  }
}

void aypx_avx512(int n, double alpha, const double *x, double *y)
{
  const __m512d va = _mm512_set1_pd(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_pd(y + i,     _mm512_fmadd_pd(_mm512_loadu_pd(y + i),     va, _mm512_loadu_pd(x + i)));
    _mm512_storeu_pd(y + i + 8, _mm512_fmadd_pd(_mm512_loadu_pd(y + i + 8), va, _mm512_loadu_pd(x + i + 8)));
  }
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    _mm512_mask_storeu_pd(y + i, k, _mm512_fmadd_pd(_mm512_maskz_loadu_pd(k, y + i), va,
                                                    _mm512_maskz_loadu_pd(k, x + i)));
  }
}

double dot_avx512(int n, const double *x, const double *y)
{
  __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    a0 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i),      _mm512_loadu_pd(y + i),      a0);
    a1 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 8),  _mm512_loadu_pd(y + i + 8),  a1);
    a2 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16), a2);
    a3 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24), a3);
  }
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(k, x + i), _mm512_maskz_loadu_pd(k, y + i), a0);
  }
  return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3)));
}

double nrm2_avx512(int n, const double *x)
{
  double ss = dot_avx512(n, x, x);
  if (ss >= DBL_MIN / DBL_EPSILON && ss <= DBL_MAX) return sqrt(ss);
  return nrm2_ref(n, x);                  /* zero, tiny, huge, Inf or NaN */
}

void vmul_avx512(int n, const double *x, const double *y, double *z)
{
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_pd(z + i,     _mm512_mul_pd(_mm512_loadu_pd(x + i),     _mm512_loadu_pd(y + i)));
    _mm512_storeu_pd(z + i + 8, _mm512_mul_pd(_mm512_loadu_pd(x + i + 8), _mm512_loadu_pd(y + i + 8)));
  }
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    _mm512_mask_storeu_pd(z + i, k, _mm512_mul_pd(_mm512_maskz_loadu_pd(k, x + i),
                                                  _mm512_maskz_loadu_pd(k, y + i)));
  }
}

/* ---------------------------------------------------------------- FP32 -- */

void copy_fp32_avx512(int n, const float *x, float *y)
{
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm512_storeu_ps(y + i,      _mm512_loadu_ps(x + i));
    _mm512_storeu_ps(y + i + 16, _mm512_loadu_ps(x + i + 16));
  }
  for (; i < n; i += 16) {
    __mmask16 k = mask16(n - i < 16 ? n - i : 16);
    _mm512_mask_storeu_ps(y + i, k, _mm512_maskz_loadu_ps(k, x + i));
  }
}

void axpy_fp32_avx512(int n, float alpha, const float *x, float *y)
{
  const __m512 va = _mm512_set1_ps(alpha);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm512_storeu_ps(y + i,      _mm512_fmadd_ps(_mm512_loadu_ps(x + i),      va, _mm512_loadu_ps(y + i)));
    _mm512_storeu_ps(y + i + 16, _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 16), va, _mm512_loadu_ps(y + i + 16)));
  }
  for (; i < n; i += 16) {
    __mmask16 k = mask16(n - i < 16 ? n - i : 16);
    _mm512_mask_storeu_ps(y + i, k, _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, x + i), va,
                                                    _mm512_maskz_loadu_ps(k, y + i)));
  }
}

void aypx_fp32_avx512(int n, float alpha, const float *x, float *y)
{
  const __m512 va = _mm512_set1_ps(alpha);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm512_storeu_ps(y + i,      _mm512_fmadd_ps(_mm512_loadu_ps(y + i),      va, _mm512_loadu_ps(x + i)));
    _mm512_storeu_ps(y + i + 16, _mm512_fmadd_ps(_mm512_loadu_ps(y + i + 16), va, _mm512_loadu_ps(x + i + 16)));
  }
  for (; i < n; i += 16) {
    __mmask16 k = mask16(n - i < 16 ? n - i : 16);
    _mm512_mask_storeu_ps(y + i, k, _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, y + i), va,
                                                    _mm512_maskz_loadu_ps(k, x + i)));
  }
}

float dot_fp32_avx512(int n, const float *x, const float *y)
{
  __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
  for (; i + 64 <= n; i += 64) {
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i),      a0);
    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16), a1);
    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 32), _mm512_loadu_ps(y + i + 32), a2);
    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 48), _mm512_loadu_ps(y + i + 48), a3);
  }
  for (; i < n; i += 16) {
    __mmask16 k = mask16(n - i < 16 ? n - i : 16);
    a0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(k, x + i), _mm512_maskz_loadu_ps(k, y + i), a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
}

float nrm2_fp32_avx512(int n, const float *x)
{
  float ss = dot_fp32_avx512(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_fp32_ref(n, x);
}

void vmul_fp32_avx512(int n, const float *x, const float *y, float *z)
{
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm512_storeu_ps(z + i,      _mm512_mul_ps(_mm512_loadu_ps(x + i),      _mm512_loadu_ps(y + i)));
    _mm512_storeu_ps(z + i + 16, _mm512_mul_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16)));
  }
  for (; i < n; i += 16) {
    __mmask16 k = mask16(n - i < 16 ? n - i : 16);
    _mm512_mask_storeu_ps(z + i, k, _mm512_mul_ps(_mm512_maskz_loadu_ps(k, x + i),
                                                  _mm512_maskz_loadu_ps(k, y + i)));
  }
}

/* ------------------------------------------- p32: FP64, p stored in FP32 -- */

/* y = y + alpha*x, x in FP32 */
void axpy_p32_avx512(int n, double alpha, const float *x, double *y)
{
  const __m512d va = _mm512_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm512_storeu_pd(y + i, _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i)), va,
                                            _mm512_loadu_pd(y + i)));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm512_mask_storeu_pd(y + i, k, _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, x + i)), va,
                                                    _mm512_maskz_loadu_pd(k, y + i)));
  }
}

/* y = single(x + alpha*y), y in FP32, computed in FP64 */
void aypx_p32_avx512(int n, double alpha, const double *x, float *y)
{
  const __m512d va = _mm512_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, _mm512_cvtpd_ps(_mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(y + i)), va,
                                                            _mm512_loadu_pd(x + i))));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm256_mask_storeu_ps(y + i, k,
        _mm512_cvtpd_ps(_mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, y + i)), va,
                                        _mm512_maskz_loadu_pd(k, x + i))));
  }
}

/* x'*y, x in FP32, sum in FP64 */
double dot_p32_avx512(int n, const float *x, const double *y)
{
  __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    a0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i)),      _mm512_loadu_pd(y + i),      a0);
    a1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8)),  _mm512_loadu_pd(y + i + 8),  a1);
    a2 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 16)), _mm512_loadu_pd(y + i + 16), a2);
    a3 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 24)), _mm512_loadu_pd(y + i + 24), a3);
  }
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    a0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, x + i)), _mm512_maskz_loadu_pd(k, y + i), a0);
  }
  return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3)));
}

/* ------------------------- s32: FP32 storage, FP64 arithmetic, FP32 result -- */

void axpy_s32_avx512(int n, float alpha, const float *x, float *y)
{
  const __m512d va = _mm512_set1_pd((double) alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, _mm512_cvtpd_ps(_mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i)), va,
                                                            _mm512_cvtps_pd(_mm256_loadu_ps(y + i)))));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm256_mask_storeu_ps(y + i, k,
        _mm512_cvtpd_ps(_mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, x + i)), va,
                                        _mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, y + i)))));
  }
}

void aypx_s32_avx512(int n, float alpha, const float *x, float *y)
{
  const __m512d va = _mm512_set1_pd((double) alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(y + i, _mm512_cvtpd_ps(_mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(y + i)), va,
                                                            _mm512_cvtps_pd(_mm256_loadu_ps(x + i)))));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm256_mask_storeu_ps(y + i, k,
        _mm512_cvtpd_ps(_mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, y + i)), va,
                                        _mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, x + i)))));
  }
}

/* x'*y with FP32 data, sum in FP64 (not rounded) */
static double dot_s32_fp64_avx512(int n, const float *x, const float *y)
{
  __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    a0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i)),      _mm512_cvtps_pd(_mm256_loadu_ps(y + i)),      a0);
    a1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8)),  _mm512_cvtps_pd(_mm256_loadu_ps(y + i + 8)),  a1);
    a2 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 16)), _mm512_cvtps_pd(_mm256_loadu_ps(y + i + 16)), a2);
    a3 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 24)), _mm512_cvtps_pd(_mm256_loadu_ps(y + i + 24)), a3);
  }
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    a0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, x + i)),
                         _mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, y + i)), a0);
  }
  return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3)));
}

float dot_s32_avx512(int n, const float *x, const float *y)
{
  return (float) dot_s32_fp64_avx512(n, x, y);
}

/* squares of floats cannot overflow or underflow in FP64: no fallback needed */
float nrm2_s32_avx512(int n, const float *x)
{
  return (float) sqrt(dot_s32_fp64_avx512(n, x, x));
}

void vmul_s32_avx512(int n, const float *x, const float *y, float *z)
{
  vmul_fp32_avx512(n, x, y, z);           /* same result, see kernels_neon.c */
}

/* --------------------------------------------------------- Conversions -- */

void to_single_avx512(int n, const double *x, float *x32)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x32 + i, _mm512_cvtpd_ps(_mm512_loadu_pd(x + i)));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm256_mask_storeu_ps(x32 + i, k, _mm512_cvtpd_ps(_mm512_maskz_loadu_pd(k, x + i)));
  }
}

void to_double_avx512(int n, const float *x32, double *x)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) _mm512_storeu_pd(x + i, _mm512_cvtps_pd(_mm256_loadu_ps(x32 + i)));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm512_mask_storeu_pd(x + i, k, _mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, x32 + i)));
  }
}

/* ------------------------------------------ p16: FP32, p stored in BF16 -- */

/* x16 = single_to_bf16(x) */
void to_bf16_avx512(int n, const float *x, uint16_t *x16)
{
  int i = 0;
  for (; i + 16 <= n; i += 16)
    _mm256_storeu_si256((__m256i *) (x16 + i), ps_to_bf16x16(_mm512_loadu_ps(x + i)));
  if (i < n) {
    __mmask16 k = mask16(n - i);
    _mm256_mask_storeu_epi16(x16 + i, k, ps_to_bf16x16(_mm512_maskz_loadu_ps(k, x + i)));
  }
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16_avx512(int n, float alpha, const uint16_t *x, float *y)
{
  const __m512 va = _mm512_set1_ps(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(y + i, _mm512_fmadd_ps(load_bf16x16(x + i), va, _mm512_loadu_ps(y + i)));
  if (i < n) {
    __mmask16 k = mask16(n - i);
    _mm512_mask_storeu_ps(y + i, k, _mm512_fmadd_ps(maskz_load_bf16x16(k, x + i), va,
                                                    _mm512_maskz_loadu_ps(k, y + i)));
  }
}

/* y = single_to_bf16(x + alpha*y), y in BF16, computed in FP32 */
void aypx_p16_avx512(int n, float alpha, const float *x, uint16_t *y)
{
  const __m512 va = _mm512_set1_ps(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16)
    _mm256_storeu_si256((__m256i *) (y + i),
                        ps_to_bf16x16(_mm512_fmadd_ps(load_bf16x16(y + i), va, _mm512_loadu_ps(x + i))));
  if (i < n) {
    __mmask16 k = mask16(n - i);
    _mm256_mask_storeu_epi16(y + i, k,
        ps_to_bf16x16(_mm512_fmadd_ps(maskz_load_bf16x16(k, y + i), va, _mm512_maskz_loadu_ps(k, x + i))));
  }
}

/* x'*y, x in BF16, sum in FP32 */
float dot_p16_avx512(int n, const uint16_t *x, const float *y)
{
  __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
  for (; i + 64 <= n; i += 64) {
    a0 = _mm512_fmadd_ps(load_bf16x16(x + i),      _mm512_loadu_ps(y + i),      a0);
    a1 = _mm512_fmadd_ps(load_bf16x16(x + i + 16), _mm512_loadu_ps(y + i + 16), a1);
    a2 = _mm512_fmadd_ps(load_bf16x16(x + i + 32), _mm512_loadu_ps(y + i + 32), a2);
    a3 = _mm512_fmadd_ps(load_bf16x16(x + i + 48), _mm512_loadu_ps(y + i + 48), a3);
  }
  for (; i < n; i += 16) {
    __mmask16 k = mask16(n - i < 16 ? n - i : 16);
    a0 = _mm512_fmadd_ps(maskz_load_bf16x16(k, x + i), _mm512_maskz_loadu_ps(k, y + i), a0);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
}

/* ------------------------ bf16: every vector in BF16, FP32 arithmetic -- */

/* y = x (bit patterns) */
void copy_bf16_avx512(int n, const uint16_t *x, uint16_t *y)
{
  int i = 0;
  for (; i + 32 <= n; i += 32) _mm512_storeu_si512(y + i, _mm512_loadu_si512(x + i));
  if (i < n) {
    __mmask32 k = mask32(n - i);
    _mm512_mask_storeu_epi16(y + i, k, _mm512_maskz_loadu_epi16(k, x + i));
  }
}

/* y = bf16(y + alpha*x) */
void axpy_bf16_avx512(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  const __m512 va = _mm512_set1_ps(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16)
    _mm256_storeu_si256((__m256i *) (y + i),
                        ps_to_bf16x16(_mm512_fmadd_ps(load_bf16x16(x + i), va, load_bf16x16(y + i))));
  if (i < n) {
    __mmask16 k = mask16(n - i);
    _mm256_mask_storeu_epi16(y + i, k,
        ps_to_bf16x16(_mm512_fmadd_ps(maskz_load_bf16x16(k, x + i), va, maskz_load_bf16x16(k, y + i))));
  }
}

/* y = bf16(x + alpha*y) */
void aypx_bf16_avx512(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  const __m512 va = _mm512_set1_ps(alpha);
  int i = 0;
  for (; i + 16 <= n; i += 16)
    _mm256_storeu_si256((__m256i *) (y + i),
                        ps_to_bf16x16(_mm512_fmadd_ps(load_bf16x16(y + i), va, load_bf16x16(x + i))));
  if (i < n) {
    __mmask16 k = mask16(n - i);
    _mm256_mask_storeu_epi16(y + i, k,
        ps_to_bf16x16(_mm512_fmadd_ps(maskz_load_bf16x16(k, y + i), va, maskz_load_bf16x16(k, x + i))));
  }
}

/* x'*y, sum in FP32 (each product is exact in FP32) */
float dot_bf16_avx512(int n, const uint16_t *x, const uint16_t *y)
{
  __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
#if defined(__AVX512BF16__)
  /* VDPBF16PS: 32 BF16 pairs per instruction, two products into each lane */
#define BH(p) ((__m512bh) _mm512_loadu_si512(p))
  for (; i + 128 <= n; i += 128) {
    a0 = _mm512_dpbf16_ps(a0, BH(x + i),      BH(y + i));
    a1 = _mm512_dpbf16_ps(a1, BH(x + i + 32), BH(y + i + 32));
    a2 = _mm512_dpbf16_ps(a2, BH(x + i + 64), BH(y + i + 64));
    a3 = _mm512_dpbf16_ps(a3, BH(x + i + 96), BH(y + i + 96));
  }
#undef BH
  for (; i < n; i += 32) {
    __mmask32 k = mask32(n - i < 32 ? n - i : 32);
    a0 = _mm512_dpbf16_ps(a0, (__m512bh) _mm512_maskz_loadu_epi16(k, x + i),
                              (__m512bh) _mm512_maskz_loadu_epi16(k, y + i));
  }
#else
  for (; i + 64 <= n; i += 64) {
    a0 = _mm512_fmadd_ps(load_bf16x16(x + i),      load_bf16x16(y + i),      a0);
    a1 = _mm512_fmadd_ps(load_bf16x16(x + i + 16), load_bf16x16(y + i + 16), a1);
    a2 = _mm512_fmadd_ps(load_bf16x16(x + i + 32), load_bf16x16(y + i + 32), a2);
    a3 = _mm512_fmadd_ps(load_bf16x16(x + i + 48), load_bf16x16(y + i + 48), a3);
  }
  for (; i < n; i += 16) {
    __mmask16 k = mask16(n - i < 16 ? n - i : 16);
    a0 = _mm512_fmadd_ps(maskz_load_bf16x16(k, x + i), maskz_load_bf16x16(k, y + i), a0);
  }
#endif
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
}

float nrm2_bf16_avx512(int n, const uint16_t *x)
{
  float ss = dot_bf16_avx512(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_bf16_ref(n, x);             /* zero, tiny, huge, Inf or NaN */
}

/* z = bf16(x.*y): the product is exact in FP32, so z equals the reference */
void vmul_bf16_avx512(int n, const uint16_t *x, const uint16_t *y, uint16_t *z)
{
  int i = 0;
  for (; i + 16 <= n; i += 16)
    _mm256_storeu_si256((__m256i *) (z + i),
                        ps_to_bf16x16(_mm512_mul_ps(load_bf16x16(x + i), load_bf16x16(y + i))));
  if (i < n) {
    __mmask16 k = mask16(n - i);
    _mm256_mask_storeu_epi16(z + i, k,
        ps_to_bf16x16(_mm512_mul_ps(maskz_load_bf16x16(k, x + i), maskz_load_bf16x16(k, y + i))));
  }
}

/* --------------------------- p16d: FP64 arithmetic, p stored in BF16 -- */

/* x16 = double_to_bf16(x) */
void to_bf16d_avx512(int n, const double *x, uint16_t *x16)
{
  int i = 0;
  for (; i + 8 <= n; i += 8) _mm_storeu_si128((__m128i *) (x16 + i), pd_to_bf16x8(_mm512_loadu_pd(x + i)));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm_mask_storeu_epi16(x16 + i, k, pd_to_bf16x8(_mm512_maskz_loadu_pd(k, x + i)));
  }
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16d_avx512(int n, double alpha, const uint16_t *x, double *y)
{
  const __m512d va = _mm512_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm512_storeu_pd(y + i, _mm512_fmadd_pd(bf16x8_to_pd(_mm_loadu_si128((const __m128i *) (x + i))),
                                            va, _mm512_loadu_pd(y + i)));
  if (i < n) {
    __mmask8 k = mask8(n - i);
    _mm512_mask_storeu_pd(y + i, k, _mm512_fmadd_pd(bf16x8_to_pd(_mm_maskz_loadu_epi16(k, x + i)),
                                                    va, _mm512_maskz_loadu_pd(k, y + i)));
  }
}

/* y = double_to_bf16(x + alpha*y), y in BF16, computed in FP64 */
void aypx_p16d_avx512(int n, double alpha, const double *x, uint16_t *y)
{
  const __m512d va = _mm512_set1_pd(alpha);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m512d r = _mm512_fmadd_pd(bf16x8_to_pd(_mm_loadu_si128((const __m128i *) (y + i))),
                                va, _mm512_loadu_pd(x + i));
    _mm_storeu_si128((__m128i *) (y + i), pd_to_bf16x8(r));
  }
  if (i < n) {
    __mmask8 k = mask8(n - i);
    __m512d  r = _mm512_fmadd_pd(bf16x8_to_pd(_mm_maskz_loadu_epi16(k, y + i)),
                                 va, _mm512_maskz_loadu_pd(k, x + i));
    _mm_mask_storeu_epi16(y + i, k, pd_to_bf16x8(r));
  }
}

/* x'*y, x in BF16, in FP64 */
double dot_p16d_avx512(int n, const uint16_t *x, const double *y)
{
  __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
  int i = 0;
#define LD(p) bf16x8_to_pd(_mm_loadu_si128((const __m128i *) (p)))
  for (; i + 32 <= n; i += 32) {
    a0 = _mm512_fmadd_pd(LD(x + i),      _mm512_loadu_pd(y + i),      a0);
    a1 = _mm512_fmadd_pd(LD(x + i + 8),  _mm512_loadu_pd(y + i + 8),  a1);
    a2 = _mm512_fmadd_pd(LD(x + i + 16), _mm512_loadu_pd(y + i + 16), a2);
    a3 = _mm512_fmadd_pd(LD(x + i + 24), _mm512_loadu_pd(y + i + 24), a3);
  }
#undef LD
  for (; i < n; i += 8) {
    __mmask8 k = mask8(n - i < 8 ? n - i : 8);
    a0 = _mm512_fmadd_pd(bf16x8_to_pd(_mm_maskz_loadu_epi16(k, x + i)), _mm512_maskz_loadu_pd(k, y + i), a0);
  }
  return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3)));
}
#endif
