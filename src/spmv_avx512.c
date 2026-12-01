#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
/*
 * spmv_avx512.c -- SpMV kernels with AVX-512 intrinsics ("avx512" backend),
 *                  y = A*x with A in CSR (rows, cols, values).
 *
 *   spmv_avx512           FP64 matrix, operand, accumulation and result
 *   spmv_fp32_avx512      FP32 matrix, operand, accumulation and result
 *   spmv_p32_avx512       FP64 matrix, FP32 operand (p of CG-FP64-p32),
 *                         FP64 accumulation and result
 *   spmv_s32_avx512       FP32 matrix and operand, FP64 accumulation,
 *                         result rounded to FP32
 *   spmv_p16_avx512       FP32 matrix, BF16 operand (p of CG-FP32-p16),
 *                         FP32 accumulation and result
 *   spmv_p16d_avx512      FP64 matrix, BF16 operand (CG-FP64-p16's p)
 *                         widened to FP64 (exact), FP64 accumulation
 *   spmv_bf16_avx512      BF16 matrix and operand (cg_bf16), FP32
 *                         accumulation (each product is exact), result
 *                         rounded to BF16
 *   spmv_adaptive_avx512  A1*x + A2*x + A3*x with A1 in FP64, A2 in FP32,
 *                         A3 in BF16 (CG-adaptive), FP64 operand and sums
 *
 * Each row is processed in strips of 8 (FP64) or 16 (FP32) entries: the
 * values and column indices are loaded as vectors, x(cols) is loaded with a
 * gather instruction (vgatherdpd / vgatherdps), and an FMA adds the
 * products into vector accumulators.  The last strip of a row uses masked
 * loads and a masked gather, so short rows need no scalar loop.  The lanes
 * are added once per row (_mm512_reduce_add).  Single-threaded.
 *
 * AVX-512 has no 16-bit gather.  spmv_p16 gathers the 32-bit word that
 * starts at each BF16 element (scale 2) and shifts it left by 16, which
 * keeps the element as the upper half of an FP32 number: this reads 2 bytes
 * past the element, so x needs one element of padding (cg_p16 and cg_bf16
 * have it).  spmv_bf16 gathers x the same way; its BF16 values are loaded
 * as 16-bit vectors and widened with a 16-bit shift.
 */
#include <immintrin.h>

#include "cg_tests.h"

static inline __mmask8  mask8 (int r) { return (__mmask8)  ((1u << r) - 1u); }
static inline __mmask16 mask16(int r) { return (__mmask16) ((1u << r) - 1u); }

void spmv_avx512(int m, const int *rows, const int *cols, const double *values,
                 const double *x, double *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m512d a0 = _mm512_setzero_pd(), a1 = a0;

    for (; k + 16 <= end; k += 16) {
      __m256i i0 = _mm256_loadu_si256((const __m256i *) (cols + k));
      __m256i i1 = _mm256_loadu_si256((const __m256i *) (cols + k + 8));
      a0 = _mm512_fmadd_pd(_mm512_loadu_pd(values + k),     _mm512_i32gather_pd(i0, x, 8), a0);
      a1 = _mm512_fmadd_pd(_mm512_loadu_pd(values + k + 8), _mm512_i32gather_pd(i1, x, 8), a1);
    }
    for (; k < end; k += 8) {
      __mmask8 msk = mask8(end - k < 8 ? end - k : 8);
      __m256i  idx = _mm256_maskz_loadu_epi32(msk, cols + k);
      __m512d  vx  = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), msk, idx, x, 8);
      a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(msk, values + k), vx, a0);
    }
    y[row] = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
  }
}

void spmv_fp32_avx512(int m, const int *rows, const int *cols, const float *values,
                      const float *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m512 a0 = _mm512_setzero_ps(), a1 = a0;

    for (; k + 32 <= end; k += 32) {
      __m512i i0 = _mm512_loadu_si512(cols + k);
      __m512i i1 = _mm512_loadu_si512(cols + k + 16);
      a0 = _mm512_fmadd_ps(_mm512_loadu_ps(values + k),      _mm512_i32gather_ps(i0, x, 4), a0);
      a1 = _mm512_fmadd_ps(_mm512_loadu_ps(values + k + 16), _mm512_i32gather_ps(i1, x, 4), a1);
    }
    for (; k < end; k += 16) {
      __mmask16 msk = mask16(end - k < 16 ? end - k : 16);
      __m512i   idx = _mm512_maskz_loadu_epi32(msk, cols + k);
      __m512    vx  = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), msk, idx, x, 4);
      a0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(msk, values + k), vx, a0);
    }
    y[row] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
  }
}

void spmv_p32_avx512(int m, const int *rows, const int *cols, const double *values,
                     const float *x, double *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m512d a0 = _mm512_setzero_pd(), a1 = a0;

    for (; k + 16 <= end; k += 16) {
      __m256i i0 = _mm256_loadu_si256((const __m256i *) (cols + k));
      __m256i i1 = _mm256_loadu_si256((const __m256i *) (cols + k + 8));
      __m256  x0 = _mm256_mmask_i32gather_ps(_mm256_setzero_ps(), 0xFF, i0, x, 4);
      __m256  x1 = _mm256_mmask_i32gather_ps(_mm256_setzero_ps(), 0xFF, i1, x, 4);
      a0 = _mm512_fmadd_pd(_mm512_loadu_pd(values + k),     _mm512_cvtps_pd(x0), a0);   /* x widened: exact */
      a1 = _mm512_fmadd_pd(_mm512_loadu_pd(values + k + 8), _mm512_cvtps_pd(x1), a1);
    }
    for (; k < end; k += 8) {
      __mmask8 msk = mask8(end - k < 8 ? end - k : 8);
      __m256i  idx = _mm256_maskz_loadu_epi32(msk, cols + k);
      __m256   vx  = _mm256_mmask_i32gather_ps(_mm256_setzero_ps(), msk, idx, x, 4);
      a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(msk, values + k), _mm512_cvtps_pd(vx), a0);
    }
    y[row] = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
  }
}

void spmv_s32_avx512(int m, const int *rows, const int *cols, const float *values,
                     const float *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m512d a0 = _mm512_setzero_pd(), a1 = a0;           /* FP64 accumulators */

    for (; k < end; k += 16) {
      __mmask16 msk = mask16(end - k < 16 ? end - k : 16);
      __m512i   idx = _mm512_maskz_loadu_epi32(msk, cols + k);
      __m512    va  = _mm512_maskz_loadu_ps(msk, values + k);
      __m512    vx  = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), msk, idx, x, 4);
      /* FP32 operands widened to FP64: product exact, sum in FP64 */
      a0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(va)),
                           _mm512_cvtps_pd(_mm512_castps512_ps256(vx)), a0);
      a1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(va, 1)),
                           _mm512_cvtps_pd(_mm512_extractf32x8_ps(vx, 1)), a1);
    }
    y[row] = (float) _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
  }
}

void spmv_p16_avx512(int m, const int *rows, const int *cols, const float *values,
                     const uint16_t *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m512 a0 = _mm512_setzero_ps(), a1 = a0;

    for (; k + 32 <= end; k += 32) {
      __m512i i0 = _mm512_loadu_si512(cols + k);
      __m512i i1 = _mm512_loadu_si512(cols + k + 16);
      /* 32-bit word at x + col (scale 2), BF16 element in its lower half */
      __m512  x0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_i32gather_epi32(i0, x, 2), 16));
      __m512  x1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_i32gather_epi32(i1, x, 2), 16));
      a0 = _mm512_fmadd_ps(_mm512_loadu_ps(values + k),      x0, a0);
      a1 = _mm512_fmadd_ps(_mm512_loadu_ps(values + k + 16), x1, a1);
    }
    for (; k < end; k += 16) {
      __mmask16 msk = mask16(end - k < 16 ? end - k : 16);
      __m512i   idx = _mm512_maskz_loadu_epi32(msk, cols + k);
      __m512i   g   = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), msk, idx, x, 2);
      a0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(msk, values + k),
                           _mm512_castsi512_ps(_mm512_slli_epi32(g, 16)), a0);
    }
    y[row] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
  }
}

/* 8 BF16 patterns -> 8 doubles (exact) */
static inline __m512d bf16x8_to_pd(__m128i h)
{
  return _mm512_cvtps_pd(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)));
}

void spmv_adaptive_avx512(const adaptive_t *S, const double *x, double *y)
{
  for (int row = 0; row < S->m; ++row) {
    __m512d a = _mm512_setzero_pd();
    int     k, end;

    /* A1: FP64 values */
    for (k = S->rows1[row], end = S->rows1[row + 1]; k < end; k += 8) {
      __mmask8 msk = mask8(end - k < 8 ? end - k : 8);
      __m256i  idx = _mm256_maskz_loadu_epi32(msk, S->cols1 + k);
      __m512d  vx  = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), msk, idx, x, 8);
      a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(msk, S->values1 + k), vx, a);
    }
    /* A2: FP32 values, widened (exact) */
    for (k = S->rows2[row], end = S->rows2[row + 1]; k < end; k += 8) {
      __mmask8 msk = mask8(end - k < 8 ? end - k : 8);
      __m256i  idx = _mm256_maskz_loadu_epi32(msk, S->cols2 + k);
      __m512d  vx  = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), msk, idx, x, 8);
      a = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_maskz_loadu_ps(msk, S->values2 + k)), vx, a);
    }
    /* A3: BF16 values, widened (exact) */
    for (k = S->rows3[row], end = S->rows3[row + 1]; k < end; k += 8) {
      __mmask8 msk = mask8(end - k < 8 ? end - k : 8);
      __m256i  idx = _mm256_maskz_loadu_epi32(msk, S->cols3 + k);
      __m512d  vx  = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), msk, idx, x, 8);
      a = _mm512_fmadd_pd(bf16x8_to_pd(_mm_maskz_loadu_epi16(msk, S->values3 + k)), vx, a);
    }
    y[row] = _mm512_reduce_add_pd(a);
  }
}

/* 16 BF16 patterns -> 16 floats (exact) */
static inline __m512 bf16x16_to_ps(__m256i h)
{
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

void spmv_bf16_avx512(int m, const int *rows, const int *cols, const uint16_t *values,
                      const uint16_t *x, uint16_t *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m512 a0 = _mm512_setzero_ps(), a1 = a0;

    for (; k + 32 <= end; k += 32) {
      __m512i i0 = _mm512_loadu_si512(cols + k);
      __m512i i1 = _mm512_loadu_si512(cols + k + 16);
      __m512  x0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_i32gather_epi32(i0, x, 2), 16));
      __m512  x1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_i32gather_epi32(i1, x, 2), 16));
      a0 = _mm512_fmadd_ps(bf16x16_to_ps(_mm256_loadu_si256((const __m256i *) (values + k))),      x0, a0);
      a1 = _mm512_fmadd_ps(bf16x16_to_ps(_mm256_loadu_si256((const __m256i *) (values + k + 16))), x1, a1);
    }
    for (; k < end; k += 16) {
      __mmask16 msk = mask16(end - k < 16 ? end - k : 16);
      __m512i   idx = _mm512_maskz_loadu_epi32(msk, cols + k);
      __m512i   g   = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), msk, idx, x, 2);
      a0 = _mm512_fmadd_ps(bf16x16_to_ps(_mm256_maskz_loadu_epi16(msk, values + k)),
                           _mm512_castsi512_ps(_mm512_slli_epi32(g, 16)), a0);
    }
    y[row] = float_to_bf16(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
  }
}

void spmv_p16d_avx512(int m, const int *rows, const int *cols, const double *values,
                      const uint16_t *x, double *y)
{
  const int *xw = (const int *) (const void *) x;   /* 32-bit words, scale 2 */

  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m512d a0 = _mm512_setzero_pd(), a1 = a0;

    for (; k + 16 <= end; k += 16) {
      __m256i g0 = _mm256_i32gather_epi32(xw, _mm256_loadu_si256((const __m256i *) (cols + k)),     2);
      __m256i g1 = _mm256_i32gather_epi32(xw, _mm256_loadu_si256((const __m256i *) (cols + k + 8)), 2);
      a0 = _mm512_fmadd_pd(_mm512_loadu_pd(values + k),
                           _mm512_cvtps_pd(_mm256_castsi256_ps(_mm256_slli_epi32(g0, 16))), a0);
      a1 = _mm512_fmadd_pd(_mm512_loadu_pd(values + k + 8),
                           _mm512_cvtps_pd(_mm256_castsi256_ps(_mm256_slli_epi32(g1, 16))), a1);
    }
    for (; k < end; k += 8) {
      __mmask8 msk = mask8(end - k < 8 ? end - k : 8);
      __m256i  idx = _mm256_maskz_loadu_epi32(msk, cols + k);
      __m256i  g   = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), msk, idx, xw, 2);
      a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(msk, values + k),
                           _mm512_cvtps_pd(_mm256_castsi256_ps(_mm256_slli_epi32(g, 16))), a0);
    }
    y[row] = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
  }
}
#endif
