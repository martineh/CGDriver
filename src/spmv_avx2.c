#if defined(__AVX2__) && defined(__FMA__)   /* AVX2 backend: x86-64 with AVX2 and FMA */
/*
 * spmv_avx2.c -- SpMV kernels with AVX2 intrinsics ("avx2" backend),
 *                y = A*x with A in CSR (rows, cols, values).
 *
 *   spmv_avx2           FP64 matrix, operand, accumulation and result
 *   spmv_fp32_avx2      FP32 matrix, operand, accumulation and result
 *   spmv_p32_avx2       FP64 matrix, FP32 operand (p of CG-FP64-p32),
 *                       FP64 accumulation and result
 *   spmv_s32_avx2       FP32 matrix and operand, FP64 accumulation,
 *                       result rounded to FP32
 *   spmv_p16_avx2       FP32 matrix, BF16 operand (p of CG-FP32-p16),
 *                       FP32 accumulation and result
 *   spmv_p16d_avx2      FP64 matrix, BF16 operand (CG-FP64-p16's p)
 *                       widened to FP64 (exact), FP64 accumulation
 *   spmv_bf16_avx2      BF16 matrix and operand (cg_bf16), FP32
 *                       accumulation (each product is exact), result
 *                       rounded to BF16
 *   spmv_adaptive_avx2  A1*x + A2*x + A3*x with A1 in FP64, A2 in FP32,
 *                       A3 in BF16 (CG-adaptive), FP64 operand and sums
 *
 * Each row is processed in strips of 4 (FP64) or 8 (FP32) entries: the
 * values and column indices are loaded as vectors, x(cols) with a gather
 * instruction (vgatherdpd / vgatherdps), and an FMA adds the products into
 * vector accumulators (two, for long rows).  The last strip of a row uses
 * masked loads (vmaskmov / vpmaskmovd) and a masked gather, so a short row
 * needs no scalar loop.  The lanes are added once per row.
 *
 * AVX2 has no 16-bit gather: spmv_p16 gathers the 32-bit word at each BF16
 * element (scale 2) and shifts it left by 16, which reads 2 bytes past the
 * element, so x needs one element of padding (cg_p16 and cg_bf16 have it),
 * as in the avx512 backend.  In spmv_bf16 the BF16 values are loaded 8 at
 * a time and the last ones of a row are done one by one.  In spmv_adaptive the BF16 values of A3 are loaded 4 at
 * a time and the last ones of a row are done one by one.
 */
#include <immintrin.h>
#include <math.h>

#include "cg_tests.h"

/* Masks with the first r lanes set */
static inline __m256i lanes4_64(int r)     /* 4 x 64 bits */
{
  return _mm256_cmpgt_epi64(_mm256_set1_epi64x(r), _mm256_setr_epi64x(0, 1, 2, 3));
}
static inline __m128i lanes4_32(int r)     /* 4 x 32 bits */
{
  return _mm_cmpgt_epi32(_mm_set1_epi32(r), _mm_setr_epi32(0, 1, 2, 3));
}
static inline __m256i lanes8_32(int r)     /* 8 x 32 bits */
{
  return _mm256_cmpgt_epi32(_mm256_set1_epi32(r), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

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

/* x(cols[0..3]) as 4 doubles; the masked form loads only the first r */
static inline __m256d gather4_pd(const double *x, const int *c)
{
  return _mm256_i32gather_pd(x, _mm_loadu_si128((const __m128i *) c), 8);
}
static inline __m256d gather4_pd_masked(const double *x, const int *c, int r)
{
  __m128i idx = _mm_maskload_epi32(c, lanes4_32(r));
  return _mm256_mask_i32gather_pd(_mm256_setzero_pd(), x, idx, _mm256_castsi256_pd(lanes4_64(r)), 8);
}

void spmv_avx2(int m, const int *rows, const int *cols, const double *values,
               const double *x, double *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m256d a0 = _mm256_setzero_pd(), a1 = a0;

    for (; k + 8 <= end; k += 8) {
      a0 = _mm256_fmadd_pd(_mm256_loadu_pd(values + k),     gather4_pd(x, cols + k),     a0);
      a1 = _mm256_fmadd_pd(_mm256_loadu_pd(values + k + 4), gather4_pd(x, cols + k + 4), a1);
    }
    for (; k < end; k += 4) {
      int r = end - k < 4 ? end - k : 4;
      a0 = _mm256_fmadd_pd(_mm256_maskload_pd(values + k, lanes4_64(r)),
                           gather4_pd_masked(x, cols + k, r), a0);
    }
    y[row] = hsum_pd(_mm256_add_pd(a0, a1));
  }
}

void spmv_fp32_avx2(int m, const int *rows, const int *cols, const float *values,
                    const float *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;

    for (; k + 16 <= end; k += 16) {
      __m256i i0 = _mm256_loadu_si256((const __m256i *) (cols + k));
      __m256i i1 = _mm256_loadu_si256((const __m256i *) (cols + k + 8));
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(values + k),     _mm256_i32gather_ps(x, i0, 4), a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(values + k + 8), _mm256_i32gather_ps(x, i1, 4), a1);
    }
    for (; k < end; k += 8) {
      int     r   = end - k < 8 ? end - k : 8;
      __m256i msk = lanes8_32(r);
      __m256i idx = _mm256_maskload_epi32(cols + k, msk);
      __m256  vx  = _mm256_mask_i32gather_ps(_mm256_setzero_ps(), x, idx, _mm256_castsi256_ps(msk), 4);
      a0 = _mm256_fmadd_ps(_mm256_maskload_ps(values + k, msk), vx, a0);
    }
    y[row] = hsum_ps(_mm256_add_ps(a0, a1));
  }
}

void spmv_p32_avx2(int m, const int *rows, const int *cols, const double *values,
                   const float *x, double *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m256d a0 = _mm256_setzero_pd(), a1 = a0;

    for (; k + 8 <= end; k += 8) {
      __m128 x0 = _mm_i32gather_ps(x, _mm_loadu_si128((const __m128i *) (cols + k)),     4);
      __m128 x1 = _mm_i32gather_ps(x, _mm_loadu_si128((const __m128i *) (cols + k + 4)), 4);
      a0 = _mm256_fmadd_pd(_mm256_loadu_pd(values + k),     _mm256_cvtps_pd(x0), a0);   /* x widened: exact */
      a1 = _mm256_fmadd_pd(_mm256_loadu_pd(values + k + 4), _mm256_cvtps_pd(x1), a1);
    }
    for (; k < end; k += 4) {
      int     r   = end - k < 4 ? end - k : 4;
      __m128i m32 = lanes4_32(r);
      __m128i idx = _mm_maskload_epi32(cols + k, m32);
      __m128  vx  = _mm_mask_i32gather_ps(_mm_setzero_ps(), x, idx, _mm_castsi128_ps(m32), 4);
      a0 = _mm256_fmadd_pd(_mm256_maskload_pd(values + k, lanes4_64(r)), _mm256_cvtps_pd(vx), a0);
    }
    y[row] = hsum_pd(_mm256_add_pd(a0, a1));
  }
}

void spmv_s32_avx2(int m, const int *rows, const int *cols, const float *values,
                   const float *x, float *y)
{
  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m256d a0 = _mm256_setzero_pd(), a1 = a0;           /* FP64 accumulators */

    for (; k < end; k += 8) {
      int     r   = end - k < 8 ? end - k : 8;
      __m256i msk = lanes8_32(r);
      __m256i idx = _mm256_maskload_epi32(cols + k, msk);
      __m256  va  = _mm256_maskload_ps(values + k, msk);
      __m256  vx  = _mm256_mask_i32gather_ps(_mm256_setzero_ps(), x, idx, _mm256_castsi256_ps(msk), 4);
      /* FP32 operands widened to FP64: product exact, sum in FP64 */
      a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(va)),
                           _mm256_cvtps_pd(_mm256_castps256_ps128(vx)), a0);
      a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(va, 1)),
                           _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)), a1);
    }
    y[row] = (float) hsum_pd(_mm256_add_pd(a0, a1));
  }
}

void spmv_p16_avx2(int m, const int *rows, const int *cols, const float *values,
                   const uint16_t *x, float *y)
{
  const int *xw = (const int *) (const void *) x;   /* 32-bit words, scale 2 */

  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;

    for (; k + 16 <= end; k += 16) {
      __m256i i0 = _mm256_loadu_si256((const __m256i *) (cols + k));
      __m256i i1 = _mm256_loadu_si256((const __m256i *) (cols + k + 8));
      /* 32-bit word at x + col, BF16 element in its lower half */
      __m256  x0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_i32gather_epi32(xw, i0, 2), 16));
      __m256  x1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_i32gather_epi32(xw, i1, 2), 16));
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(values + k),     x0, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(values + k + 8), x1, a1);
    }
    for (; k < end; k += 8) {
      int     r   = end - k < 8 ? end - k : 8;
      __m256i msk = lanes8_32(r);
      __m256i idx = _mm256_maskload_epi32(cols + k, msk);
      __m256i g   = _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), xw, idx, msk, 2);
      a0 = _mm256_fmadd_ps(_mm256_maskload_ps(values + k, msk),
                           _mm256_castsi256_ps(_mm256_slli_epi32(g, 16)), a0);
    }
    y[row] = hsum_ps(_mm256_add_ps(a0, a1));
  }
}

/* 4 BF16 patterns -> 4 doubles (exact) */
static inline __m256d bf16x4_to_pd(const uint16_t *p)
{
  __m128i h = _mm_loadl_epi64((const __m128i *) p);             /* 4 x 16 bits */
  return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(h), 16)));
}

void spmv_adaptive_avx2(const adaptive_t *S, const double *x, double *y)
{
  for (int row = 0; row < S->m; ++row) {
    __m256d a = _mm256_setzero_pd();
    double  t = 0.0;
    int     k, end;

    /* A1: FP64 values */
    for (k = S->rows1[row], end = S->rows1[row + 1]; k < end; k += 4) {
      int r = end - k < 4 ? end - k : 4;
      a = _mm256_fmadd_pd(_mm256_maskload_pd(S->values1 + k, lanes4_64(r)),
                          gather4_pd_masked(x, S->cols1 + k, r), a);
    }
    /* A2: FP32 values, widened (exact) */
    for (k = S->rows2[row], end = S->rows2[row + 1]; k < end; k += 4) {
      int r = end - k < 4 ? end - k : 4;
      __m256d v = _mm256_cvtps_pd(_mm_maskload_ps(S->values2 + k, lanes4_32(r)));
      a = _mm256_fmadd_pd(v, gather4_pd_masked(x, S->cols2 + k, r), a);
    }
    /* A3: BF16 values, widened (exact); the last ones one by one */
    for (k = S->rows3[row], end = S->rows3[row + 1]; k + 4 <= end; k += 4)
      a = _mm256_fmadd_pd(bf16x4_to_pd(S->values3 + k), gather4_pd(x, S->cols3 + k), a);
    for (; k < end; k++)
      t = fma((double) bf16_to_float(S->values3[k]), x[S->cols3[k]], t);

    y[row] = hsum_pd(a) + t;
  }
}

void spmv_bf16_avx2(int m, const int *rows, const int *cols, const uint16_t *values,
                    const uint16_t *x, uint16_t *y)
{
  const int *xw = (const int *) (const void *) x;   /* 32-bit words, scale 2 */

  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int   k = rows[row];
    float t = 0.0f;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;

    for (; k + 16 <= end; k += 16) {
      __m256i i0 = _mm256_loadu_si256((const __m256i *) (cols + k));
      __m256i i1 = _mm256_loadu_si256((const __m256i *) (cols + k + 8));
      __m256i h  = _mm256_loadu_si256((const __m256i *) (values + k));   /* 16 BF16 */
      __m256  v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(h)), 16));
      __m256  v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(h, 1)), 16));
      __m256  x0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_i32gather_epi32(xw, i0, 2), 16));
      __m256  x1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_i32gather_epi32(xw, i1, 2), 16));
      a0 = _mm256_fmadd_ps(v0, x0, a0);
      a1 = _mm256_fmadd_ps(v1, x1, a1);
    }
    if (k + 8 <= end) {
      __m256i i0 = _mm256_loadu_si256((const __m256i *) (cols + k));
      __m128i h  = _mm_loadu_si128((const __m128i *) (values + k));       /* 8 BF16 */
      __m256  v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
      __m256  x0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_i32gather_epi32(xw, i0, 2), 16));
      a0 = _mm256_fmadd_ps(v0, x0, a0);
      k += 8;
    }
    for (; k < end; k++) t = fmaf(bf16_to_float(values[k]), bf16_to_float(x[cols[k]]), t);
    y[row] = float_to_bf16(hsum_ps(_mm256_add_ps(a0, a1)) + t);
  }
}

void spmv_p16d_avx2(int m, const int *rows, const int *cols, const double *values,
                    const uint16_t *x, double *y)
{
  const int *xw = (const int *) (const void *) x;   /* 32-bit words, scale 2 */

  for (int row = 0; row < m; ++row) {
    const int end = rows[row + 1];
    int k = rows[row];
    __m256d a0 = _mm256_setzero_pd(), a1 = a0;

    for (; k + 8 <= end; k += 8) {
      __m128i g0 = _mm_i32gather_epi32(xw, _mm_loadu_si128((const __m128i *) (cols + k)),     2);
      __m128i g1 = _mm_i32gather_epi32(xw, _mm_loadu_si128((const __m128i *) (cols + k + 4)), 2);
      a0 = _mm256_fmadd_pd(_mm256_loadu_pd(values + k),     _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(g0, 16))), a0);
      a1 = _mm256_fmadd_pd(_mm256_loadu_pd(values + k + 4), _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(g1, 16))), a1);
    }
    for (; k < end; k += 4) {
      int     r   = end - k < 4 ? end - k : 4;
      __m128i m32 = lanes4_32(r);
      __m128i idx = _mm_maskload_epi32(cols + k, m32);
      __m128i g   = _mm_mask_i32gather_epi32(_mm_setzero_si128(), xw, idx, m32, 2);
      a0 = _mm256_fmadd_pd(_mm256_maskload_pd(values + k, lanes4_64(r)),
                           _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(g, 16))), a0);
    }
    y[row] = hsum_pd(_mm256_add_pd(a0, a1));
  }
}
#endif
