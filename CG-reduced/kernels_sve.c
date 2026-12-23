/*
 * kernels_sve.c -- Arm SVE2 kernels, one explicit routine per variant (no macros).
 * ACLE intrinsics, vector-length agnostic. Same interface, partition (prange) and numerics as
 * the previous version: FP32 reductions accumulate in FP32 lanes over blocks of CH elements and
 * then in FP64; FP64 reductions accumulate in FP64 lanes. Thread partials are summed in order.
 *
 * Naming: *_f32 / *_f64 operand types; _h = FP16 operand or matrix values; _g = also returns
 * gamma = x'y; _l1 / _l2 = stopping norm sum w|r| or sum w r^2 (g_stop_l2, see pcg_lp.h).
 * The kernels always apply the Jacobi step; when the caller passes invd == NULL the wrappers
 * substitute a vector of ones (exact, same results).
 */
#include "pcg_lp.h"
#include <arm_sve.h>
#include <math.h>
#include <stdlib.h>
#include <omp.h>

static const int CH = 1024;

static double sum_parts(const double *p, int nt) { double s = 0.0; for (int t = 0; t < nt; t++) s += p[t]; return s; }
static float  max_parts(const float *p, int nt)  { float m = 0.0f; for (int t = 0; t < nt; t++) if (p[t] > m) m = p[t]; return m; }

static inline svfloat32_t ld_h(svbool_t pg, const f16 *h)
{
  return svcvt_f32_f16_x(pg, svreinterpret_f16_u32(svld1uh_u32(pg, (const uint16_t *)h)));
}
static inline svfloat32_t gather_h(svbool_t pg, const f16 *h, svint32_t idx)
{
  return svcvt_f32_f16_x(pg, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pg, (const uint16_t *)h, idx)));
}
static inline void st_h(svbool_t pg, f16 *h, svfloat32_t v)
{
  svst1h_u32(pg, (uint16_t *)h, svreinterpret_u32_f16(svcvt_f16_f32_x(pg, v)));
}

/* vectors of ones for the no-Jacobi case */
static float  *ones32 = NULL;  static int ones32_n = 0;
static double *ones64 = NULL;  static int ones64_n = 0;

static const float *get_ones32(int n)
{
  if (ones32_n != n) {
    free(ones32);
    ones32 = xalloc(sizeof(float) * (size_t)n);
#pragma omp parallel
    { int lo, hi; prange(n, &lo, &hi); for (int i = lo; i < hi; i++) ones32[i] = 1.0f; }
    ones32_n = n;
  }
  return ones32;
}
static const double *get_ones64(int n)
{
  if (ones64_n != n) {
    free(ones64);
    ones64 = xalloc(sizeof(double) * (size_t)n);
#pragma omp parallel
    { int lo, hi; prange(n, &lo, &hi); for (int i = lo; i < hi; i++) ones64[i] = 1.0; }
    ones64_n = n;
  }
  return ones64;
}

/* ====================================================================== FP32: SpMV */
/* y = A x; A values FP32 or FP16 (_h first), x FP32 or FP16 (_h second); _g: gamma = x'y */

static void spmv32_f32_f32(const op32 *A, const float *x, float *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const float *v = (const float *)A->val, *d = A->diag;
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, v + k), svld1_gather_s32index_f32(pg, x, ix));
      }
      y[i] = d[i] * x[i] + svaddv_f32(svptrue_b32(), acc);
    }
  }
}

static void spmv32_f32_f32_g(const op32 *A, const float *x, float *y, double *gamma)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const float *v = (const float *)A->val, *d = A->diag;
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double g = 0.0;
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, v + k), svld1_gather_s32index_f32(pg, x, ix));
      }
      float xi = x[i];
      float s = d[i] * xi + svaddv_f32(svptrue_b32(), acc);
      y[i] = s;
      g += (double)xi * (double)s;
    }
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

/*
static void spmv32_f32_h(const op32 *A, const f16 *xh, float *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const float *v = (const float *)A->val, *d = A->diag;
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, v + k), gather_h(pg, xh, ix));
      }
      y[i] = d[i] * (float)xh[i] + svaddv_f32(svptrue_b32(), acc);
    }
  }
}
*/

//PCG_FP32_p16
static void spmv32_f32_h(const op32 *A, const f16 *xh, float *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const float *v = (const float *)A->val, *d = A->diag;
  const uint16_t *xb = (const uint16_t *)xh;
  const int vl  = (int)svcntw();
  const int vl2 = 2 * vl, vl3 = 3 * vl, vl4 = 4 * vl;

#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);

    for (int i = lo; i < hi; i++) {
      const int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
      int k = k0;

      // Cuerpo: sin predicado, 4 gathers independientes en vuelo
      for (; k + vl4 <= k1; k += vl4) {
        svint32_t i0 = svld1_s32(pt, ci + k);
        svint32_t i1 = svld1_s32(pt, ci + k + vl);
        svint32_t i2 = svld1_s32(pt, ci + k + vl2);
        svint32_t i3 = svld1_s32(pt, ci + k + vl3);
        svfloat32_t x0 = svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, i0)));
        svfloat32_t x1 = svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, i1)));
        svfloat32_t x2 = svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, i2)));
        svfloat32_t x3 = svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, i3)));
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),       x0);
        a1 = svmla_f32_x(pt, a1, svld1_f32(pt, v + k + vl),  x1);
        a2 = svmla_f32_x(pt, a2, svld1_f32(pt, v + k + vl2), x2);
        a3 = svmla_f32_x(pt, a3, svld1_f32(pt, v + k + vl3), x3);
      }

      // Resto (< 4*vl): un vector por paso, un solo whilelt, como tu original
      for (; k < k1; k += vl) {
        const svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        svfloat32_t xv = svcvt_f32_f16_x(pg, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pg, xb, ix)));
        a0 = svmla_f32_m(pg, a0, svld1_f32(pg, v + k), xv);
      }

      y[i] = d[i] * (float)xh[i]
           + svaddv_f32(pt, svadd_f32_x(pt, svadd_f32_x(pt, a0, a1),
                                            svadd_f32_x(pt, a2, a3)));
    }
  }
}




static void spmv32_f32_h_g(const op32 *A, const f16 *xh, float *y, double *gamma)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const float *v = (const float *)A->val, *d = A->diag;
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double g = 0.0;
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, v + k), gather_h(pg, xh, ix));
      }
      float xi = (float)xh[i];
      float s = d[i] * xi + svaddv_f32(svptrue_b32(), acc);
      y[i] = s;
      g += (double)xi * (double)s;
    }
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

//PCG_U16C
static void spmv32_h_f32(const op32 *A, const float *x, float *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const f16 *v = (const f16 *)A->val;
  const float *d = A->diag;
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, ld_h(pg, v + k), svld1_gather_s32index_f32(pg, x, ix));
      }
      y[i] = d[i] * x[i] + svaddv_f32(svptrue_b32(), acc);
    }
  }
}

static void spmv32_h_f32_g(const op32 *A, const float *x, float *y, double *gamma)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const f16 *v = (const f16 *)A->val;
  const float *d = A->diag;
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double g = 0.0;
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, ld_h(pg, v + k), svld1_gather_s32index_f32(pg, x, ix));
      }
      float xi = x[i];
      float s = d[i] * xi + svaddv_f32(svptrue_b32(), acc);
      y[i] = s;
      g += (double)xi * (double)s;
    }
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}


//PCG_U16C_p16
/*
static void spmv32_h_h(const op32 *A, const f16 *xh, float *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const f16 *v = (const f16 *)A->val;
  const float *d = A->diag;
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, ld_h(pg, v + k), gather_h(pg, xh, ix));
      }
      y[i] = d[i] * (float)xh[i] + svaddv_f32(svptrue_b32(), acc);
    }
  }
}
*/
static void spmv32_h_h(const op32 *A, const f16 *xh, float *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const uint16_t *vb = (const uint16_t *)A->val;
  const uint16_t *xb = (const uint16_t *)xh;
  const float *d = A->diag;
  const int vl = (int)svcntw();

#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmlalb_f32(acc,
                svreinterpret_f16_u32(svld1uh_u32(pg, vb + k)),
                svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pg, xb, ix)));
      }
      y[i] = d[i] * (float)xh[i] + svaddv_f32(svptrue_b32(), acc);
    }
  }
}

// gcc -O3 -march=armv8.2-a+sve2 -fopenmp
/*
static void spmv32_h_h(const op32 *A, const f16 *xh, float *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const uint16_t *vb = (const uint16_t *)A->val;
  const uint16_t *xb = (const uint16_t *)xh;
  const float *d = A->diag;
  const int vl = (int)svcntw(), vl2 = 2 * vl;

#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32(), pth = svptrue_b16();
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1], k = k0;
      svfloat32_t ab = svdup_f32(0.0f), at = ab;

      // 2*vl nnz por iteración: 1 load de v, 2 gathers, 2 fmlal
      for (; k + vl2 <= k1; k += vl2) {
        svint32x2_t ii = svld2_s32(pt, ci + k);          // pares / impares
        svuint32_t ge = svld1uh_gather_s32index_u32(pt, xb, svget2_s32(ii, 0));
        svuint32_t go = svld1uh_gather_s32index_u32(pt, xb, svget2_s32(ii, 1));
        svfloat16_t xp = svreinterpret_f16_u32(svsli_n_u32(ge, go, 16)); // (go<<16)|ge
        svfloat16_t vp = svld1_f16(pth, (const float16_t *)vb + k);
        ab = svmlalb_f32(ab, vp, xp);                    // v[k+2e]   * x[ci[k+2e]]
        at = svmlalt_f32(at, vp, xp);                    // v[k+2e+1] * x[ci[k+2e+1]]
      }
      // Resto (< 2*vl): el paso simple de siempre
      for (; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        ab = svmlalb_f32(ab,
               svreinterpret_f16_u32(svld1uh_u32(pg, vb + k)),
               svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pg, xb, ix)));
      }
      y[i] = d[i] * (float)xh[i] + svaddv_f32(pt, svadd_f32_x(pt, ab, at));
    }
  }
}
*/
static void spmv32_h_h_g(const op32 *A, const f16 *xh, float *y, double *gamma)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const f16 *v = (const f16 *)A->val;
  const float *d = A->diag;
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double g = 0.0;
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b32_s32(k, k1);
        svint32_t ix = svld1_s32(pg, ci + k);
        acc = svmla_f32_m(pg, acc, ld_h(pg, v + k), gather_h(pg, xh, ix));
      }
      float xi = (float)xh[i];
      float s = d[i] * xi + svaddv_f32(svptrue_b32(), acc);
      y[i] = s;
      g += (double)xi * (double)s;
    }
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}


/* ================================================================ FP32: SpMV in SELL-C-sigma */
/* Chunks of C = SELL_C32 rows (one vector of 32-bit lanes; main checks svcntw() == SELL_C32).
 * Lane s of a step holds the next stored entry of row b*C+s: contiguous loads of values and
 * column indices, one gather of the operand, one multiply-add; two accumulators alternate to
 * hide the latency of the multiply-add. No horizontal reduction: the C sums are the C results.
 * Padding has value 0 and the row's own column index. Each thread owns whole chunks (prange).
 * _h_h uses FMLALB (svmlalb_f32): FP16 values times FP16 operand accumulated in FP32, without
 * conversion instructions (both are loaded into the bottom half of each 32-bit lane). */

static void sell32_f32_f32(const op32 *A, const float *x, float *y)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const float *v = (const float *)A->val;
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
        a1 = svmla_f32_x(pt, a1, svld1_f32(pt, v + k + C),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k + C)));
      }
      if (k < k1) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svld1_f32(pr, x + r0);
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
    }
  }
}

static void sell32_f32_f32_g(const op32 *A, const float *x, float *y, double *gamma)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const float *v = (const float *)A->val;
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    const int tid = omp_get_thread_num();
    double g = 0.0;
    svfloat32_t ga = svdup_f32(0.0f);
    int cnt = 0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
        a1 = svmla_f32_x(pt, a1, svld1_f32(pt, v + k + C),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k + C)));
      }
      if (k < k1) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svld1_f32(pr, x + r0);
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
      ga = svmla_f32_m(pr, ga, xr, yv);
      if (++cnt == 64) { g += svaddv_f32(pt, ga);  ga = svdup_f32(0.0f);  cnt = 0; }
    }
    g += svaddv_f32(pt, ga);
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

static void sell32_f32_h(const op32 *A, const f16 *xh, float *y)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const float *v = (const float *)A->val;
  const uint16_t *xb = (const uint16_t *)xh;
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k)))));
        a1 = svmla_f32_x(pt, a1, svld1_f32(pt, v + k + C),
                         svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k + C)))));
      }
      if (k < k1) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k)))));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svcvt_f32_f16_x(pr, svreinterpret_f16_u32(svld1uh_u32(pr, xb + r0)));
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
    }
  }
}

static void sell32_f32_h_g(const op32 *A, const f16 *xh, float *y, double *gamma)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const float *v = (const float *)A->val;
  const uint16_t *xb = (const uint16_t *)xh;
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    const int tid = omp_get_thread_num();
    double g = 0.0;
    svfloat32_t ga = svdup_f32(0.0f);
    int cnt = 0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k)))));
        a1 = svmla_f32_x(pt, a1, svld1_f32(pt, v + k + C),
                         svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k + C)))));
      }
      if (k < k1) {
        a0 = svmla_f32_x(pt, a0, svld1_f32(pt, v + k),
                         svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k)))));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svcvt_f32_f16_x(pr, svreinterpret_f16_u32(svld1uh_u32(pr, xb + r0)));
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
      ga = svmla_f32_m(pr, ga, xr, yv);
      if (++cnt == 64) { g += svaddv_f32(pt, ga);  ga = svdup_f32(0.0f);  cnt = 0; }
    }
    g += svaddv_f32(pt, ga);
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

static void sell32_h_f32(const op32 *A, const float *x, float *y)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const uint16_t *vb = (const uint16_t *)A->val;
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f32_x(pt, a0, svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k))),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
        a1 = svmla_f32_x(pt, a1, svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k + C))),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k + C)));
      }
      if (k < k1) {
        a0 = svmla_f32_x(pt, a0, svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k))),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svld1_f32(pr, x + r0);
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
    }
  }
}

static void sell32_h_f32_g(const op32 *A, const float *x, float *y, double *gamma)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const uint16_t *vb = (const uint16_t *)A->val;
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    const int tid = omp_get_thread_num();
    double g = 0.0;
    svfloat32_t ga = svdup_f32(0.0f);
    int cnt = 0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f32_x(pt, a0, svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k))),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
        a1 = svmla_f32_x(pt, a1, svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k + C))),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k + C)));
      }
      if (k < k1) {
        a0 = svmla_f32_x(pt, a0, svcvt_f32_f16_x(pt, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k))),
                         svld1_gather_s32index_f32(pt, x, svld1_s32(pt, ci + k)));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svld1_f32(pr, x + r0);
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
      ga = svmla_f32_m(pr, ga, xr, yv);
      if (++cnt == 64) { g += svaddv_f32(pt, ga);  ga = svdup_f32(0.0f);  cnt = 0; }
    }
    g += svaddv_f32(pt, ga);
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

static void sell32_h_h(const op32 *A, const f16 *xh, float *y)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const uint16_t *vb = (const uint16_t *)A->val;
  const uint16_t *xb = (const uint16_t *)xh;
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmlalb_f32(a0, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k)),
                         svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k))));
        a1 = svmlalb_f32(a1, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k + C)),
                         svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k + C))));
      }
      if (k < k1) {
        a0 = svmlalb_f32(a0, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k)),
                         svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k))));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svcvt_f32_f16_x(pr, svreinterpret_f16_u32(svld1uh_u32(pr, xb + r0)));
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
    }
  }
}

static void sell32_h_h_g(const op32 *A, const f16 *xh, float *y, double *gamma)
{
  const int n = A->n, C = SELL_C32;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const float *d = A->diag;
  const uint16_t *vb = (const uint16_t *)A->val;
  const uint16_t *xb = (const uint16_t *)xh;
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b32();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    const int tid = omp_get_thread_num();
    double g = 0.0;
    svfloat32_t ga = svdup_f32(0.0f);
    int cnt = 0;
    for (int b = b0; b < b1; b++) {
      svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmlalb_f32(a0, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k)),
                         svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k))));
        a1 = svmlalb_f32(a1, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k + C)),
                         svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k + C))));
      }
      if (k < k1) {
        a0 = svmlalb_f32(a0, svreinterpret_f16_u32(svld1uh_u32(pt, vb + k)),
                         svreinterpret_f16_u32(svld1uh_gather_s32index_u32(pt, xb, svld1_s32(pt, ci + k))));
      }
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b32_s32(r0, n);
      const svfloat32_t xr = svcvt_f32_f16_x(pr, svreinterpret_f16_u32(svld1uh_u32(pr, xb + r0)));
      const svfloat32_t yv = svmla_f32_x(pr, svadd_f32_x(pt, a0, a1), svld1_f32(pr, d + r0), xr);
      svst1_f32(pr, y + r0, yv);
      ga = svmla_f32_m(pr, ga, xr, yv);
      if (++cnt == 64) { g += svaddv_f32(pt, ga);  ga = svdup_f32(0.0f);  cnt = 0; }
    }
    g += svaddv_f32(pt, ga);
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

static void sell32(const op32 *A, const float *x, const f16 *xh, float *y, double *gamma)
{
  const int vh = A->vtype == VAL_F16;
  if (!xh) {
    if (!vh) { if (gamma) sell32_f32_f32_g(A, x, y, gamma);  else sell32_f32_f32(A, x, y); }
    else     { if (gamma) sell32_h_f32_g(A, x, y, gamma);    else sell32_h_f32(A, x, y); }
  } else {
    if (!vh) { if (gamma) sell32_f32_h_g(A, xh, y, gamma);   else sell32_f32_h(A, xh, y); }
    else     { if (gamma) sell32_h_h_g(A, xh, y, gamma);     else sell32_h_h(A, xh, y); }
  }
}

static void spmv32(const op32 *A, const float *x, const f16 *xh, float *y, double *gamma)
{
  if (A->fmt == FMT_SELL) { sell32(A, x, xh, y, gamma); return; }
  const int vh = A->vtype == VAL_F16;
  if (!xh) {
    if (!vh) { if (gamma) spmv32_f32_f32_g(A, x, y, gamma);  else spmv32_f32_f32(A, x, y); }
    else     { if (gamma) spmv32_h_f32_g(A, x, y, gamma);    else spmv32_h_f32(A, x, y); }
  } else {
    if (!vh) { if (gamma) spmv32_f32_h_g(A, xh, y, gamma);   else spmv32_f32_h(A, xh, y); }
    else     { if (gamma) spmv32_h_h_g(A, xh, y, gamma);     else spmv32_h_h(A, xh, y); }
  }
}

/* ====================================================================== FP32: vector kernels */

static double dot32(int n, const float *a, const float *b)
{
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double s = 0.0;
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t acc = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, a + i), svld1_f32(pg, b + i));
      }
      s += svaddv_f32(svptrue_b32(), acc);
    }
    part[tid] = s;
    if (tid == 0) nt = omp_get_num_threads();
  }
  return sum_parts(part, nt);
}

static double dot32_h(int n, const float *a, const f16 *h)
{
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double s = 0.0;
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t acc = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, a + i), ld_h(pg, h + i));
      }
      s += svaddv_f32(svptrue_b32(), acc);
    }
    part[tid] = s;
    if (tid == 0) nt = omp_get_num_threads();
  }
  return sum_parts(part, nt);
}

static void mul32(int n, const float *a, const float *b, float *z)
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      svst1_f32(pg, z + i, svmul_f32_x(pg, svld1_f32(pg, a + i), svld1_f32(pg, b + i)));
    }
  }
}

static void copy32(int n, const float *z, float *p)
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      svst1_f32(pg, p + i, svld1_f32(pg, z + i));
    }
  }
}

static void xpby32(int n, const float *z, float beta, float *p)      /* p = z + beta p */
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      svst1_f32(pg, p + i, svmla_n_f32_x(pg, svld1_f32(pg, z + i), svld1_f32(pg, p + i), beta));
    }
  }
}

static void xpby32_entry(int n, const float *z, float beta, float *p)   /* beta = 0: p = z */
{
  if (beta == 0.0f) copy32(n, z, p); else xpby32(n, z, beta, p);
}

static void axpy32(int n, float a, const float *x, float *y)
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      svst1_f32(pg, y + i, svmla_n_f32_x(pg, svld1_f32(pg, y + i), svld1_f32(pg, x + i), a));
    }
  }
}

static void axpy32_h(int n, float a, const f16 *h, float *y)
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      svst1_f32(pg, y + i, svmla_n_f32_x(pg, svld1_f32(pg, y + i), ld_h(pg, h + i), a));
    }
  }
}

static double norm32_l1(int n, const float *w, const float *r)
{
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double s = 0.0;
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t acc = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, w + i), svabs_f32_x(pg, svld1_f32(pg, r + i)));
      }
      s += svaddv_f32(svptrue_b32(), acc);
    }
    part[tid] = s;
    if (tid == 0) nt = omp_get_num_threads();
  }
  return sum_parts(part, nt);
}

static double norm32_l2(int n, const float *w, const float *r)
{
  const int vl = (int)svcntw();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double s = 0.0;
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t acc = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svfloat32_t ri = svld1_f32(pg, r + i);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, w + i), svmul_f32_x(pg, ri, ri));
      }
      s += svaddv_f32(svptrue_b32(), acc);
    }
    part[tid] = s;
    if (tid == 0) nt = omp_get_num_threads();
  }
  return sum_parts(part, nt);
}

static double norm1w32(int n, const float *w, const float *r)
{
  return g_stop_l2 ? norm32_l2(n, w, r) : norm32_l1(n, w, r);
}

static float maxabs32(int n, const float *p)
{
  const int vl = (int)svcntw();
  int nt = 1; float part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    svfloat32_t mx = svdup_f32(0.0f);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      mx = svmax_f32_m(pg, mx, svabs_f32_x(pg, svld1_f32(pg, p + i)));
    }
    part[tid] = svmaxv_f32(svptrue_b32(), mx);
    if (tid == 0) nt = omp_get_num_threads();
  }
  return max_parts(part, nt);
}

static void cvt32_h(int n, const float *p, float scale, f16 *h)
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      st_h(pg, h + i, svmul_n_f32_x(pg, svld1_f32(pg, p + i), scale));
    }
  }
}

static void copy_zero32(int n, const float *b, float *r, float *c)
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      svst1_f32(pg, r + i, svld1_f32(pg, b + i));
      svst1_f32(pg, c + i, svdup_f32(0.0f));
    }
  }
}

/* ---- K0: c = 0, r = b, p = invd.*r, rho = r'p (nu is computed afterwards with norm1w32) */

static void k0_32_core(int n, const float *b, const float *invd, float *c, float *r, float *p,
                       double *rho)
{
  const int vl = (int)svcntw();
  int nt = 1; double pr[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double sr = 0.0;
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t ar = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svfloat32_t ri = svld1_f32(pg, b + i);
        svfloat32_t pi = svmul_f32_x(pg, svld1_f32(pg, invd + i), ri);
        svst1_f32(pg, r + i, ri);
        svst1_f32(pg, p + i, pi);
        svst1_f32(pg, c + i, svdup_f32(0.0f));
        ar = svmla_f32_m(pg, ar, ri, pi);
      }
      sr += svaddv_f32(svptrue_b32(), ar);
    }
    pr[tid] = sr;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);
}

static void k0_32_pmax_core(int n, const float *b, const float *invd, float *c, float *r, float *p,
                            double *rho, float *pmax)
{
  const int vl = (int)svcntw();
  int nt = 1; double pr[MAXTHREADS]; float pm[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double sr = 0.0;
    svfloat32_t mx = svdup_f32(0.0f);
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t ar = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svfloat32_t ri = svld1_f32(pg, b + i);
        svfloat32_t pi = svmul_f32_x(pg, svld1_f32(pg, invd + i), ri);
        svst1_f32(pg, r + i, ri);
        svst1_f32(pg, p + i, pi);
        svst1_f32(pg, c + i, svdup_f32(0.0f));
        ar = svmla_f32_m(pg, ar, ri, pi);
        mx = svmax_f32_m(pg, mx, svabs_f32_x(pg, pi));
      }
      sr += svaddv_f32(svptrue_b32(), ar);
    }
    pr[tid] = sr;
    pm[tid] = svmaxv_f32(svptrue_b32(), mx);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);
  *pmax = max_parts(pm, nt);
}

static void k0_32(int n, const float *b, const float *invd, const float *w, float *c, float *r,
                  float *p, double *rho, double *nu, float *pmax)
{
  if (!invd) invd = get_ones32(n);
  if (pmax) k0_32_pmax_core(n, b, invd, c, r, p, rho, pmax);
  else      k0_32_core(n, b, invd, c, r, p, rho);
  *nu = norm1w32(n, w, r);
}

/* ---- K2: c += alpha*d (d = p, or h in the _h variants), r -= alpha*q, rho = r'(invd.*r),
 *          nu = sum w|r| (_l1) or sum w r^2 (_l2); _h variants also tmax = max|invd.*r| */

static void k2_32_p_l1(int n, float alpha, float *c, const float *p, float *r, const float *q,
                       const float *invd, const float *w, double *rho, double *nu)
{
  const int vl = (int)svcntw();
  int nt = 1; double pr[MAXTHREADS], pn[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double sr = 0.0, sn = 0.0;
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t ar = svdup_f32(0.0f), an = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svst1_f32(pg, c + i, svmla_n_f32_x(pg, svld1_f32(pg, c + i), svld1_f32(pg, p + i), alpha));
        svfloat32_t ri = svmls_n_f32_x(pg, svld1_f32(pg, r + i), svld1_f32(pg, q + i), alpha);
        svst1_f32(pg, r + i, ri);
        svfloat32_t zi = svmul_f32_x(pg, svld1_f32(pg, invd + i), ri);
        ar = svmla_f32_m(pg, ar, ri, zi);
        an = svmla_f32_m(pg, an, svld1_f32(pg, w + i), svabs_f32_x(pg, ri));
      }
      sr += svaddv_f32(svptrue_b32(), ar);
      sn += svaddv_f32(svptrue_b32(), an);
    }
    pr[tid] = sr;  pn[tid] = sn;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);  *nu = sum_parts(pn, nt);
}

static void k2_32_p_l2(int n, float alpha, float *c, const float *p, float *r, const float *q,
                       const float *invd, const float *w, double *rho, double *nu)
{
  const int vl = (int)svcntw();
  int nt = 1; double pr[MAXTHREADS], pn[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double sr = 0.0, sn = 0.0;
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t ar = svdup_f32(0.0f), an = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svst1_f32(pg, c + i, svmla_n_f32_x(pg, svld1_f32(pg, c + i), svld1_f32(pg, p + i), alpha));
        svfloat32_t ri = svmls_n_f32_x(pg, svld1_f32(pg, r + i), svld1_f32(pg, q + i), alpha);
        svst1_f32(pg, r + i, ri);
        svfloat32_t zi = svmul_f32_x(pg, svld1_f32(pg, invd + i), ri);
        ar = svmla_f32_m(pg, ar, ri, zi);
        an = svmla_f32_m(pg, an, svld1_f32(pg, w + i), svmul_f32_x(pg, ri, ri));
      }
      sr += svaddv_f32(svptrue_b32(), ar);
      sn += svaddv_f32(svptrue_b32(), an);
    }
    pr[tid] = sr;  pn[tid] = sn;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);  *nu = sum_parts(pn, nt);
}

static void k2_32_h_l1(int n, float alpha, float *c, const f16 *h, float *r, const float *q,
                       const float *invd, const float *w, double *rho, double *nu, float *tmax)
{
  const int vl = (int)svcntw();
  int nt = 1; double pr[MAXTHREADS], pn[MAXTHREADS]; float pm[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double sr = 0.0, sn = 0.0;
    svfloat32_t mx = svdup_f32(0.0f);
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t ar = svdup_f32(0.0f), an = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svst1_f32(pg, c + i, svmla_n_f32_x(pg, svld1_f32(pg, c + i), ld_h(pg, h + i), alpha));
        svfloat32_t ri = svmls_n_f32_x(pg, svld1_f32(pg, r + i), svld1_f32(pg, q + i), alpha);
        svst1_f32(pg, r + i, ri);
        svfloat32_t zi = svmul_f32_x(pg, svld1_f32(pg, invd + i), ri);
        ar = svmla_f32_m(pg, ar, ri, zi);
        an = svmla_f32_m(pg, an, svld1_f32(pg, w + i), svabs_f32_x(pg, ri));
        mx = svmax_f32_m(pg, mx, svabs_f32_x(pg, zi));
      }
      sr += svaddv_f32(svptrue_b32(), ar);
      sn += svaddv_f32(svptrue_b32(), an);
    }
    pr[tid] = sr;  pn[tid] = sn;  pm[tid] = svmaxv_f32(svptrue_b32(), mx);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);  *nu = sum_parts(pn, nt);  *tmax = max_parts(pm, nt);
}

static void k2_32_h_l2(int n, float alpha, float *c, const f16 *h, float *r, const float *q,
                       const float *invd, const float *w, double *rho, double *nu, float *tmax)
{
  const int vl = (int)svcntw();
  int nt = 1; double pr[MAXTHREADS], pn[MAXTHREADS]; float pm[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double sr = 0.0, sn = 0.0;
    svfloat32_t mx = svdup_f32(0.0f);
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t ar = svdup_f32(0.0f), an = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svst1_f32(pg, c + i, svmla_n_f32_x(pg, svld1_f32(pg, c + i), ld_h(pg, h + i), alpha));
        svfloat32_t ri = svmls_n_f32_x(pg, svld1_f32(pg, r + i), svld1_f32(pg, q + i), alpha);
        svst1_f32(pg, r + i, ri);
        svfloat32_t zi = svmul_f32_x(pg, svld1_f32(pg, invd + i), ri);
        ar = svmla_f32_m(pg, ar, ri, zi);
        an = svmla_f32_m(pg, an, svld1_f32(pg, w + i), svmul_f32_x(pg, ri, ri));
        mx = svmax_f32_m(pg, mx, svabs_f32_x(pg, zi));
      }
      sr += svaddv_f32(svptrue_b32(), ar);
      sn += svaddv_f32(svptrue_b32(), an);
    }
    pr[tid] = sr;  pn[tid] = sn;  pm[tid] = svmaxv_f32(svptrue_b32(), mx);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);  *nu = sum_parts(pn, nt);  *tmax = max_parts(pm, nt);
}

static void k2_32(int n, float alpha, float *c, const float *p, const f16 *h, float *r,
                  const float *q, const float *invd, const float *w, double *rho, double *nu,
                  float *tmax)
{
  if (!invd) invd = get_ones32(n);
  if (h) { if (g_stop_l2) k2_32_h_l2(n, alpha, c, h, r, q, invd, w, rho, nu, tmax);
           else           k2_32_h_l1(n, alpha, c, h, r, q, invd, w, rho, nu, tmax); }
  else   { if (g_stop_l2) k2_32_p_l2(n, alpha, c, p, r, q, invd, w, rho, nu);
           else           k2_32_p_l1(n, alpha, c, p, r, q, invd, w, rho, nu); }
}

/* ---- K3: p = invd.*r + beta*p; _h: h = fl16(scale*p), sigma = r'h, pmax = max|p| */

static void k3_32_p(int n, float beta, const float *r, const float *invd, float *p)
{
  const int vl = (int)svcntw();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b32_s32(i, hi);
      svfloat32_t zi = svmul_f32_x(pg, svld1_f32(pg, invd + i), svld1_f32(pg, r + i));
      svst1_f32(pg, p + i, svmla_n_f32_x(pg, zi, svld1_f32(pg, p + i), beta));
    }
  }
}

static void k3_32_h(int n, float beta, const float *r, const float *invd, float *p, f16 *h,
                    float scale, double *sigma, float *pmax)
{
  const int vl = (int)svcntw();
  int nt = 1; double ps[MAXTHREADS]; float pm[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double ss = 0.0;
    svfloat32_t mx = svdup_f32(0.0f);
    for (int base = lo; base < hi; base += CH) {
      int end = base + CH < hi ? base + CH : hi;
      svfloat32_t as = svdup_f32(0.0f);
      for (int i = base; i < end; i += vl) {
        svbool_t pg = svwhilelt_b32_s32(i, end);
        svfloat32_t ri = svld1_f32(pg, r + i);
        svfloat32_t zi = svmul_f32_x(pg, svld1_f32(pg, invd + i), ri);
        svfloat32_t pi = svmla_n_f32_x(pg, zi, svld1_f32(pg, p + i), beta);
        svst1_f32(pg, p + i, pi);
        svfloat16_t hh = svcvt_f16_f32_x(pg, svmul_n_f32_x(pg, pi, scale));
        svst1h_u32(pg, (uint16_t *)(h + i), svreinterpret_u32_f16(hh));
        as = svmla_f32_m(pg, as, ri, svcvt_f32_f16_x(pg, hh));
        mx = svmax_f32_m(pg, mx, svabs_f32_x(pg, pi));
      }
      ss += svaddv_f32(svptrue_b32(), as);
    }
    ps[tid] = ss;
    pm[tid] = svmaxv_f32(svptrue_b32(), mx);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *sigma = sum_parts(ps, nt);  *pmax = max_parts(pm, nt);
}

static void k3_32(int n, float beta, const float *r, const float *invd, float *p, f16 *h,
                  float scale, double *sigma, float *pmax)
{
  if (!invd) invd = get_ones32(n);
  if (h) k3_32_h(n, beta, r, invd, p, h, scale, sigma, pmax);
  else   k3_32_p(n, beta, r, invd, p);
}

const kern32 kern32_sve = {
  "sve2", spmv32, dot32, dot32_h, mul32, xpby32_entry, axpy32, axpy32_h, norm1w32, maxabs32,
  cvt32_h, copy_zero32, k0_32, k2_32, k3_32
};

/* ====================================================================== FP64 */

static void spmv64_f64(const op64 *A, const double *x, double *y)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const double *v = A->val, *d = A->diag;
  const int vl = (int)svcntd();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat64_t acc = svdup_f64(0.0);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b64_s32(k, k1);
        svint64_t ix = svld1sw_s64(pg, ci + k);
        acc = svmla_f64_m(pg, acc, svld1_f64(pg, v + k), svld1_gather_s64index_f64(pg, x, ix));
      }
      y[i] = d[i] * x[i] + svaddv_f64(svptrue_b64(), acc);
    }
  }
}

static void spmv64_f64_g(const op64 *A, const double *x, double *y, double *gamma)
{
  const int n = A->n;
  const int *rp = A->rp, *ci = A->ci;
  const double *v = A->val, *d = A->diag;
  const int vl = (int)svcntd();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    double g = 0.0;
    for (int i = lo; i < hi; i++) {
      int k0 = rp[i], k1 = rp[i + 1];
      svfloat64_t acc = svdup_f64(0.0);
      for (int k = k0; k < k1; k += vl) {
        svbool_t pg = svwhilelt_b64_s32(k, k1);
        svint64_t ix = svld1sw_s64(pg, ci + k);
        acc = svmla_f64_m(pg, acc, svld1_f64(pg, v + k), svld1_gather_s64index_f64(pg, x, ix));
      }
      double s = d[i] * x[i] + svaddv_f64(svptrue_b64(), acc);
      y[i] = s;
      g += x[i] * s;
    }
    part[tid] = g;
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

/* ================================================================ FP64: SpMV in SELL-C-sigma */
/* As sell32 with C = SELL_C64 (main checks svcntd() == SELL_C64); 32-bit column indices are
 * sign-extended into 64-bit lanes (ld1sw) for the gather. */
static void sell64_f64(const op64 *A, const double *x, double *y)
{
  const int n = A->n, C = SELL_C64;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const double *v = A->val, *d = A->diag;
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b64();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    for (int b = b0; b < b1; b++) {
      svfloat64_t a0 = svdup_f64(0.0), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f64_x(pt, a0, svld1_f64(pt, v + k), svld1_gather_s64index_f64(pt, x, svld1sw_s64(pt, ci + k)));
        a1 = svmla_f64_x(pt, a1, svld1_f64(pt, v + k + C), svld1_gather_s64index_f64(pt, x, svld1sw_s64(pt, ci + k + C)));
      }
      if (k < k1)
        a0 = svmla_f64_x(pt, a0, svld1_f64(pt, v + k), svld1_gather_s64index_f64(pt, x, svld1sw_s64(pt, ci + k)));
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b64_s32(r0, n);
      const svfloat64_t xr = svld1_f64(pr, x + r0);
      const svfloat64_t yv = svmla_f64_x(pr, svadd_f64_x(pt, a0, a1), svld1_f64(pr, d + r0), xr);
      svst1_f64(pr, y + r0, yv);
    }
  }
}

static void sell64_f64_g(const op64 *A, const double *x, double *y, double *gamma)
{
  const int n = A->n, C = SELL_C64;
  const int *ci = A->ci;
  const int64_t *cp = A->cp;
  const double *v = A->val, *d = A->diag;
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    const svbool_t pt = svptrue_b64();
    int lo, hi; prange(n, &lo, &hi);
    const int b0 = lo / C, b1 = lo < hi ? (hi + C - 1) / C : b0;
    const int tid = omp_get_thread_num();
    svfloat64_t ga = svdup_f64(0.0);
    for (int b = b0; b < b1; b++) {
      svfloat64_t a0 = svdup_f64(0.0), a1 = a0;
      int64_t k = cp[b];
      const int64_t k1 = cp[b + 1];
      for (; k + 2 * C <= k1; k += 2 * C) {
        a0 = svmla_f64_x(pt, a0, svld1_f64(pt, v + k), svld1_gather_s64index_f64(pt, x, svld1sw_s64(pt, ci + k)));
        a1 = svmla_f64_x(pt, a1, svld1_f64(pt, v + k + C), svld1_gather_s64index_f64(pt, x, svld1sw_s64(pt, ci + k + C)));
      }
      if (k < k1)
        a0 = svmla_f64_x(pt, a0, svld1_f64(pt, v + k), svld1_gather_s64index_f64(pt, x, svld1sw_s64(pt, ci + k)));
      const int r0 = b * C;
      const svbool_t pr = svwhilelt_b64_s32(r0, n);
      const svfloat64_t xr = svld1_f64(pr, x + r0);
      const svfloat64_t yv = svmla_f64_x(pr, svadd_f64_x(pt, a0, a1), svld1_f64(pr, d + r0), xr);
      svst1_f64(pr, y + r0, yv);
      ga = svmla_f64_m(pr, ga, xr, yv);
    }
    part[tid] = svaddv_f64(pt, ga);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *gamma = sum_parts(part, nt);
}

static void sell64(const op64 *A, const double *x, double *y, double *gamma)
{
  if (gamma) sell64_f64_g(A, x, y, gamma); else sell64_f64(A, x, y);
}

static void spmv64(const op64 *A, const double *x, double *y, double *gamma)
{
  if (A->fmt == FMT_SELL) { sell64(A, x, y, gamma); return; }
  if (gamma) spmv64_f64_g(A, x, y, gamma); else spmv64_f64(A, x, y);
}

static double dot64(int n, const double *a, const double *b)
{
  const int vl = (int)svcntd();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    svfloat64_t acc = svdup_f64(0.0);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      acc = svmla_f64_m(pg, acc, svld1_f64(pg, a + i), svld1_f64(pg, b + i));
    }
    part[tid] = svaddv_f64(svptrue_b64(), acc);
    if (tid == 0) nt = omp_get_num_threads();
  }
  return sum_parts(part, nt);
}

static void mul64(int n, const double *a, const double *b, double *z)
{
  const int vl = (int)svcntd();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svst1_f64(pg, z + i, svmul_f64_x(pg, svld1_f64(pg, a + i), svld1_f64(pg, b + i)));
    }
  }
}

static void copy64(int n, const double *z, double *p)
{
  const int vl = (int)svcntd();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svst1_f64(pg, p + i, svld1_f64(pg, z + i));
    }
  }
}

static void xpby64(int n, const double *z, double beta, double *p)     /* p = z + beta p */
{
  const int vl = (int)svcntd();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svst1_f64(pg, p + i, svmla_n_f64_x(pg, svld1_f64(pg, z + i), svld1_f64(pg, p + i), beta));
    }
  }
}

static void xpby64_entry(int n, const double *z, double beta, double *p)   /* beta = 0: p = z */
{
  if (beta == 0.0) copy64(n, z, p); else xpby64(n, z, beta, p);
}

static void axpy64(int n, double a, const double *x, double *y)
{
  const int vl = (int)svcntd();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svst1_f64(pg, y + i, svmla_n_f64_x(pg, svld1_f64(pg, y + i), svld1_f64(pg, x + i), a));
    }
  }
}

static double norm64_l1(int n, const double *w, const double *r)
{
  const int vl = (int)svcntd();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    svfloat64_t acc = svdup_f64(0.0);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      acc = svmla_f64_m(pg, acc, svld1_f64(pg, w + i), svabs_f64_x(pg, svld1_f64(pg, r + i)));
    }
    part[tid] = svaddv_f64(svptrue_b64(), acc);
    if (tid == 0) nt = omp_get_num_threads();
  }
  return sum_parts(part, nt);
}

static double norm64_l2(int n, const double *w, const double *r)
{
  const int vl = (int)svcntd();
  int nt = 1; double part[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    svfloat64_t acc = svdup_f64(0.0);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svfloat64_t ri = svld1_f64(pg, r + i);
      acc = svmla_f64_m(pg, acc, svld1_f64(pg, w + i), svmul_f64_x(pg, ri, ri));
    }
    part[tid] = svaddv_f64(svptrue_b64(), acc);
    if (tid == 0) nt = omp_get_num_threads();
  }
  return sum_parts(part, nt);
}

static double norm1w64(int n, const double *w, const double *r)
{
  return g_stop_l2 ? norm64_l2(n, w, r) : norm64_l1(n, w, r);
}

static void copy_zero64(int n, const double *b, double *r, double *c)
{
  const int vl = (int)svcntd();
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svst1_f64(pg, r + i, svld1_f64(pg, b + i));
      svst1_f64(pg, c + i, svdup_f64(0.0));
    }
  }
}

static void k0_64_core(int n, const double *b, const double *invd, double *c, double *r, double *p,
                       double *rho)
{
  const int vl = (int)svcntd();
  int nt = 1; double pr[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    svfloat64_t ar = svdup_f64(0.0);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svfloat64_t ri = svld1_f64(pg, b + i);
      svfloat64_t pi = svmul_f64_x(pg, svld1_f64(pg, invd + i), ri);
      svst1_f64(pg, r + i, ri);
      svst1_f64(pg, p + i, pi);
      svst1_f64(pg, c + i, svdup_f64(0.0));
      ar = svmla_f64_m(pg, ar, ri, pi);
    }
    pr[tid] = svaddv_f64(svptrue_b64(), ar);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);
}

static void k0_64(int n, const double *b, const double *invd, const double *w, double *c,
                  double *r, double *p, double *rho, double *nu)
{
  if (!invd) invd = get_ones64(n);
  k0_64_core(n, b, invd, c, r, p, rho);
  *nu = norm1w64(n, w, r);
}

static void k2_64_l1(int n, double alpha, double *c, const double *p, double *r, const double *q,
                     const double *invd, const double *w, double *rho, double *nu)
{
  const int vl = (int)svcntd();
  int nt = 1; double pr[MAXTHREADS], pn[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    svfloat64_t ar = svdup_f64(0.0), an = svdup_f64(0.0);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svst1_f64(pg, c + i, svmla_n_f64_x(pg, svld1_f64(pg, c + i), svld1_f64(pg, p + i), alpha));
      svfloat64_t ri = svmls_n_f64_x(pg, svld1_f64(pg, r + i), svld1_f64(pg, q + i), alpha);
      svst1_f64(pg, r + i, ri);
      svfloat64_t zi = svmul_f64_x(pg, svld1_f64(pg, invd + i), ri);
      ar = svmla_f64_m(pg, ar, ri, zi);
      an = svmla_f64_m(pg, an, svld1_f64(pg, w + i), svabs_f64_x(pg, ri));
    }
    pr[tid] = svaddv_f64(svptrue_b64(), ar);
    pn[tid] = svaddv_f64(svptrue_b64(), an);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);  *nu = sum_parts(pn, nt);
}

static void k2_64_l2(int n, double alpha, double *c, const double *p, double *r, const double *q,
                     const double *invd, const double *w, double *rho, double *nu)
{
  const int vl = (int)svcntd();
  int nt = 1; double pr[MAXTHREADS], pn[MAXTHREADS];
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    int tid = omp_get_thread_num();
    svfloat64_t ar = svdup_f64(0.0), an = svdup_f64(0.0);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svst1_f64(pg, c + i, svmla_n_f64_x(pg, svld1_f64(pg, c + i), svld1_f64(pg, p + i), alpha));
      svfloat64_t ri = svmls_n_f64_x(pg, svld1_f64(pg, r + i), svld1_f64(pg, q + i), alpha);
      svst1_f64(pg, r + i, ri);
      svfloat64_t zi = svmul_f64_x(pg, svld1_f64(pg, invd + i), ri);
      ar = svmla_f64_m(pg, ar, ri, zi);
      an = svmla_f64_m(pg, an, svld1_f64(pg, w + i), svmul_f64_x(pg, ri, ri));
    }
    pr[tid] = svaddv_f64(svptrue_b64(), ar);
    pn[tid] = svaddv_f64(svptrue_b64(), an);
    if (tid == 0) nt = omp_get_num_threads();
  }
  *rho = sum_parts(pr, nt);  *nu = sum_parts(pn, nt);
}

static void k2_64(int n, double alpha, double *c, const double *p, double *r, const double *q,
                  const double *invd, const double *w, double *rho, double *nu)
{
  if (!invd) invd = get_ones64(n);
  if (g_stop_l2) k2_64_l2(n, alpha, c, p, r, q, invd, w, rho, nu);
  else           k2_64_l1(n, alpha, c, p, r, q, invd, w, rho, nu);
}

static void k3_64(int n, double beta, const double *r, const double *invd, double *p)
{
  const int vl = (int)svcntd();
  if (!invd) invd = get_ones64(n);
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i += vl) {
      svbool_t pg = svwhilelt_b64_s32(i, hi);
      svfloat64_t zi = svmul_f64_x(pg, svld1_f64(pg, invd + i), svld1_f64(pg, r + i));
      svst1_f64(pg, p + i, svmla_n_f64_x(pg, zi, svld1_f64(pg, p + i), beta));
    }
  }
}

const kern64 kern64_sve = {
  "sve2", spmv64, dot64, mul64, xpby64_entry, axpy64, norm1w64, copy_zero64, k0_64, k2_64, k3_64
};
