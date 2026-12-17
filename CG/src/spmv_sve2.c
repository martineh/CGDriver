#if defined(__ARM_FEATURE_SVE2)
/*
 * spmv_sve2.c -- Single-threaded CSR SpMV using Arm SVE/SVE2 ACLE.
 * Vector-length agnostic: VL=512 gives 8 FP64 or 16 FP32 lanes.
 * Predicated gathers use element indices, not byte offsets.
 * One horizontal reduction per nonempty row; merging FMA preserves tails.
 */
#include <arm_sve.h>
#include <stdint.h>
#include "cg_tests.h"

void spmv_sve2(int m, const int *rows, const int *cols, const double *values,
               const double *x, double *y)
{
  const int64_t step = (int64_t) svcntd();
  const svbool_t all = svptrue_b64();
  for (int row = 0; row < m; ++row) {
    const int64_t begin = rows[row], end = rows[row + 1];
    if (begin == end) { y[row] = 0.0; continue; }
    svfloat64_t acc = svdup_n_f64(0.0);
    for (int64_t j = begin; j < end; j += step) {
      svbool_t pg = svwhilelt_b64(j, end);
      svfloat64_t va = svld1_f64(pg, values + j);
      svint64_t idx = svld1sw_s64(pg, cols + j);
      svfloat64_t vx = svld1_gather_s64index_f64(pg, x, idx);
      acc = svmla_f64_m(pg, acc, va, vx);
    }
    y[row] = svaddv_f64(all, acc);
  }
}

void spmv_fp32_sve2(int m, const int *rows, const int *cols, const float *values,
                    const float *x, float *y)
{
  const int64_t step = (int64_t) svcntw();
  const svbool_t all = svptrue_b32();
  for (int row = 0; row < m; ++row) {
    const int64_t begin = rows[row], end = rows[row + 1];
    if (begin == end) { y[row] = 0.0f; continue; }
    svfloat32_t acc = svdup_n_f32(0.0f);
    for (int64_t j = begin; j < end; j += step) {
      svbool_t pg = svwhilelt_b32(j, end);
      svfloat32_t va = svld1_f32(pg, values + j);
      svint32_t idx = svld1_s32(pg, cols + j);
      svfloat32_t vx = svld1_gather_s32index_f32(pg, x, idx);
      acc = svmla_f32_m(pg, acc, va, vx);
    }
    y[row] = svaddv_f32(all, acc);
  }
}

/* Mixed precision: gather contiguous FP32 lanes, then ZIP1 to place
 * the first svcntd() elements in even lanes for exact widening.
 * The b32 predicate must be capped at svcntd(), not svcntw().
 */
static inline svbool_t spmv_mixed_pg32(int64_t remaining, int64_t step)
{
  return svwhilelt_b32((int64_t) 0, remaining < step ? remaining : step);
}

static inline svfloat64_t spmv_widen_packed(svbool_t pg, svfloat32_t v)
{
  return svcvt_f64_f32_x(pg, svzip1_f32(v, v));
}

//Spmv original based on Google Highway
void spmv_p32_sve2_original_based_on_hwy(int m, const int *rows, const int *cols, const double *values,
                   const float *x, double *y)
{
  const int64_t step = (int64_t) svcntd();
  const svbool_t all = svptrue_b64();
  for (int row = 0; row < m; ++row) {
    const int64_t begin = rows[row], end = rows[row + 1];
    if (begin == end) { y[row] = 0.0; continue; }
    svfloat64_t acc = svdup_n_f64(0.0);
    for (int64_t j = begin; j < end; j += step) {
      svbool_t pg64 = svwhilelt_b64(j, end);
      svbool_t pg32 = spmv_mixed_pg32(end - j, step);
      svfloat64_t va = svld1_f64(pg64, values + j);
      svint32_t idx = svld1_s32(pg32, cols + j);
      svfloat32_t vx32 = svld1_gather_s32index_f32(pg32, x, idx);
      svfloat64_t vx = spmv_widen_packed(pg64, vx32);
      acc = svmla_f64_m(pg64, acc, va, vx);
    }
    y[row] = svaddv_f64(all, acc);
  }
}

void spmv_p32_sve2(int m, const int *rows, const int *cols, const double *values,
                  const float *x, double *y)
{
  // Los índices son >= 0, así que zero-extend (uw) es equivalente a sign-extend.
  // x se trata como uint32_t para usar el gather de 32 bits con contenedor de 64 bits.
  const uint32_t *xu = reinterpret_cast<const uint32_t *>(x);

#pragma omp parallel
  {
    const svbool_t  pt = svptrue_b64();
    const int64_t   VL = static_cast<int64_t>(svcntd());   // 8 con 512 bits

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int64_t   start = rows[i];
      const int64_t   n     = rows[i + 1] - start;
      const double   *v     = values + start;
      const uint32_t *c     = reinterpret_cast<const uint32_t *>(cols + start);

      svfloat64_t acc0 = svdup_f64(0.0);
      svfloat64_t acc1 = svdup_f64(0.0);
      int64_t     j    = 0;

      // Bucle principal: 2 vectores (16 elementos) por iteración, 2 acumuladores
      // independientes para ocultar la latencia del FMA.
      for (; j + 2 * VL <= n; j += 2 * VL) {
        const svfloat64_t a0 = svld1_f64(pt, v + j);
        const svfloat64_t a1 = svld1_f64(pt, v + j + VL);

        // Carga ensanchadora: 8 x int32 -> 8 x u64 en una sola instrucción
        const svuint64_t i0 = svld1uw_u64(pt, c + j);
        const svuint64_t i1 = svld1uw_u64(pt, c + j + VL);

        // Gather de 8 floats (en contenedores de 64 bits)
        const svuint64_t g0 = svld1uw_gather_u64index_u64(pt, xu, i0);
        const svuint64_t g1 = svld1uw_gather_u64index_u64(pt, xu, i1);

        // float -> double (exacto), toma el word bajo de cada contenedor de 64 bits
        const svfloat64_t b0 = svcvt_f64_f32_x(pt, svreinterpret_f32_u64(g0));
        const svfloat64_t b1 = svcvt_f64_f32_x(pt, svreinterpret_f32_u64(g1));

        acc0 = svmla_f64_x(pt, acc0, a0, b0);
        acc1 = svmla_f64_x(pt, acc1, a1, b1);
      }

      // Cola: sin bucle escalar, con predicación (máx. 2 iteraciones).
      // Las cargas/gathers con lanes inactivos no acceden a memoria ni fallan.
      for (; j < n; j += VL) {
        const svbool_t    pg = svwhilelt_b64(j, n);
        const svfloat64_t a  = svld1_f64(pg, v + j);
        const svuint64_t  ix = svld1uw_u64(pg, c + j);
        const svuint64_t  g  = svld1uw_gather_u64index_u64(pg, xu, ix);
        const svfloat64_t b  = svcvt_f64_f32_x(pg, svreinterpret_f32_u64(g));
        acc0 = svmla_f64_m(pg, acc0, a, b);   // _m: los lanes inactivos conservan acc
      }

      y[i] = svaddv_f64(pt, svadd_f64_x(pt, acc0, acc1));
    }
  }
}


/*
void spmv_s32_sve2(int m, const int *rows, const int *cols, const float *values,
                   const float *x, float *y)
{
  const int64_t step = (int64_t) svcntd();
  const svbool_t all = svptrue_b64();
  for (int row = 0; row < m; ++row) {
    const int64_t begin = rows[row], end = rows[row + 1];
    if (begin == end) { y[row] = 0.0f; continue; }
    svfloat64_t acc = svdup_n_f64(0.0);
    for (int64_t j = begin; j < end; j += step) {
      svbool_t pg64 = svwhilelt_b64(j, end);
      svbool_t pg32 = spmv_mixed_pg32(end - j, step);
      svfloat32_t va32 = svld1_f32(pg32, values + j);
      svint32_t idx = svld1_s32(pg32, cols + j);
      svfloat32_t vx32 = svld1_gather_s32index_f32(pg32, x, idx);
      svfloat64_t va = spmv_widen_packed(pg64, va32);
      svfloat64_t vx = spmv_widen_packed(pg64, vx32);
      acc = svmla_f64_m(pg64, acc, va, vx);
    }
    y[row] = (float) svaddv_f64(all, acc);
  }
}
*/


#ifndef PF_DIST
#define PF_DIST 128
#endif

#ifdef __cplusplus
extern "C"   /* quítalo si el resto del proyecto espera enlace C++ */
#endif
void spmv_s32_sve2(int m,
                   const int   *__restrict rows,
                   const int   *__restrict cols,
                   const float *__restrict values,
                   const float *__restrict x,
                   float       *__restrict y)
{
  const int64_t   vl  = (int64_t) svcntd();          /* 8 con VL=512 */
  const svbool_t  all = svptrue_b64();
  const uint32_t *vb  = (const uint32_t *) values;
  const uint32_t *cb  = (const uint32_t *) cols;     /* cols >= 0 */
  const uint32_t *xb  = (const uint32_t *) x;

#define LDI(pg, o) svld1uw_u64((pg), cb + (o))
#define LDV(pg, o) svreinterpret_f32_u64(svld1uw_u64((pg), vb + (o)))
#define GX(pg, i)  svreinterpret_f32_u64(svld1uw_gather_u64index_u64((pg), xb, (i)))
#define FMA(acc, a, xv) \
  svmla_f64_x(all, (acc), svcvt_f64_f32_x(all, (a)), svcvt_f64_f32_x(all, (xv)))

  int64_t begin = rows[0];
  for (int row = 0; row < m; ++row) {
    const int64_t end = rows[row + 1];
    int64_t j = begin;
    begin = end;

    if (j == end) { y[row] = 0.0f; continue; }

    svfloat64_t acc0 = svdup_n_f64(0.0), acc1 = acc0, acc2 = acc0, acc3 = acc0;

    for (; j + 4 * vl <= end; j += 4 * vl) {
      __builtin_prefetch(vb + j + PF_DIST, 0, 0);
      __builtin_prefetch(cb + j + PF_DIST, 0, 0);

      svuint64_t i0 = LDI(all, j),          i1 = LDI(all, j +     vl);
      svuint64_t i2 = LDI(all, j + 2 * vl), i3 = LDI(all, j + 3 * vl);

      svfloat32_t x0 = GX(all, i0), x1 = GX(all, i1);
      svfloat32_t x2 = GX(all, i2), x3 = GX(all, i3);

      svfloat32_t a0 = LDV(all, j),          a1 = LDV(all, j +     vl);
      svfloat32_t a2 = LDV(all, j + 2 * vl), a3 = LDV(all, j + 3 * vl);

      acc0 = FMA(acc0, a0, x0);
      acc1 = FMA(acc1, a1, x1);
      acc2 = FMA(acc2, a2, x2);
      acc3 = FMA(acc3, a3, x3);
    }

    for (int t = 0; j < end; j += vl, ++t) {
      svbool_t    pg = svwhilelt_b64(j, end);
      svuint64_t  ix = LDI(pg, j);
      svfloat32_t xv = GX(pg, ix);
      svfloat32_t a  = LDV(pg, j);
      if (t & 1) acc1 = FMA(acc1, a, xv);
      else       acc0 = FMA(acc0, a, xv);
    }

    svfloat64_t acc = svadd_f64_x(all, svadd_f64_x(all, acc0, acc1),
                                       svadd_f64_x(all, acc2, acc3));
    y[row] = (float) svaddv_f64(all, acc);
  }
#undef LDI
#undef LDV
#undef GX
#undef FMA
}

#endif

