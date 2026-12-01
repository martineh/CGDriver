#if defined(__riscv_vector)   /* RVV backend: only when compiling for RISC-V V */
/*
 * spmv_rvv.c -- SpMV kernels with RVV 1.0 intrinsics ("rvv" backend).
 *
 * C port of classical_spmv_rvv from the Ginkgo OMP kernels, one function
 * per type combination (Ginkgo's lambda is the identity here: y = A*x):
 *
 *   spmv_rvv       FP64 matrix, operand, accumulation and result (e64m2)
 *   spmv_fp32_rvv  FP32 matrix, operand, accumulation and result (e32m2)
 *   spmv_p32_rvv   FP64 matrix, FP32 operand (CG-FP64-p32's p), FP64
 *                  accumulation and result: the FP64 kernel with the gather
 *                  of the mixed one, then a widening convert (vfwcvt)
 *   spmv_s32_rvv   FP32 matrix and operand, FP64 accumulation with a
 *                  widening FMA (vfwmacc), result rounded to FP32.  This is
 *                  the "mixed" kernel that was commented out in the Ginkgo
 *                  code: there it had the same template types (float, float,
 *                  float) as the FP32 kernel; here it is CG-S32-A64's SpMV.
 *
 *   spmv_p16d_rvv  FP64 matrix, BF16 operand (CG-FP64-p16's p) gathered as
 *                  16-bit elements and widened to FP64 (exact), FP64
 *                  accumulation and result
 *   spmv_p16_rvv   FP32 matrix, BF16 operand (CG-FP32-p16's p), FP32
 *                  accumulation and result: the gathered 16-bit x is
 *                  widened to FP32 (exact) with vzext + a 16-bit shift
 *   spmv_bf16_rvv  BF16 matrix and operand (cg_bf16), FP32 accumulation
 *                  (each product is exact), result rounded to BF16
 *   spmv_adaptive_rvv  A1*x + A2*x + A3*x with A1 in FP64, A2 in FP32, A3
 *                  in BF16 (CG-adaptive), FP64 operand and accumulation:
 *                  the three parts go into one FP64 accumulator, A2 and A3
 *                  widened with vfwcvt (exact)
 *
 * The BF16 operand is gathered 16 bits per element (vluxei32 with SEW =
 * 16), so it needs no padding in this backend.
 *
 * Each row is processed in strips of vl elements: load values, load column
 * indices, turn them into byte offsets, gather x, and accumulate with an
 * FMA into a vector that keeps its tail lanes (_tu); one unordered
 * reduction (vfredusum) per row gives the result.
 *
 * Like the original, these kernels run on one thread.  Byte offsets are
 * 32-bit, so x may have up to 2^29 (FP64) or 2^30 (FP32) entries.
 */
#include <riscv_vector.h>
#include <stdint.h>

#include "cg_tests.h"
#define RVV_BARRIER() __asm__ volatile ("" ::: "vl", "vtype")   /* gcc 13.2: re-set vtype */

void spmv_rvv(int m, const int *rows, const int *cols, const double *values,
              const double *x, double *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e64m2();

  for (int row = 0; row < m; ++row) {
    const int32_t  nnz_row = rows[row + 1] - rows[row];
    const uint32_t base    = (uint32_t) rows[row];

    if (nnz_row == 0) { y[row] = 0.0; continue; }

    vfloat64m2_t vprod = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    size_t gvl;
    for (int32_t colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e64m2((size_t) (nnz_row - colid));

      vfloat64m2_t va  = __riscv_vle64_v_f64m2(&values[base + colid], gvl);
      vuint32m1_t  idx = __riscv_vle32_v_u32m1((const uint32_t *) &cols[base + colid], gvl);
      idx = __riscv_vsll_vx_u32m1(idx, 3, gvl);                /* x is double: *8 */
      vfloat64m2_t vx  = __riscv_vluxei32_v_f64m2(x, idx, gvl);

      vprod = __riscv_vfmacc_vv_f64m2_tu(vprod, va, vx, gvl);
    }

    vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red  = __riscv_vfredusum_vs_f64m2_f64m1(vprod, zero, vlmax);
    y[row] = __riscv_vfmv_f_s_f64m1_f64(red);
  }
}

void spmv_fp32_rvv(int m, const int *rows, const int *cols, const float *values,
                   const float *x, float *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e32m2();

  for (int row = 0; row < m; ++row) {
    const int32_t  nnz_row = rows[row + 1] - rows[row];
    const uint32_t base    = (uint32_t) rows[row];

    if (nnz_row == 0) { y[row] = 0.0f; continue; }

    vfloat32m2_t vprod = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    size_t gvl;
    for (int32_t colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e32m2((size_t) (nnz_row - colid));

      vfloat32m2_t va  = __riscv_vle32_v_f32m2(&values[base + colid], gvl);
      vuint32m2_t  idx = __riscv_vle32_v_u32m2((const uint32_t *) &cols[base + colid], gvl);
      idx = __riscv_vsll_vx_u32m2(idx, 2, gvl);                /* x is float: *4 */
      vfloat32m2_t vx  = __riscv_vluxei32_v_f32m2(x, idx, gvl);

      vprod = __riscv_vfmacc_vv_f32m2_tu(vprod, va, vx, gvl);
    }

    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red  = __riscv_vfredusum_vs_f32m2_f32m1(vprod, zero, vlmax);
    y[row] = __riscv_vfmv_f_s_f32m1_f32(red);
  }
}

void spmv_p32_rvv(int m, const int *rows, const int *cols, const double *values,
                  const float *x, double *y)
{
  /* f64m2 values and accumulator, f32m1 gathered x: same SEW/LMUL ratio,
   * hence the same vl */
  const size_t vlmax = __riscv_vsetvlmax_e64m2();

  for (int row = 0; row < m; ++row) {
    const int32_t  nnz_row = rows[row + 1] - rows[row];
    const uint32_t base    = (uint32_t) rows[row];

    if (nnz_row == 0) { y[row] = 0.0; continue; }

    vfloat64m2_t vprod = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    size_t gvl;
    for (int32_t colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e64m2((size_t) (nnz_row - colid));

      vfloat64m2_t va  = __riscv_vle64_v_f64m2(&values[base + colid], gvl);
      vuint32m1_t  idx = __riscv_vle32_v_u32m1((const uint32_t *) &cols[base + colid], gvl);
      RVV_BARRIER();
      idx = __riscv_vsll_vx_u32m1(idx, 2, gvl);                /* x is float: *4 */
      vfloat32m1_t vx32 = __riscv_vluxei32_v_f32m1(x, idx, gvl);
      vfloat64m2_t vx   = __riscv_vfwcvt_f_f_v_f64m2(vx32, gvl);  /* exact */

      vprod = __riscv_vfmacc_vv_f64m2_tu(vprod, va, vx, gvl);
    }

    vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red  = __riscv_vfredusum_vs_f64m2_f64m1(vprod, zero, vlmax);
    y[row] = __riscv_vfmv_f_s_f64m1_f64(red);
  }
}

void spmv_s32_rvv(int m, const int *rows, const int *cols, const float *values,
                  const float *x, float *y)
{
  /* vl is set with SEW=32/LMUL=1; the f64m2 accumulator has the same
   * SEW/LMUL ratio, hence the same VLMAX and the same vl */
  const size_t vlmax = __riscv_vsetvlmax_e32m1();

  for (int row = 0; row < m; ++row) {
    const int32_t  nnz_row = rows[row + 1] - rows[row];
    const uint32_t base    = (uint32_t) rows[row];

    if (nnz_row == 0) { y[row] = 0.0f; continue; }

    vfloat64m2_t vprod = __riscv_vfmv_v_f_f64m2(0.0, vlmax);  /* FP64 accumulator */

    size_t gvl;
    for (int32_t colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e32m1((size_t) (nnz_row - colid));

      vfloat32m1_t va  = __riscv_vle32_v_f32m1(&values[base + colid], gvl);
      vuint32m1_t  idx = __riscv_vle32_v_u32m1((const uint32_t *) &cols[base + colid], gvl);
      idx = __riscv_vsll_vx_u32m1(idx, 2, gvl);
      vfloat32m1_t vx  = __riscv_vluxei32_v_f32m1(x, idx, gvl);

      /* widening FMA: FP32 operands, product and sum in FP64 */
      vprod = __riscv_vfwmacc_vv_f64m2_tu(vprod, va, vx, gvl);
    }

    vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red  = __riscv_vfredusum_vs_f64m2_f64m1(vprod, zero, vlmax);
    y[row] = (float) __riscv_vfmv_f_s_f64m1_f64(red);
  }
}

/* vl BF16 patterns (u16m1) -> vl floats (f32m2), exact.  The barriers make
 * gcc 13.2 set e32,m2 again after a 16-bit load or gather (see kernels_rvv.c). */
static inline vfloat32m2_t bf16_to_f32m2(vuint16m1_t h, size_t vl)
{
  RVV_BARRIER();
  vuint32m2_t  w = __riscv_vzext_vf2_u32m2(h, vl);
  vfloat32m2_t f = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsll_vx_u32m2(w, 16, vl));
  RVV_BARRIER();
  return f;
}

void spmv_p16_rvv(int m, const int *rows, const int *cols, const float *values,
                  const uint16_t *x, float *y)
{
  /* f32m2 values and accumulator, u32m2 indices, u16m1 gathered x: the
   * same SEW/LMUL ratio, hence the same vl */
  const size_t vlmax = __riscv_vsetvlmax_e32m2();

  for (int row = 0; row < m; ++row) {
    const int32_t  nnz_row = rows[row + 1] - rows[row];
    const uint32_t base    = (uint32_t) rows[row];

    if (nnz_row == 0) { y[row] = 0.0f; continue; }

    vfloat32m2_t vprod = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    size_t gvl;
    for (int32_t colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e32m2((size_t) (nnz_row - colid));

      vfloat32m2_t va  = __riscv_vle32_v_f32m2(&values[base + colid], gvl);
      vuint32m2_t  idx = __riscv_vle32_v_u32m2((const uint32_t *) &cols[base + colid], gvl);
      idx = __riscv_vsll_vx_u32m2(idx, 1, gvl);                /* x is BF16: *2 */
      RVV_BARRIER();                                           /* gather with SEW = 16 */
      vuint16m1_t  h   = __riscv_vluxei32_v_u16m1(x, idx, gvl);
      RVV_BARRIER();
      vfloat32m2_t vx  = bf16_to_f32m2(h, gvl);

      vprod = __riscv_vfmacc_vv_f32m2_tu(vprod, va, vx, gvl);
    }

    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red  = __riscv_vfredusum_vs_f32m2_f32m1(vprod, zero, vlmax);
    y[row] = __riscv_vfmv_f_s_f32m1_f32(red);
  }
}

void spmv_bf16_rvv(int m, const int *rows, const int *cols, const uint16_t *values,
                   const uint16_t *x, uint16_t *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e32m2();

  for (int row = 0; row < m; ++row) {
    const int32_t  nnz_row = rows[row + 1] - rows[row];
    const uint32_t base    = (uint32_t) rows[row];

    if (nnz_row == 0) { y[row] = 0; continue; }               /* BF16 +0 */

    vfloat32m2_t vprod = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    size_t gvl;
    for (int32_t colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e32m2((size_t) (nnz_row - colid));

      vfloat32m2_t va  = bf16_to_f32m2(__riscv_vle16_v_u16m1(&values[base + colid], gvl), gvl);
      vuint32m2_t  idx = __riscv_vle32_v_u32m2((const uint32_t *) &cols[base + colid], gvl);
      idx = __riscv_vsll_vx_u32m2(idx, 1, gvl);                /* x is BF16: *2 */
      RVV_BARRIER();                                           /* gather with SEW = 16 */
      vuint16m1_t  h   = __riscv_vluxei32_v_u16m1(x, idx, gvl);
      RVV_BARRIER();
      vfloat32m2_t vx  = bf16_to_f32m2(h, gvl);

      vprod = __riscv_vfmacc_vv_f32m2_tu(vprod, va, vx, gvl);
    }

    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red  = __riscv_vfredusum_vs_f32m2_f32m1(vprod, zero, vlmax);
    y[row] = float_to_bf16(__riscv_vfmv_f_s_f32m1_f32(red));
  }
}

void spmv_adaptive_rvv(const adaptive_t *S, const double *x, double *y)
{
  /* f64m2 accumulator; u32m1 indices, f32m1 (A2) and u16mf2 (A3) values have
   * the same SEW/LMUL ratio, hence the same vl */
  const size_t vlmax = __riscv_vsetvlmax_e64m2();

  for (int row = 0; row < S->m; ++row) {
    vfloat64m2_t vprod = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    size_t       gvl;
    int32_t      nnz_row, colid;
    uint32_t     base;

    /* A1: FP64 values */
    nnz_row = S->rows1[row + 1] - S->rows1[row];  base = (uint32_t) S->rows1[row];
    for (colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e64m2((size_t) (nnz_row - colid));
      vfloat64m2_t va  = __riscv_vle64_v_f64m2(&S->values1[base + colid], gvl);
      vuint32m1_t  idx = __riscv_vle32_v_u32m1((const uint32_t *) &S->cols1[base + colid], gvl);
      RVV_BARRIER();
      idx = __riscv_vsll_vx_u32m1(idx, 3, gvl);                /* x is double: *8 */
      vfloat64m2_t vx  = __riscv_vluxei32_v_f64m2(x, idx, gvl);
      vprod = __riscv_vfmacc_vv_f64m2_tu(vprod, va, vx, gvl);
    }

    /* A2: FP32 values, widened (exact) */
    nnz_row = S->rows2[row + 1] - S->rows2[row];  base = (uint32_t) S->rows2[row];
    for (colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e64m2((size_t) (nnz_row - colid));
      vfloat32m1_t v32 = __riscv_vle32_v_f32m1(&S->values2[base + colid], gvl);
      vuint32m1_t  idx = __riscv_vle32_v_u32m1((const uint32_t *) &S->cols2[base + colid], gvl);
      RVV_BARRIER();
      idx = __riscv_vsll_vx_u32m1(idx, 3, gvl);
      vfloat64m2_t va  = __riscv_vfwcvt_f_f_v_f64m2(v32, gvl);
      vfloat64m2_t vx  = __riscv_vluxei32_v_f64m2(x, idx, gvl);
      vprod = __riscv_vfmacc_vv_f64m2_tu(vprod, va, vx, gvl);
    }

    /* A3: BF16 values, widened to FP32 and then to FP64 (exact) */
    nnz_row = S->rows3[row + 1] - S->rows3[row];  base = (uint32_t) S->rows3[row];
    for (colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e64m2((size_t) (nnz_row - colid));
      vuint16mf2_t h   = __riscv_vle16_v_u16mf2(&S->values3[base + colid], gvl);
      vuint32m1_t  idx = __riscv_vle32_v_u32m1((const uint32_t *) &S->cols3[base + colid], gvl);
      RVV_BARRIER();
      idx = __riscv_vsll_vx_u32m1(idx, 3, gvl);
      vuint32m1_t  w   = __riscv_vsll_vx_u32m1(__riscv_vzext_vf2_u32m1(h, gvl), 16, gvl);
      vfloat64m2_t va  = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vreinterpret_v_u32m1_f32m1(w), gvl);
      vfloat64m2_t vx  = __riscv_vluxei32_v_f64m2(x, idx, gvl);
      vprod = __riscv_vfmacc_vv_f64m2_tu(vprod, va, vx, gvl);
    }

    vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red  = __riscv_vfredusum_vs_f64m2_f64m1(vprod, zero, vlmax);
    y[row] = __riscv_vfmv_f_s_f64m1_f64(red);
  }
}

void spmv_p16d_rvv(int m, const int *rows, const int *cols, const double *values,
                   const uint16_t *x, double *y)
{
  /* f64m2 values and accumulator, u32m1 indices, u16mf2 gathered x: the
   * same SEW/LMUL ratio, hence the same vl */
  const size_t vlmax = __riscv_vsetvlmax_e64m2();

  for (int row = 0; row < m; ++row) {
    const int32_t  nnz_row = rows[row + 1] - rows[row];
    const uint32_t base    = (uint32_t) rows[row];

    if (nnz_row == 0) { y[row] = 0.0; continue; }

    vfloat64m2_t vprod = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    size_t gvl;
    for (int32_t colid = 0; colid < nnz_row; colid += (int32_t) gvl) {
      gvl = __riscv_vsetvl_e64m2((size_t) (nnz_row - colid));

      vfloat64m2_t va  = __riscv_vle64_v_f64m2(&values[base + colid], gvl);
      vuint32m1_t  idx = __riscv_vle32_v_u32m1((const uint32_t *) &cols[base + colid], gvl);
      RVV_BARRIER();                                           /* 32-bit index shift */
      idx = __riscv_vsll_vx_u32m1(idx, 1, gvl);                /* x is BF16: *2 */
      RVV_BARRIER();                                           /* gather with SEW = 16 */
      vuint16mf2_t h   = __riscv_vluxei32_v_u16mf2(x, idx, gvl);
      RVV_BARRIER();                                           /* widen with SEW = 32 */
      vuint32m1_t  w   = __riscv_vsll_vx_u32m1(__riscv_vzext_vf2_u32m1(h, gvl), 16, gvl);
      vfloat64m2_t vx  = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vreinterpret_v_u32m1_f32m1(w), gvl);

      vprod = __riscv_vfmacc_vv_f64m2_tu(vprod, va, vx, gvl);
    }

    vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red  = __riscv_vfredusum_vs_f64m2_f64m1(vprod, zero, vlmax);
    y[row] = __riscv_vfmv_f_s_f64m1_f64(red);
  }
}
#endif
