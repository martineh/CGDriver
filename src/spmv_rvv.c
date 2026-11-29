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
#endif
