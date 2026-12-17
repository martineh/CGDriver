#if defined(__riscv_vector)   /* RVV backend: only when compiling for RISC-V V */
/*
 * kernels_rvv.c -- Vector kernels of CG with RVV 1.0 intrinsics ("rvv" backend).
 *
 * Same operations and names as the reference kernels in kernels.c, with the
 * suffix _rvv.  Written in the style of the RVV SpMV (spmv_rvv.c): strip-
 * mined with vsetvl, LMUL = 2 for FP64 data (f32 data paired with f64 uses
 * LMUL = 1, so both have the same vl), single-threaded like the SpMV.
 *
 *   axpy  y = y + alpha*x    vfmacc.vf   (Ginkgo step_2: x += tmp*p, r -= tmp*q)
 *   aypx  y = x + alpha*y    vfmadd.vf   (Ginkgo step_1: p = z + tmp*p)
 *   dot   x'*y               vfmacc.vv into a vector accumulator (_tu),
 *                            one vfredusum at the end
 *   nrm2  sqrt(x'*x)         as Ginkgo; if the sum of squares overflows or
 *                            underflows, the scaled reference nrm2 is used
 *
 * p32 variants (FP64 arithmetic, the operand p stored in FP32): p is widened
 * with vfwcvt (exact) and narrowed with vfncvt (round to nearest).
 * s32 variants (FP32 storage, FP64 arithmetic): widening FMA vfwmacc
 * (product of two floats exact in FP64), result narrowed to FP32 once.
 * vmul_s32 multiplies in FP32: the product of two floats is exact in FP64,
 * so rounding it to FP32 gives the same value as an FP32 multiply.
 *
 * These kernels use FMA, and dot/nrm2 add in a different order than the
 * reference, so results differ from it in the last bits.
 */
#include <float.h>
#include <math.h>
#include <riscv_vector.h>

#include "cg_tests.h"
#define RVV_BARRIER() __asm__ volatile ("" ::: "vl", "vtype")   /* gcc 13.2: re-set vtype */

/* ---------------------------------------------------------------- FP64 -- */

void copy_rvv(int n, const double *x, double *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    __riscv_vse64_v_f64m2(y + i, __riscv_vle64_v_f64m2(x + i, vl), vl);
  }
}

void axpy_rvv(int n, double alpha, const double *x, double *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    vy = __riscv_vfmacc_vf_f64m2(vy, alpha, vx, vl);           /* vy + alpha*vx */
    __riscv_vse64_v_f64m2(y + i, vy, vl);
  }
}

void aypx_rvv(int n, double alpha, const double *x, double *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    vy = __riscv_vfmadd_vf_f64m2(vy, alpha, vx, vl);           /* alpha*vy + vx */
    __riscv_vse64_v_f64m2(y + i, vy, vl);
  }
}

double dot_rvv(int n, const double *x, const double *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e64m2();
  vfloat64m2_t acc   = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  size_t vl;

  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    acc = __riscv_vfmacc_vv_f64m2_tu(acc, vx, vy, vl);
  }
  vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m2_f64m1(acc, zero, vlmax));
}

double nrm2_rvv(int n, const double *x)
{
  double ss = dot_rvv(n, x, x);
  if (ss >= DBL_MIN / DBL_EPSILON && ss <= DBL_MAX) return sqrt(ss);
  return nrm2_ref(n, x);                  /* zero, tiny, huge, Inf or NaN */
}

void vmul_rvv(int n, const double *x, const double *y, double *z)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    __riscv_vse64_v_f64m2(z + i, __riscv_vfmul_vv_f64m2(vx, vy, vl), vl);
  }
}

/* ---------------------------------------------------------------- FP32 -- */

void copy_fp32_rvv(int n, const float *x, float *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    __riscv_vse32_v_f32m2(y + i, __riscv_vle32_v_f32m2(x + i, vl), vl);
  }
}

void axpy_fp32_rvv(int n, float alpha, const float *x, float *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(x + i, vl);
    vfloat32m2_t vy = __riscv_vle32_v_f32m2(y + i, vl);
    vy = __riscv_vfmacc_vf_f32m2(vy, alpha, vx, vl);
    __riscv_vse32_v_f32m2(y + i, vy, vl);
  }
}

void aypx_fp32_rvv(int n, float alpha, const float *x, float *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(x + i, vl);
    vfloat32m2_t vy = __riscv_vle32_v_f32m2(y + i, vl);
    vy = __riscv_vfmadd_vf_f32m2(vy, alpha, vx, vl);
    __riscv_vse32_v_f32m2(y + i, vy, vl);
  }
}

float dot_fp32_rvv(int n, const float *x, const float *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e32m2();
  vfloat32m2_t acc   = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
  size_t vl;

  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(x + i, vl);
    vfloat32m2_t vy = __riscv_vle32_v_f32m2(y + i, vl);
    acc = __riscv_vfmacc_vv_f32m2_tu(acc, vx, vy, vl);
  }
  vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, zero, vlmax));
}

float nrm2_fp32_rvv(int n, const float *x)
{
  float ss = dot_fp32_rvv(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_fp32_ref(n, x);
}

void vmul_fp32_rvv(int n, const float *x, const float *y, float *z)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(x + i, vl);
    vfloat32m2_t vy = __riscv_vle32_v_f32m2(y + i, vl);
    __riscv_vse32_v_f32m2(z + i, __riscv_vfmul_vv_f32m2(vx, vy, vl), vl);
  }
}

/* ------------------------------------------- p32: FP64, p stored in FP32 -- */

/* y = y + alpha*x, x in FP32 */
void axpy_p32_rvv(int n, double alpha, const float *x, double *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(x + i, vl), vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    vy = __riscv_vfmacc_vf_f64m2(vy, alpha, vx, vl);
    __riscv_vse64_v_f64m2(y + i, vy, vl);
  }
}

/* y = single(x + alpha*y), y in FP32, computed in FP64 */
void aypx_p32_rvv(int n, double alpha, const double *x, float *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    vfloat32m1_t vy32 = __riscv_vle32_v_f32m1(y + i, vl);
    RVV_BARRIER();
    vfloat64m2_t vy = __riscv_vfwcvt_f_f_v_f64m2(vy32, vl);
    vy = __riscv_vfmadd_vf_f64m2(vy, alpha, vx, vl);           /* alpha*vy + vx */
    RVV_BARRIER();
    __riscv_vse32_v_f32m1(y + i, __riscv_vfncvt_f_f_w_f32m1_tu(__riscv_vfmv_v_f_f32m1(0.0f, vl), vy, vl), vl);
  }
}

/* x'*y, x in FP32, sum in FP64 */
double dot_p32_rvv(int n, const float *x, const double *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e64m2();
  vfloat64m2_t acc   = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  size_t vl;

  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(x + i, vl), vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    acc = __riscv_vfmacc_vv_f64m2_tu(acc, vx, vy, vl);
  }
  vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m2_f64m1(acc, zero, vlmax));
}

/* ------------------------- s32: FP32 storage, FP64 arithmetic, FP32 result -- */

void axpy_s32_rvv(int n, float alpha, const float *x, float *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m1((size_t) (n - i));
    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vfloat64m2_t vy = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(y + i, vl), vl);
    vy = __riscv_vfwmacc_vf_f64m2(vy, alpha, vx, vl);          /* y + alpha*x in FP64 */
    __riscv_vse32_v_f32m1(y + i, __riscv_vfncvt_f_f_w_f32m1_tu(__riscv_vfmv_v_f_f32m1(0.0f, vl), vy, vl), vl);
  }
}

void aypx_s32_rvv(int n, float alpha, const float *x, float *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m1((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(x + i, vl), vl);
    vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
    vx = __riscv_vfwmacc_vf_f64m2(vx, alpha, vy, vl);          /* x + alpha*y in FP64 */
    __riscv_vse32_v_f32m1(y + i, __riscv_vfncvt_f_f_w_f32m1_tu(__riscv_vfmv_v_f_f32m1(0.0f, vl), vx, vl), vl);
  }
}

/* x'*y with FP32 data, sum in FP64 (not rounded) */
static double dot_s32_fp64_rvv(int n, const float *x, const float *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e32m1();
  vfloat64m2_t acc   = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  size_t vl;

  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m1((size_t) (n - i));
    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
    acc = __riscv_vfwmacc_vv_f64m2_tu(acc, vx, vy, vl);
  }
  vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m2_f64m1(acc, zero, vlmax));
}

float dot_s32_rvv(int n, const float *x, const float *y)
{
  return (float) dot_s32_fp64_rvv(n, x, y);
}

/* squares of floats cannot overflow or underflow in FP64: no fallback needed */
float nrm2_s32_rvv(int n, const float *x)
{
  return (float) sqrt(dot_s32_fp64_rvv(n, x, x));
}

void vmul_s32_rvv(int n, const float *x, const float *y, float *z)
{
  vmul_fp32_rvv(n, x, y, z);              /* same result, see the header */
}

/* --------------------------------------------------------- Conversions -- */

void to_single_rvv(int n, const double *x, float *x32)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    RVV_BARRIER();
    __riscv_vse32_v_f32m1(x32 + i, __riscv_vfncvt_f_f_w_f32m1_tu(__riscv_vfmv_v_f_f32m1(0.0f, vl), vx, vl), vl);
  }
}

void to_double_rvv(int n, const float *x32, double *x)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x32 + i, vl);
    __riscv_vse64_v_f64m2(x + i, __riscv_vfwcvt_f_f_v_f64m2(vx, vl), vl);
  }
}
#endif
