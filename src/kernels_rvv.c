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
 * p16d variants (FP64 arithmetic, p stored in BF16: u16mf2 with vl set for
 * e64m2, FP64 -> BF16 is round_to_bf16 on the 64-bit pattern followed by
 * exact conversions), p16 variants (FP32 arithmetic, the operand p stored in
 * BF16) and bf16 variants (every vector in BF16, FP32 arithmetic): RVV 1.0
 * has no BF16
 * instructions (Zvfbfmin/Zvfbfwma are extensions that the BPI-F3 and gcc 13
 * do not offer), so the conversions are integer operations, as in
 * single_to_bf16.m / bf16_to_single.m.  BF16 data uses u16m1 with vl set
 * for e32m2 (same SEW/LMUL ratio):
 *   BF16 -> FP32  vzext.vf2 to 32 bits, then a 16-bit left shift (exact)
 *   FP32 -> BF16  add 0x7FFF plus the lowest kept bit, then the narrowing
 *                 shift vnsrl.wx 16 (round to nearest, ties to even)
 * The product of two BF16 numbers is exact in FP32, so in vmul_bf16 and
 * dot_bf16 only the sums and the final rounding to BF16 can differ.
 *
 * These kernels use FMA, and dot/nrm2 add in a different order than the
 * reference, so results differ from it in the last bits.
 *
 * gcc 13.2 (the compiler of Bianbu on the BPI-F3) has a bug in the pass that
 * places vsetvli: in a loop whose vl comes from vsetvl_e64m2, it can drop the
 * switch to e32,m1 before FP32-width instructions (vfwcvt, vfncvt, vsll, an
 * FP32 gather), which then run with SEW = 64 and raise an illegal
 * instruction.  RVV_BARRIER() (an empty asm that clobbers vl and vtype) at
 * those points makes gcc set the vector type again.  gcc 13.3 and 14 do not
 * need it; it costs one vsetvli per strip.
 */
#include <float.h>
#include <math.h>
#include <riscv_vector.h>

#include "cg_tests.h"
#define RVV_BARRIER() __asm__ volatile ("" ::: "vl", "vtype")   /* gcc 13.2: re-set vtype */

/* FP64 -> FP32 (f64m2 -> f32m1, round to nearest).  The tail-undisturbed
 * form with a separate merge vector puts the result in registers of its own
 * (one vmv1r.v per strip).  RVV 1.0 would also allow the result to overlap
 * the low half of the source; this form was kept because it is the one
 * tested on the BPI-F3. */
static inline vfloat32m1_t narrow_f64m2(vfloat32m1_t merge, vfloat64m2_t v, size_t vl)
{
  return __riscv_vfncvt_f_f_w_f32m1_tu(merge, v, vl);
}

#define NARROW_MERGE() __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvlmax_e32m1())

/* ---- BF16 <-> FP32 ------------------------------------------------------ */

/* vl BF16 patterns -> vl floats (exact).  The barriers make gcc 13.2 set
 * e32,m2 again after the 16-bit load and before the FP32 work that follows
 * (without them it ran vzext, vsll and the next vfmacc with SEW = 16). */
static inline vfloat32m2_t bf16_to_f32m2(vuint16m1_t h, size_t vl)
{
  RVV_BARRIER();                          /* vzext, vsll run with SEW = 32 */
  vuint32m2_t  w = __riscv_vzext_vf2_u32m2(h, vl);
  vfloat32m2_t f = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsll_vx_u32m2(w, 16, vl));
  RVV_BARRIER();                          /* the caller's FP32 work: SEW = 32 */
  return f;
}

/* vl floats -> vl BF16 patterns, round to nearest, ties to even */
static inline vuint16m1_t f32m2_to_bf16(vfloat32m2_t v, size_t vl)
{
  RVV_BARRIER();
  vuint32m2_t u   = __riscv_vreinterpret_v_f32m2_u32m2(v);
  vuint32m2_t lsb = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(u, 16, vl), 1, vl);
  u = __riscv_vadd_vv_u32m2(__riscv_vadd_vx_u32m2(u, 0x7FFF, vl), lsb, vl);
  RVV_BARRIER();                          /* vnsrl runs with SEW = 16 */
  vuint16m1_t h = __riscv_vnsrl_wx_u16m1(u, 16, vl);
  RVV_BARRIER();
  return h;
}

/* vl BF16 patterns (u16mf2) -> vl doubles (f64m2), exact; vl set for e64m2 */
static inline vfloat64m2_t bf16_to_f64m2(vuint16mf2_t h, size_t vl)
{
  RVV_BARRIER();                          /* vzext, vsll, vfwcvt run with SEW = 32 */
  vuint32m1_t  w = __riscv_vsll_vx_u32m1(__riscv_vzext_vf2_u32m1(h, vl), 16, vl);
  vfloat64m2_t d = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vreinterpret_v_u32m1_f32m1(w), vl);
  RVV_BARRIER();
  return d;
}

/* vl doubles -> vl BF16 patterns (u16mf2), rounded once as double_to_bf16.m:
 * round_to_bf16 on the 64-bit pattern, then FP64 -> FP32 (exact for these
 * values) and FP32 -> BF16 (exact, or rounded like the reference otherwise) */
static inline vuint16mf2_t f64m2_to_bf16(vfloat64m2_t v, size_t vl)
{
  vuint64m2_t u   = __riscv_vreinterpret_v_f64m2_u64m2(v);
  vuint64m2_t lsb = __riscv_vand_vx_u64m2(__riscv_vsrl_vx_u64m2(u, 45, vl), 1, vl);
  u = __riscv_vadd_vv_u64m2(__riscv_vadd_vx_u64m2(u, (UINT64_C(1) << 44) - 1, vl), lsb, vl);
  u = __riscv_vand_vx_u64m2(u, ~((UINT64_C(1) << 45) - 1), vl);
  RVV_BARRIER();                          /* vfncvt and the 32-bit ops run with SEW = 32 */
  vfloat32m1_t f  = narrow_f64m2(NARROW_MERGE(), __riscv_vreinterpret_v_u64m2_f64m2(u), vl);
  vuint32m1_t  w  = __riscv_vreinterpret_v_f32m1_u32m1(f);
  vuint32m1_t  l2 = __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(w, 16, vl), 1, vl);
  w = __riscv_vadd_vv_u32m1(__riscv_vadd_vx_u32m1(w, 0x7FFF, vl), l2, vl);
  RVV_BARRIER();                          /* vnsrl runs with SEW = 16 */
  vuint16mf2_t h = __riscv_vnsrl_wx_u16mf2(w, 16, vl);
  RVV_BARRIER();
  return h;
}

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
  const vfloat32m1_t merge = NARROW_MERGE();
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    vfloat32m1_t vy32 = __riscv_vle32_v_f32m1(y + i, vl);
    RVV_BARRIER();
    vfloat64m2_t vy = __riscv_vfwcvt_f_f_v_f64m2(vy32, vl);
    vy = __riscv_vfmadd_vf_f64m2(vy, alpha, vx, vl);           /* alpha*vy + vx */
    RVV_BARRIER();
    __riscv_vse32_v_f32m1(y + i, narrow_f64m2(merge, vy, vl), vl);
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
  const vfloat32m1_t merge = NARROW_MERGE();
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m1((size_t) (n - i));
    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vfloat64m2_t vy = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(y + i, vl), vl);
    vy = __riscv_vfwmacc_vf_f64m2(vy, alpha, vx, vl);          /* y + alpha*x in FP64 */
    __riscv_vse32_v_f32m1(y + i, narrow_f64m2(merge, vy, vl), vl);
  }
}

void aypx_s32_rvv(int n, float alpha, const float *x, float *y)
{
  const vfloat32m1_t merge = NARROW_MERGE();
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m1((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vfwcvt_f_f_v_f64m2(__riscv_vle32_v_f32m1(x + i, vl), vl);
    vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
    vx = __riscv_vfwmacc_vf_f64m2(vx, alpha, vy, vl);          /* x + alpha*y in FP64 */
    __riscv_vse32_v_f32m1(y + i, narrow_f64m2(merge, vx, vl), vl);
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
  const vfloat32m1_t merge = NARROW_MERGE();
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    RVV_BARRIER();
    __riscv_vse32_v_f32m1(x32 + i, narrow_f64m2(merge, vx, vl), vl);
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

/* ------------------------------------------ p16: FP32, p stored in BF16 -- */

/* x16 = single_to_bf16(x) */
void to_bf16_rvv(int n, const float *x, uint16_t *x16)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(x + i, vl);
    __riscv_vse16_v_u16m1(x16 + i, f32m2_to_bf16(vx, vl), vl);
  }
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16_rvv(int n, float alpha, const uint16_t *x, float *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = bf16_to_f32m2(__riscv_vle16_v_u16m1(x + i, vl), vl);
    vfloat32m2_t vy = __riscv_vle32_v_f32m2(y + i, vl);
    vy = __riscv_vfmacc_vf_f32m2(vy, alpha, vx, vl);           /* vy + alpha*vx */
    __riscv_vse32_v_f32m2(y + i, vy, vl);
  }
}

/* y = single_to_bf16(x + alpha*y), y in BF16, computed in FP32 */
void aypx_p16_rvv(int n, float alpha, const float *x, uint16_t *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(x + i, vl);
    vfloat32m2_t vy = bf16_to_f32m2(__riscv_vle16_v_u16m1(y + i, vl), vl);
    vy = __riscv_vfmadd_vf_f32m2(vy, alpha, vx, vl);           /* alpha*vy + vx */
    __riscv_vse16_v_u16m1(y + i, f32m2_to_bf16(vy, vl), vl);
  }
}

/* x'*y, x in BF16, sum in FP32 */
float dot_p16_rvv(int n, const uint16_t *x, const float *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e32m2();
  vfloat32m2_t acc   = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
  size_t vl;

  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = bf16_to_f32m2(__riscv_vle16_v_u16m1(x + i, vl), vl);
    vfloat32m2_t vy = __riscv_vle32_v_f32m2(y + i, vl);
    acc = __riscv_vfmacc_vv_f32m2_tu(acc, vx, vy, vl);
  }
  vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, zero, vlmax));
}

/* ------------------------ bf16: every vector in BF16, FP32 arithmetic -- */

/* y = x (bit patterns) */
void copy_bf16_rvv(int n, const uint16_t *x, uint16_t *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e16m2((size_t) (n - i));
    __riscv_vse16_v_u16m2(y + i, __riscv_vle16_v_u16m2(x + i, vl), vl);
  }
}

/* y = bf16(y + alpha*x) */
void axpy_bf16_rvv(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = bf16_to_f32m2(__riscv_vle16_v_u16m1(x + i, vl), vl);
    vfloat32m2_t vy = bf16_to_f32m2(__riscv_vle16_v_u16m1(y + i, vl), vl);
    vy = __riscv_vfmacc_vf_f32m2(vy, alpha, vx, vl);           /* vy + alpha*vx */
    __riscv_vse16_v_u16m1(y + i, f32m2_to_bf16(vy, vl), vl);
  }
}

/* y = bf16(x + alpha*y) */
void aypx_bf16_rvv(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = bf16_to_f32m2(__riscv_vle16_v_u16m1(x + i, vl), vl);
    vfloat32m2_t vy = bf16_to_f32m2(__riscv_vle16_v_u16m1(y + i, vl), vl);
    vy = __riscv_vfmadd_vf_f32m2(vy, alpha, vx, vl);           /* alpha*vy + vx */
    __riscv_vse16_v_u16m1(y + i, f32m2_to_bf16(vy, vl), vl);
  }
}

/* x'*y, sum in FP32 (each product is exact in FP32) */
float dot_bf16_rvv(int n, const uint16_t *x, const uint16_t *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e32m2();
  vfloat32m2_t acc   = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
  size_t vl;

  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = bf16_to_f32m2(__riscv_vle16_v_u16m1(x + i, vl), vl);
    vfloat32m2_t vy = bf16_to_f32m2(__riscv_vle16_v_u16m1(y + i, vl), vl);
    acc = __riscv_vfmacc_vv_f32m2_tu(acc, vx, vy, vl);
  }
  vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, zero, vlmax));
}

float nrm2_bf16_rvv(int n, const uint16_t *x)
{
  float ss = dot_bf16_rvv(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_bf16_ref(n, x);             /* zero, tiny, huge, Inf or NaN */
}

/* z = bf16(x.*y): the product is exact in FP32, so z equals the reference */
void vmul_bf16_rvv(int n, const uint16_t *x, const uint16_t *y, uint16_t *z)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e32m2((size_t) (n - i));
    vfloat32m2_t vx = bf16_to_f32m2(__riscv_vle16_v_u16m1(x + i, vl), vl);
    vfloat32m2_t vy = bf16_to_f32m2(__riscv_vle16_v_u16m1(y + i, vl), vl);
    __riscv_vse16_v_u16m1(z + i, f32m2_to_bf16(__riscv_vfmul_vv_f32m2(vx, vy, vl), vl), vl);
  }
}

/* --------------------------- p16d: FP64 arithmetic, p stored in BF16 -- */

/* x16 = double_to_bf16(x) */
void to_bf16d_rvv(int n, const double *x, uint16_t *x16)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    __riscv_vse16_v_u16mf2(x16 + i, f64m2_to_bf16(vx, vl), vl);
  }
}

/* y = y + alpha*x, x in BF16 */
void axpy_p16d_rvv(int n, double alpha, const uint16_t *x, double *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = bf16_to_f64m2(__riscv_vle16_v_u16mf2(x + i, vl), vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    vy = __riscv_vfmacc_vf_f64m2(vy, alpha, vx, vl);           /* vy + alpha*vx */
    __riscv_vse64_v_f64m2(y + i, vy, vl);
  }
}

/* y = double_to_bf16(x + alpha*y), y in BF16, computed in FP64 */
void aypx_p16d_rvv(int n, double alpha, const double *x, uint16_t *y)
{
  size_t vl;
  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = __riscv_vle64_v_f64m2(x + i, vl);
    vfloat64m2_t vy = bf16_to_f64m2(__riscv_vle16_v_u16mf2(y + i, vl), vl);
    vy = __riscv_vfmadd_vf_f64m2(vy, alpha, vx, vl);           /* alpha*vy + vx */
    __riscv_vse16_v_u16mf2(y + i, f64m2_to_bf16(vy, vl), vl);
  }
}

/* x'*y, x in BF16, in FP64 */
double dot_p16d_rvv(int n, const uint16_t *x, const double *y)
{
  const size_t vlmax = __riscv_vsetvlmax_e64m2();
  vfloat64m2_t acc   = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  size_t vl;

  for (int i = 0; i < n; i += (int) vl) {
    vl = __riscv_vsetvl_e64m2((size_t) (n - i));
    vfloat64m2_t vx = bf16_to_f64m2(__riscv_vle16_v_u16mf2(x + i, vl), vl);
    vfloat64m2_t vy = __riscv_vle64_v_f64m2(y + i, vl);
    acc = __riscv_vfmacc_vv_f64m2_tu(acc, vx, vy, vl);
  }
  vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m2_f64m1(acc, zero, vlmax));
}
#endif
