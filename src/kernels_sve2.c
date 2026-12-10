#if defined(__ARM_FEATURE_SVE2)
/* kernels_sve2.c -- CG kernels using Arm SVE ACLE intrinsics.
 * Vector-length agnostic; VL=512 gives 8 FP64 or 16 FP32 lanes.
 * Explicit FMA, single-threaded, predicated tails, one final dot reduction.
 * Mixed precision uses FP64 arithmetic and a single narrowing on output.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <arm_sve.h>
#include "cg_tests.h"

/* FCVT between FP32 and FP64 uses the even FP32 lanes.
 * ZIP1 expands contiguous floats into even lanes; UZP1 packs them back.
 * pg32 selects at most svcntd() contiguous floats, including the tail.
 */
static inline svbool_t mixed_pg32(int64_t i, int64_t n)
{
  const int64_t count = n - i;
  const int64_t step = (int64_t) svcntd();
  return svwhilelt_b32((int64_t) 0, count < step ? count : step);
}

static inline svfloat64_t load_widen(svbool_t pg64, svbool_t pg32,
                                     const float *x)
{
  svfloat32_t v = svld1_f32(pg32, x);
  return svcvt_f64_f32_x(pg64, svzip1_f32(v, v));
}

static inline void store_narrow(svbool_t pg64, svbool_t pg32,
                                float *y, svfloat64_t v)
{
  svfloat32_t w = svcvt_f32_f64_x(pg64, v);
  svst1_f32(pg32, y, svuzp1_f32(w, w));
}

/* ---- FP64 ---- */

void copy_sve2(int n, const double *x, double *y)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b64(i, (int64_t) n);
    svst1_f64(pg, y + i, svld1_f64(pg, x + i));
  }
}

void axpy_sve2(int n, double alpha, const double *x, double *y)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b64(i, (int64_t) n);
    svfloat64_t vx = svld1_f64(pg, x + i);
    svfloat64_t vy = svld1_f64(pg, y + i);
    svst1_f64(pg, y + i, svmla_n_f64_x(pg, vy, vx, alpha));
  }
}

void aypx_sve2(int n, double alpha, const double *x, double *y)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b64(i, (int64_t) n);
    svfloat64_t vx = svld1_f64(pg, x + i);
    svfloat64_t vy = svld1_f64(pg, y + i);
    svst1_f64(pg, y + i, svmla_n_f64_x(pg, vx, vy, alpha));
  }
}

void vmul_sve2(int n, const double *x, const double *y, double *z)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b64(i, (int64_t) n);
    svfloat64_t vx = svld1_f64(pg, x + i);
    svfloat64_t vy = svld1_f64(pg, y + i);
    svst1_f64(pg, z + i, svmul_f64_x(pg, vx, vy));
  }
}

double dot_sve2(int n, const double *x, const double *y)
{
  const int64_t step = (int64_t) svcntd();
  svfloat64_t acc = svdup_n_f64(0.0);
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b64(i, (int64_t) n);
    svfloat64_t vx = svld1_f64(pg, x + i);
    svfloat64_t vy = svld1_f64(pg, y + i);
    acc = svmla_f64_m(pg, acc, vx, vy);
  }
  return svaddv_f64(svptrue_b64(), acc);
}

double nrm2_sve2(int n, const double *x)
{
  double ss = dot_sve2(n, x, x);
  if (ss >= DBL_MIN / DBL_EPSILON && ss <= DBL_MAX) return sqrt(ss);
  return nrm2_ref(n, x);
}

/* ---- FP32 ---- */

void copy_fp32_sve2(int n, const float *x, float *y)
{
  const int64_t step = (int64_t) svcntw();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b32(i, (int64_t) n);
    svst1_f32(pg, y + i, svld1_f32(pg, x + i));
  }
}

void axpy_fp32_sve2(int n, float alpha, const float *x, float *y)
{
  const int64_t step = (int64_t) svcntw();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b32(i, (int64_t) n);
    svfloat32_t vx = svld1_f32(pg, x + i);
    svfloat32_t vy = svld1_f32(pg, y + i);
    svst1_f32(pg, y + i, svmla_n_f32_x(pg, vy, vx, alpha));
  }
}

void aypx_fp32_sve2(int n, float alpha, const float *x, float *y)
{
  const int64_t step = (int64_t) svcntw();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b32(i, (int64_t) n);
    svfloat32_t vx = svld1_f32(pg, x + i);
    svfloat32_t vy = svld1_f32(pg, y + i);
    svst1_f32(pg, y + i, svmla_n_f32_x(pg, vx, vy, alpha));
  }
}

void vmul_fp32_sve2(int n, const float *x, const float *y, float *z)
{
  const int64_t step = (int64_t) svcntw();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b32(i, (int64_t) n);
    svfloat32_t vx = svld1_f32(pg, x + i);
    svfloat32_t vy = svld1_f32(pg, y + i);
    svst1_f32(pg, z + i, svmul_f32_x(pg, vx, vy));
  }
}

float dot_fp32_sve2(int n, const float *x, const float *y)
{
  const int64_t step = (int64_t) svcntw();
  svfloat32_t acc = svdup_n_f32(0.0f);
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg = svwhilelt_b32(i, (int64_t) n);
    svfloat32_t vx = svld1_f32(pg, x + i);
    svfloat32_t vy = svld1_f32(pg, y + i);
    acc = svmla_f32_m(pg, acc, vx, vy);
  }
  return svaddv_f32(svptrue_b32(), acc);
}

float nrm2_fp32_sve2(int n, const float *x)
{
  float ss = dot_fp32_sve2(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return sqrtf(ss);
  return nrm2_fp32_ref(n, x);
}

/* ---- p32: FP64 arithmetic, p stored in FP32 ---- */

void axpy_p32_sve2(int n, double alpha, const float *x, double *y)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svfloat64_t vx = load_widen(pg64, pg32, x + i);
    svfloat64_t vy = svld1_f64(pg64, y + i);
    svst1_f64(pg64, y + i, svmla_n_f64_x(pg64, vy, vx, alpha));
  }
}

void aypx_p32_sve2(int n, double alpha, const double *x, float *y)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svfloat64_t vx = svld1_f64(pg64, x + i);
    svfloat64_t vy = load_widen(pg64, pg32, y + i);
    store_narrow(pg64, pg32, y + i, svmla_n_f64_x(pg64, vx, vy, alpha));
  }
}

double dot_p32_sve2(int n, const float *x, const double *y)
{
  const int64_t step = (int64_t) svcntd();
  svfloat64_t acc = svdup_n_f64(0.0);
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svfloat64_t vx = load_widen(pg64, pg32, x + i);
    svfloat64_t vy = svld1_f64(pg64, y + i);
    acc = svmla_f64_m(pg64, acc, vx, vy);
  }
  return svaddv_f64(svptrue_b64(), acc);
}

/* ---- s32: FP32 storage, FP64 arithmetic ---- */

void axpy_s32_sve2(int n, float alpha, const float *x, float *y)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svfloat64_t vx = load_widen(pg64, pg32, x + i);
    svfloat64_t vy = load_widen(pg64, pg32, y + i);
    store_narrow(pg64, pg32, y + i, svmla_n_f64_x(pg64, vy, vx, (double) alpha));
  }
}

void aypx_s32_sve2(int n, float alpha, const float *x, float *y)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svfloat64_t vx = load_widen(pg64, pg32, x + i);
    svfloat64_t vy = load_widen(pg64, pg32, y + i);
    store_narrow(pg64, pg32, y + i, svmla_n_f64_x(pg64, vx, vy, (double) alpha));
  }
}

static double dot_s32_fp64_sve2(int n, const float *x, const float *y)
{
  const int64_t step = (int64_t) svcntd();
  svfloat64_t acc = svdup_n_f64(0.0);
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svfloat64_t vx = load_widen(pg64, pg32, x + i);
    svfloat64_t vy = load_widen(pg64, pg32, y + i);
    acc = svmla_f64_m(pg64, acc, vx, vy);
  }
  return svaddv_f64(svptrue_b64(), acc);
}

float dot_s32_sve2(int n, const float *x, const float *y)
{
  return (float) dot_s32_fp64_sve2(n, x, y);
}

float nrm2_s32_sve2(int n, const float *x)
{
  return (float) sqrt(dot_s32_fp64_sve2(n, x, x));
}

void vmul_s32_sve2(int n, const float *x, const float *y, float *z)
{
  vmul_fp32_sve2(n, x, y, z);
}

/* ---- Conversions ---- */

void to_single_sve2(int n, const double *x, float *x32)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svfloat64_t vx = svld1_f64(pg64, x + i);
    store_narrow(pg64, pg32, x32 + i, vx);
  }
}

void to_double_sve2(int n, const float *x32, double *x)
{
  const int64_t step = (int64_t) svcntd();
  for (int64_t i = 0; i < n; i += step) {
    svbool_t pg64 = svwhilelt_b64(i, (int64_t) n);
    svbool_t pg32 = mixed_pg32(i, n);
    svst1_f64(pg64, x + i, load_widen(pg64, pg32, x32 + i));
  }
}

#endif /* __ARM_FEATURE_SVE2 */

