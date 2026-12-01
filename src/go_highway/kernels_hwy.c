// kernels_hwy.cc -- Vector kernels of CG with Google Highway ("hwy" backend).
//
// Same operations and names as the reference kernels in kernels.c, with the
// suffix _hwy, callable from C.  Written after the Ginkgo OMP kernels
// step_1_hwy, step_2_hwy and compute_conj_dot_hwy:
//
//   axpy  y = y + alpha*x   MulAdd(x, alpha, y)    (step_2: x += tmp*p, r -= tmp*q)
//   aypx  y = x + alpha*y   MulAdd(y, alpha, x)    (step_1: p = z + tmp*p)
//   dot   x'*y              per-thread vector accumulator, ReduceSum,
//                           OpenMP reduction, tail in one thread (conj_dot)
//   nrm2  sqrt(x'*x)        as Ginkgo; if the sum of squares overflows or
//                           underflows, the scaled reference nrm2 is used
//
// Element-wise kernels use ScalableTag<T, kLmul2> (two registers per group, as
// step_1/step_2); dot products use ScalableTag<T> (as conj_dot).  Full vector
// chunks are distributed with #pragma omp for schedule(static); the last
// partial chunk is done by one thread with scalar code.
//
// p32 variants: FP64 arithmetic, p stored in FP32 (PromoteTo / DemoteNearest).
// s32 variants: FP32 storage, FP64 arithmetic, result rounded to FP32 once.
// vmul_s32 multiplies in FP32: the product of two floats is exact in FP64,
// so rounding it to FP32 gives the same value.
//
// Vector constants such as Set(d, alpha) are created inside the parallel
// region: gcc 13 crashes (internal compiler error) when a vector variable is
// shared into an OpenMP region on RVV.
//
// FP64 -> FP32 narrowing uses DemoteNearest below, not hn::DemoteTo: on RVV,
// Highway before 1.2 implements DemoteTo(float, double) with vfncvt.rod
// (round to odd), which is not the round-to-nearest of a C cast.
//
// BF16 variants (p16: FP32 arithmetic, p in BF16; bf16: every vector in BF16,
// FP32 arithmetic; p16d: FP64 arithmetic, p in BF16) convert with the
// integer helpers of bf16_hwy.h, so the BF16 values are those of
// single_to_bf16.m with every Highway version.  The product of two BF16
// numbers is exact in FP32, so vmul_bf16 equals the reference.
#include <cfloat>
#include <cmath>
#include <cstdint>

#include <hwy/highway.h>

#include "cg_tests.h"
#include "bf16_hwy.h"

namespace hn = hwy::HWY_NAMESPACE;
namespace bh = cg_bf16_hwy;

// Register groups of two (LMUL = 2) on RVV, as ScalableTag<T, 1> in the Ginkgo
// kernels.  Other targets have no register grouping, so there the same code
// uses one vector (ScalableTag<T, 1> does not exist outside RVV).
constexpr int kLmul2 = (HWY_TARGET == HWY_RVV) ? 1 : 0;

namespace {

// FP64 -> FP32 with round to nearest even, as (float) in C.  On RVV the
// vector types are the native ones, so the intrinsic can be called directly
// (d = ScalableTag<double, kLmul2>: f64m2 -> f32m1).  The tail-undisturbed
// form with a separate merge vector puts the result in registers of its own,
// as in kernels_rvv.c.
template <class DF, class V>
HWY_INLINE hn::VFromD<DF> DemoteNearest(DF df, V v)
{
#if HWY_TARGET == HWY_RVV
  return __riscv_vfncvt_f_f_w_f32m1_tu(hn::Zero(df), v, hn::Lanes(df));
#else
  return hn::DemoteTo(df, v);
#endif
}

// Element-wise kernel: f(i, d) for each full chunk, tail(k) for the rest
template <class D, class Chunk, class Tail>
inline void elementwise(int n, Chunk chunk, Tail tail)
{
#pragma omp parallel
  {
    const D   d;
    const int LANES = static_cast<int>(hn::Lanes(d));
    const int nfull = n - n % LANES;

#pragma omp for schedule(static)
    for (int i = 0; i < nfull; i += LANES) chunk(d, i);

#pragma omp single nowait
    for (int k = nfull; k < n; k++) tail(k);
  }
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------- FP64 --

void copy_hwy(int n, const double *x, double *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) { hn::StoreU(hn::LoadU(d, x + i), d, y + i); },
    [&](int k) { y[k] = x[k]; });
}

void axpy_hwy(int n, double alpha, const double *x, double *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
    },
    [&](int k) { y[k] += alpha * x[k]; });
}

void aypx_hwy(int n, double alpha, const double *x, double *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      hn::StoreU(hn::MulAdd(hn::LoadU(d, y + i), va, hn::LoadU(d, x + i)), d, y + i);
    },
    [&](int k) { y[k] = x[k] + alpha * y[k]; });
}

double dot_hwy(int n, const double *x, const double *y)
{
  double res = 0.0;
#pragma omp parallel reduction(+:res)
  {
    const hn::ScalableTag<double> d;
    const int LANES    = static_cast<int>(hn::Lanes(d));
    const int n_chunks = n / LANES;
    auto vres = hn::Zero(d);                         // per-thread accumulator

#pragma omp for schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const int i = c * LANES;
      vres = hn::MulAdd(hn::LoadU(d, x + i), hn::LoadU(d, y + i), vres);
    }
    res += hn::ReduceSum(d, vres);

#pragma omp single
    for (int k = n_chunks * LANES; k < n; k++) res += x[k] * y[k];
  }
  return res;
}

double nrm2_hwy(int n, const double *x)
{
  const double ss = dot_hwy(n, x, x);
  if (ss >= DBL_MIN / DBL_EPSILON && ss <= DBL_MAX) return std::sqrt(ss);
  return nrm2_ref(n, x);                             // zero, tiny, huge, Inf or NaN
}

void vmul_hwy(int n, const double *x, const double *y, double *z)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) { hn::StoreU(hn::Mul(hn::LoadU(d, x + i), hn::LoadU(d, y + i)), d, z + i); },
    [&](int k) { z[k] = x[k] * y[k]; });
}

// ---------------------------------------------------------------- FP32 --

void copy_fp32_hwy(int n, const float *x, float *y)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) { hn::StoreU(hn::LoadU(d, x + i), d, y + i); },
    [&](int k) { y[k] = x[k]; });
}

void axpy_fp32_hwy(int n, float alpha, const float *x, float *y)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
    },
    [&](int k) { y[k] += alpha * x[k]; });
}

void aypx_fp32_hwy(int n, float alpha, const float *x, float *y)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      hn::StoreU(hn::MulAdd(hn::LoadU(d, y + i), va, hn::LoadU(d, x + i)), d, y + i);
    },
    [&](int k) { y[k] = x[k] + alpha * y[k]; });
}

float dot_fp32_hwy(int n, const float *x, const float *y)
{
  float res = 0.0f;
#pragma omp parallel reduction(+:res)
  {
    const hn::ScalableTag<float> d;
    const int LANES    = static_cast<int>(hn::Lanes(d));
    const int n_chunks = n / LANES;
    auto vres = hn::Zero(d);

#pragma omp for schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const int i = c * LANES;
      vres = hn::MulAdd(hn::LoadU(d, x + i), hn::LoadU(d, y + i), vres);
    }
    res += hn::ReduceSum(d, vres);

#pragma omp single
    for (int k = n_chunks * LANES; k < n; k++) res += x[k] * y[k];
  }
  return res;
}

float nrm2_fp32_hwy(int n, const float *x)
{
  const float ss = dot_fp32_hwy(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return std::sqrt(ss);
  return nrm2_fp32_ref(n, x);
}

void vmul_fp32_hwy(int n, const float *x, const float *y, float *z)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) { hn::StoreU(hn::Mul(hn::LoadU(d, x + i), hn::LoadU(d, y + i)), d, z + i); },
    [&](int k) { z[k] = x[k] * y[k]; });
}

// ------------------------------------------- p32: FP64, p stored in FP32 --

// y = y + alpha*x, x in FP32
void axpy_p32_hwy(int n, double alpha, const float *x, double *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      const auto va = hn::Set(d, alpha);
      const auto vx = hn::PromoteTo(d, hn::LoadU(df, x + i));
      hn::StoreU(hn::MulAdd(vx, va, hn::LoadU(d, y + i)), d, y + i);
    },
    [&](int k) { y[k] += alpha * static_cast<double>(x[k]); });
}

// y = single(x + alpha*y), y in FP32, computed in FP64
void aypx_p32_hwy(int n, double alpha, const double *x, float *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      const auto va = hn::Set(d, alpha);
      const auto vy = hn::PromoteTo(d, hn::LoadU(df, y + i));
      hn::StoreU(DemoteNearest(df, hn::MulAdd(vy, va, hn::LoadU(d, x + i))), df, y + i);
    },
    [&](int k) { y[k] = static_cast<float>(x[k] + alpha * static_cast<double>(y[k])); });
}

// x'*y, x in FP32, sum in FP64
double dot_p32_hwy(int n, const float *x, const double *y)
{
  double res = 0.0;
#pragma omp parallel reduction(+:res)
  {
    const hn::ScalableTag<double>         d;
    const hn::Rebind<float, decltype(d)>  df;
    const int LANES    = static_cast<int>(hn::Lanes(d));
    const int n_chunks = n / LANES;
    auto vres = hn::Zero(d);

#pragma omp for schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const int i = c * LANES;
      vres = hn::MulAdd(hn::PromoteTo(d, hn::LoadU(df, x + i)), hn::LoadU(d, y + i), vres);
    }
    res += hn::ReduceSum(d, vres);

#pragma omp single
    for (int k = n_chunks * LANES; k < n; k++) res += static_cast<double>(x[k]) * y[k];
  }
  return res;
}

// ------------------------- s32: FP32 storage, FP64 arithmetic, FP32 result --

void axpy_s32_hwy(int n, float alpha, const float *x, float *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      const auto va = hn::Set(d, static_cast<double>(alpha));
      const auto vx = hn::PromoteTo(d, hn::LoadU(df, x + i));
      const auto vy = hn::PromoteTo(d, hn::LoadU(df, y + i));
      hn::StoreU(DemoteNearest(df, hn::MulAdd(vx, va, vy)), df, y + i);
    },
    [&](int k) {
      y[k] = static_cast<float>(static_cast<double>(y[k]) +
                                static_cast<double>(alpha) * static_cast<double>(x[k]));
    });
}

void aypx_s32_hwy(int n, float alpha, const float *x, float *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      const auto va = hn::Set(d, static_cast<double>(alpha));
      const auto vx = hn::PromoteTo(d, hn::LoadU(df, x + i));
      const auto vy = hn::PromoteTo(d, hn::LoadU(df, y + i));
      hn::StoreU(DemoteNearest(df, hn::MulAdd(vy, va, vx)), df, y + i);
    },
    [&](int k) {
      y[k] = static_cast<float>(static_cast<double>(x[k]) +
                                static_cast<double>(alpha) * static_cast<double>(y[k]));
    });
}

// x'*y with FP32 data, sum in FP64 (not rounded)
static double dot_s32_fp64_hwy(int n, const float *x, const float *y)
{
  double res = 0.0;
#pragma omp parallel reduction(+:res)
  {
    const hn::ScalableTag<double>         d;
    const hn::Rebind<float, decltype(d)>  df;
    const int LANES    = static_cast<int>(hn::Lanes(d));
    const int n_chunks = n / LANES;
    auto vres = hn::Zero(d);

#pragma omp for schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const int i = c * LANES;
      vres = hn::MulAdd(hn::PromoteTo(d, hn::LoadU(df, x + i)),
                        hn::PromoteTo(d, hn::LoadU(df, y + i)), vres);
    }
    res += hn::ReduceSum(d, vres);

#pragma omp single
    for (int k = n_chunks * LANES; k < n; k++)
      res += static_cast<double>(x[k]) * static_cast<double>(y[k]);
  }
  return res;
}

float dot_s32_hwy(int n, const float *x, const float *y)
{
  return static_cast<float>(dot_s32_fp64_hwy(n, x, y));
}

// squares of floats cannot overflow or underflow in FP64: no fallback needed
float nrm2_s32_hwy(int n, const float *x)
{
  return static_cast<float>(std::sqrt(dot_s32_fp64_hwy(n, x, x)));
}

void vmul_s32_hwy(int n, const float *x, const float *y, float *z)
{
  vmul_fp32_hwy(n, x, y, z);                         // same result, see the header
}

// --------------------------------------------------------- Conversions --

void to_single_hwy(int n, const double *x, float *x32)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      hn::StoreU(DemoteNearest(df, hn::LoadU(d, x + i)), df, x32 + i);
    },
    [&](int k) { x32[k] = static_cast<float>(x[k]); });
}

void to_double_hwy(int n, const float *x32, double *x)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      hn::StoreU(hn::PromoteTo(d, hn::LoadU(df, x32 + i)), d, x + i);
    },
    [&](int k) { x[k] = static_cast<double>(x32[k]); });
}

// ------------------------------------------- p16: FP32, p stored in BF16 --

// x16 = single_to_bf16(x)
void to_bf16_hwy(int n, const float *x, uint16_t *x16)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) { bh::StoreBF16(d, hn::LoadU(d, x + i), x16 + i); },
    [&](int k) { x16[k] = float_to_bf16(x[k]); });
}

// y = y + alpha*x, x in BF16
void axpy_p16_hwy(int n, float alpha, const uint16_t *x, float *y)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      hn::StoreU(hn::MulAdd(bh::LoadBF16(d, x + i), va, hn::LoadU(d, y + i)), d, y + i);
    },
    [&](int k) { y[k] = y[k] + alpha * bf16_to_float(x[k]); });
}

// y = single_to_bf16(x + alpha*y), y in BF16, computed in FP32
void aypx_p16_hwy(int n, float alpha, const float *x, uint16_t *y)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      bh::StoreBF16(d, hn::MulAdd(bh::LoadBF16(d, y + i), va, hn::LoadU(d, x + i)), y + i);
    },
    [&](int k) { y[k] = float_to_bf16(x[k] + alpha * bf16_to_float(y[k])); });
}

// x'*y, x in BF16, sum in FP32
float dot_p16_hwy(int n, const uint16_t *x, const float *y)
{
  float res = 0.0f;
#pragma omp parallel reduction(+:res)
  {
    const hn::ScalableTag<float> d;
    const int LANES    = static_cast<int>(hn::Lanes(d));
    const int n_chunks = n / LANES;
    auto vres = hn::Zero(d);

#pragma omp for schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const int i = c * LANES;
      vres = hn::MulAdd(bh::LoadBF16(d, x + i), hn::LoadU(d, y + i), vres);
    }
    res += hn::ReduceSum(d, vres);

#pragma omp single
    for (int k = n_chunks * LANES; k < n; k++) res += bf16_to_float(x[k]) * y[k];
  }
  return res;
}

// ------------------------ bf16: every vector in BF16, FP32 arithmetic -----

// y = x (bit patterns)
void copy_bf16_hwy(int n, const uint16_t *x, uint16_t *y)
{
  elementwise<hn::ScalableTag<uint16_t, kLmul2>>(n,
    [&](auto d, int i) { hn::StoreU(hn::LoadU(d, x + i), d, y + i); },
    [&](int k) { y[k] = x[k]; });
}

// y = bf16(y + alpha*x)
void axpy_bf16_hwy(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      bh::StoreBF16(d, hn::MulAdd(bh::LoadBF16(d, x + i), va, bh::LoadBF16(d, y + i)), y + i);
    },
    [&](int k) { y[k] = float_to_bf16(bf16_to_float(y[k]) + alpha * bf16_to_float(x[k])); });
}

// y = bf16(x + alpha*y)
void aypx_bf16_hwy(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) {
      const auto va = hn::Set(d, alpha);
      bh::StoreBF16(d, hn::MulAdd(bh::LoadBF16(d, y + i), va, bh::LoadBF16(d, x + i)), y + i);
    },
    [&](int k) { y[k] = float_to_bf16(bf16_to_float(x[k]) + alpha * bf16_to_float(y[k])); });
}

// x'*y, sum in FP32 (each product is exact in FP32)
float dot_bf16_hwy(int n, const uint16_t *x, const uint16_t *y)
{
  float res = 0.0f;
#pragma omp parallel reduction(+:res)
  {
    const hn::ScalableTag<float> d;
    const int LANES    = static_cast<int>(hn::Lanes(d));
    const int n_chunks = n / LANES;
    auto vres = hn::Zero(d);

#pragma omp for schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const int i = c * LANES;
      vres = hn::MulAdd(bh::LoadBF16(d, x + i), bh::LoadBF16(d, y + i), vres);
    }
    res += hn::ReduceSum(d, vres);

#pragma omp single
    for (int k = n_chunks * LANES; k < n; k++) res += bf16_to_float(x[k]) * bf16_to_float(y[k]);
  }
  return res;
}

float nrm2_bf16_hwy(int n, const uint16_t *x)
{
  const float ss = dot_bf16_hwy(n, x, x);
  if (ss >= FLT_MIN / FLT_EPSILON && ss <= FLT_MAX) return std::sqrt(ss);
  return nrm2_bf16_ref(n, x);                        // zero, tiny, huge, Inf or NaN
}

// z = bf16(x.*y)
void vmul_bf16_hwy(int n, const uint16_t *x, const uint16_t *y, uint16_t *z)
{
  elementwise<hn::ScalableTag<float, kLmul2>>(n,
    [&](auto d, int i) { bh::StoreBF16(d, hn::Mul(bh::LoadBF16(d, x + i), bh::LoadBF16(d, y + i)), z + i); },
    [&](int k) { z[k] = float_to_bf16(bf16_to_float(x[k]) * bf16_to_float(y[k])); });
}

// --------------------------- p16d: FP64 arithmetic, p stored in BF16 -----

// x16 = double_to_bf16(x): round_to_bf16, then exact conversions
void to_bf16d_hwy(int n, const double *x, uint16_t *x16)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      bh::StoreBF16(df, DemoteNearest(df, bh::RoundToBF16(d, hn::LoadU(d, x + i))), x16 + i);
    },
    [&](int k) { x16[k] = double_to_bf16(x[k]); });
}

// y = y + alpha*x, x in BF16
void axpy_p16d_hwy(int n, double alpha, const uint16_t *x, double *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      const auto va = hn::Set(d, alpha);
      const auto vx = hn::PromoteTo(d, bh::LoadBF16(df, x + i));
      hn::StoreU(hn::MulAdd(vx, va, hn::LoadU(d, y + i)), d, y + i);
    },
    [&](int k) { y[k] = y[k] + alpha * static_cast<double>(bf16_to_float(x[k])); });
}

// y = double_to_bf16(x + alpha*y), y in BF16, computed in FP64
void aypx_p16d_hwy(int n, double alpha, const double *x, uint16_t *y)
{
  elementwise<hn::ScalableTag<double, kLmul2>>(n,
    [&](auto d, int i) {
      const hn::Rebind<float, decltype(d)> df;
      const auto va = hn::Set(d, alpha);
      const auto vy = hn::PromoteTo(d, bh::LoadBF16(df, y + i));
      const auto r  = hn::MulAdd(vy, va, hn::LoadU(d, x + i));
      bh::StoreBF16(df, DemoteNearest(df, bh::RoundToBF16(d, r)), y + i);
    },
    [&](int k) { y[k] = double_to_bf16(x[k] + alpha * static_cast<double>(bf16_to_float(y[k]))); });
}

// x'*y, x in BF16, sum in FP64
double dot_p16d_hwy(int n, const uint16_t *x, const double *y)
{
  double res = 0.0;
#pragma omp parallel reduction(+:res)
  {
    const hn::ScalableTag<double>         d;
    const hn::Rebind<float, decltype(d)>  df;
    const int LANES    = static_cast<int>(hn::Lanes(d));
    const int n_chunks = n / LANES;
    auto vres = hn::Zero(d);

#pragma omp for schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const int i = c * LANES;
      vres = hn::MulAdd(hn::PromoteTo(d, bh::LoadBF16(df, x + i)), hn::LoadU(d, y + i), vres);
    }
    res += hn::ReduceSum(d, vres);

#pragma omp single
    for (int k = n_chunks * LANES; k < n; k++) res += static_cast<double>(bf16_to_float(x[k])) * y[k];
  }
  return res;
}

}  // extern "C"
