// spmv_hwy.cc -- SpMV kernels with Google Highway ("hwy" backend).
//
// C++ port of classical_spmv_hwy from the Ginkgo OMP kernels, one function
// per type combination, callable from C (extern "C").  Ginkgo's lambda is the
// identity here: y = A*x.
//
//   spmv_hwy       FP64 matrix, operand, accumulation and result
//                  (ScalableTag<double, kLmul2>: two vector registers per group)
//   spmv_fp32_hwy  FP32 matrix, operand, accumulation and result
//   spmv_p32_hwy   FP64 matrix, FP32 operand (CG-FP64-p32's p) gathered and
//                  promoted to FP64, FP64 accumulation and result: the FP64
//                  kernel with the gather of the mixed one
//   spmv_s32_hwy   FP32 matrix and operand promoted to FP64, FP64
//                  accumulation, result rounded to FP32.  This is the
//                  "mixed" kernel that was commented out in the Ginkgo code
//                  (same template types as the FP32 one there); here it is
//                  CG-S32-A64's SpMV.
//
//   spmv_p16_hwy   FP32 matrix, BF16 operand (CG-FP32-p16's p), FP32
//                  accumulation and result
//   spmv_bf16_hwy  BF16 matrix and operand (cg_bf16), FP32 accumulation
//                  (each product is exact), result rounded to BF16
//   spmv_p16d_hwy  FP64 matrix, BF16 operand (CG-FP64-p16's p) widened to
//                  FP64, FP64 accumulation and result
//   spmv_adaptive_hwy  A1*x + A2*x + A3*x with A1 in FP64, A2 in FP32, A3 in
//                  BF16 (CG-adaptive): the three parts of a row go into one
//                  FP64 accumulator
// The BF16 operand is gathered with bh::GatherBF16 (aligned 32-bit words,
// see bf16_hwy.h) and the BF16 values are widened with integer operations.
//
// Rows are distributed with OpenMP (schedule(static)), as in the original;
// set OMP_NUM_THREADS (make.inc: THREADS) to choose the number of threads.
//
// The loads use LoadU instead of Load.  On RVV both are the same unit-stride
// load; on other targets Load needs vector-aligned addresses, which row
// starts are not.  Static dispatch: the target is fixed by -march.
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

extern "C" {

void spmv_hwy(int m, const int *rows, const int *cols, const double *values,
              const double *x, double *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<double, kLmul2>        d;
    const int                               LANES = static_cast<int>(hn::Lanes(d));
    const hn::Rebind<int32_t, decltype(d)>  di32;
    const hn::Rebind<int64_t, decltype(d)>  di64;

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int start    = rows[i];
      const int elements = rows[i + 1] - start;

      auto prod_v = hn::Zero(d);
      int  j      = 0;
      for (; j < elements - (LANES - 1); j += LANES) {
        const auto av     = hn::LoadU(d, values + start + j);
        const auto v_idx  = hn::LoadU(di32, reinterpret_cast<const int32_t *>(cols + start + j));
        const auto bv     = hn::GatherIndex(d, x, hn::PromoteTo(di64, v_idx));
        prod_v = hn::MulAdd(av, bv, prod_v);
      }

      double result = hn::ReduceSum(d, prod_v);
      for (; j < elements; j++) {
        result += values[start + j] * x[cols[start + j]];
      }
      y[i] = result;
    }
  }
}

void spmv_fp32_hwy(int m, const int *rows, const int *cols, const float *values,
                   const float *x, float *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<float>            d;
    const hn::RebindToSigned<decltype(d)>   di;
    const int                               LANES = static_cast<int>(hn::Lanes(d));

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int start    = rows[i];
      const int elements = rows[i + 1] - start;

      auto prod_v = hn::Zero(d);
      int  j      = 0;
      for (; j + LANES <= elements; j += LANES) {
        const auto av  = hn::LoadU(d, values + start + j);
        const auto idx = hn::LoadU(di, reinterpret_cast<const int32_t *>(cols + start + j));
        const auto bv  = hn::GatherIndex(d, x, idx);
        prod_v = hn::MulAdd(av, bv, prod_v);
      }

      float result = hn::ReduceSum(d, prod_v);
      for (; j < elements; j++) {
        result += values[start + j] * x[cols[start + j]];
      }
      y[i] = result;
    }
  }
}

void spmv_p32_hwy(int m, const int *rows, const int *cols, const double *values,
                  const float *x, double *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<double, kLmul2>        d;     // FP64 values and accumulation
    const int                               LANES = static_cast<int>(hn::Lanes(d));
    const hn::Rebind<float, decltype(d)>    df;    // FP32 operand, same lanes
    const hn::Rebind<int32_t, decltype(d)>  di;    // int32 indices, same lanes

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int start    = rows[i];
      const int elements = rows[i + 1] - start;

      auto prod_v = hn::Zero(d);
      int  j      = 0;
      for (; j < elements - (LANES - 1); j += LANES) {
        const auto av    = hn::LoadU(d, values + start + j);
        const auto v_idx = hn::LoadU(di, reinterpret_cast<const int32_t *>(cols + start + j));
        const auto bv    = hn::PromoteTo(d, hn::GatherIndex(df, x, v_idx));  // exact
        prod_v = hn::MulAdd(av, bv, prod_v);
      }

      double result = hn::ReduceSum(d, prod_v);
      for (; j < elements; j++) {
        result += values[start + j] * static_cast<double>(x[cols[start + j]]);
      }
      y[i] = result;
    }
  }
}

void spmv_s32_hwy(int m, const int *rows, const int *cols, const float *values,
                  const float *x, float *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<double, kLmul2>        d;     // FP64 accumulation
    const int                               LANES = static_cast<int>(hn::Lanes(d));
    const hn::Rebind<float, decltype(d)>    df;    // FP32 data, same lanes
    const hn::Rebind<int32_t, decltype(d)>  di;    // int32 indices, same lanes

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int start    = rows[i];
      const int elements = rows[i + 1] - start;

      auto prod_v = hn::Zero(d);
      int  j      = 0;
      for (; j < elements - (LANES - 1); j += LANES) {
        // load FP32, promote to FP64
        const auto av    = hn::PromoteTo(d, hn::LoadU(df, values + start + j));
        const auto v_idx = hn::LoadU(di, reinterpret_cast<const int32_t *>(cols + start + j));
        const auto bv    = hn::PromoteTo(d, hn::GatherIndex(df, x, v_idx));
        prod_v = hn::MulAdd(av, bv, prod_v);       // FMA in FP64
      }

      double result = hn::ReduceSum(d, prod_v);
      for (; j < elements; j++) {
        result += static_cast<double>(values[start + j]) *
                  static_cast<double>(x[cols[start + j]]);
      }
      y[i] = static_cast<float>(result);           // stored in FP32
    }
  }
}

void spmv_p16_hwy(int m, const int *rows, const int *cols, const float *values,
                  const uint16_t *x, float *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<float>            d;
    const hn::RebindToSigned<decltype(d)>   di;
    const int                               LANES = static_cast<int>(hn::Lanes(d));

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int start    = rows[i];
      const int elements = rows[i + 1] - start;

      auto prod_v = hn::Zero(d);
      int  j      = 0;
      for (; j + LANES <= elements; j += LANES) {
        const auto av  = hn::LoadU(d, values + start + j);
        const auto idx = hn::LoadU(di, reinterpret_cast<const int32_t *>(cols + start + j));
        prod_v = hn::MulAdd(av, bh::GatherBF16(d, x, idx), prod_v);
      }

      float result = hn::ReduceSum(d, prod_v);
      for (; j < elements; j++) {
        result += values[start + j] * bf16_to_float(x[cols[start + j]]);
      }
      y[i] = result;
    }
  }
}

void spmv_bf16_hwy(int m, const int *rows, const int *cols, const uint16_t *values,
                   const uint16_t *x, uint16_t *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<float>            d;
    const hn::RebindToSigned<decltype(d)>   di;
    const int                               LANES = static_cast<int>(hn::Lanes(d));

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int start    = rows[i];
      const int elements = rows[i + 1] - start;

      auto prod_v = hn::Zero(d);
      int  j      = 0;
      for (; j + LANES <= elements; j += LANES) {
        const auto av  = bh::LoadBF16(d, values + start + j);
        const auto idx = hn::LoadU(di, reinterpret_cast<const int32_t *>(cols + start + j));
        prod_v = hn::MulAdd(av, bh::GatherBF16(d, x, idx), prod_v);
      }

      float result = hn::ReduceSum(d, prod_v);
      for (; j < elements; j++) {
        result += bf16_to_float(values[start + j]) * bf16_to_float(x[cols[start + j]]);
      }
      y[i] = float_to_bf16(result);                // stored in BF16
    }
  }
}

void spmv_p16d_hwy(int m, const int *rows, const int *cols, const double *values,
                   const uint16_t *x, double *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<double, kLmul2>   d;     // FP64 values and accumulation
    const int                               LANES = static_cast<int>(hn::Lanes(d));
    const hn::Rebind<float, decltype(d)>    df;    // BF16 operand widened to FP32, same lanes
    const hn::Rebind<int32_t, decltype(d)>  di;    // int32 indices, same lanes

#pragma omp for schedule(static)
    for (int i = 0; i < m; i++) {
      const int start    = rows[i];
      const int elements = rows[i + 1] - start;

      auto prod_v = hn::Zero(d);
      int  j      = 0;
      for (; j + LANES <= elements; j += LANES) {
        const auto av  = hn::LoadU(d, values + start + j);
        const auto idx = hn::LoadU(di, reinterpret_cast<const int32_t *>(cols + start + j));
        const auto bv  = hn::PromoteTo(d, bh::GatherBF16(df, x, idx));     // exact
        prod_v = hn::MulAdd(av, bv, prod_v);
      }

      double result = hn::ReduceSum(d, prod_v);
      for (; j < elements; j++) {
        result += values[start + j] * static_cast<double>(bf16_to_float(x[cols[start + j]]));
      }
      y[i] = result;
    }
  }
}

void spmv_adaptive_hwy(const adaptive_t *S, const double *x, double *y)
{
#pragma omp parallel
  {
    const hn::ScalableTag<double, kLmul2>   d;     // FP64 accumulation
    const int                               LANES = static_cast<int>(hn::Lanes(d));
    const hn::Rebind<float, decltype(d)>    df;    // A2 values, A3 widened, same lanes
    const hn::Rebind<int32_t, decltype(d)>  di32;  // int32 indices, same lanes
    const hn::Rebind<int64_t, decltype(d)>  di64;  // for the FP64 gather

#pragma omp for schedule(static)
    for (int i = 0; i < S->m; i++) {
      auto   prod_v = hn::Zero(d);
      double t      = 0.0;
      int    j, end;

      // A1: FP64 values
      for (j = S->rows1[i], end = S->rows1[i + 1]; j + LANES <= end; j += LANES) {
        const auto idx = hn::PromoteTo(di64, hn::LoadU(di32, reinterpret_cast<const int32_t *>(S->cols1 + j)));
        prod_v = hn::MulAdd(hn::LoadU(d, S->values1 + j), hn::GatherIndex(d, x, idx), prod_v);
      }
      for (; j < end; j++) t += S->values1[j] * x[S->cols1[j]];

      // A2: FP32 values, widened (exact)
      for (j = S->rows2[i], end = S->rows2[i + 1]; j + LANES <= end; j += LANES) {
        const auto idx = hn::PromoteTo(di64, hn::LoadU(di32, reinterpret_cast<const int32_t *>(S->cols2 + j)));
        const auto av  = hn::PromoteTo(d, hn::LoadU(df, S->values2 + j));
        prod_v = hn::MulAdd(av, hn::GatherIndex(d, x, idx), prod_v);
      }
      for (; j < end; j++) t += static_cast<double>(S->values2[j]) * x[S->cols2[j]];

      // A3: BF16 values, widened to FP32 and then FP64 (exact)
      for (j = S->rows3[i], end = S->rows3[i + 1]; j + LANES <= end; j += LANES) {
        const auto idx = hn::PromoteTo(di64, hn::LoadU(di32, reinterpret_cast<const int32_t *>(S->cols3 + j)));
        const auto av  = hn::PromoteTo(d, bh::LoadBF16(df, S->values3 + j));
        prod_v = hn::MulAdd(av, hn::GatherIndex(d, x, idx), prod_v);
      }
      for (; j < end; j++) t += static_cast<double>(bf16_to_float(S->values3[j])) * x[S->cols3[j]];

      y[i] = hn::ReduceSum(d, prod_v) + t;
    }
  }
}

}  // extern "C"
