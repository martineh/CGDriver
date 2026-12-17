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
// Rows are distributed with OpenMP (schedule(static)), as in the original;
// set OMP_NUM_THREADS (make.inc: THREADS) to choose the number of threads.
//
// The loads use LoadU instead of Load.  On RVV both are the same unit-stride
// load; on other targets Load needs vector-aligned addresses, which row
// starts are not.  Static dispatch: the target is fixed by -march.
#include <cstdint>

#include <hwy/highway.h>

namespace hn = hwy::HWY_NAMESPACE;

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



//ORIGINAL HIGHWAY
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

}  // extern "C"
