/*
 * kernels.c -- Reference (plain loop) implementations of the vector
 *              kernels used by CG ("ref" backend).
 *
 * All names end in _ref.  The solvers call the names without the suffix
 * (copy, axpy, ...), which backend.c sends to the active backend.
 *
 *   copy   y = x                 Octave:  y = x
 *   axpy   y = y + alpha*x       Octave:  x = x + alpha*p,  r = r - alpha*s
 *   aypx   y = x + alpha*y       Octave:  p = u + beta*p
 *   dot    x'*y                  Octave:  rho = r'*u,  pAp = p'*s
 *   nrm2   ||x||_2               Octave:  norm(r)
 *   vmul   z = x.*y              Octave:  u = M.*r   (Jacobi preconditioner)
 *   to_single / to_double        Octave:  single(x) / double(x)
 *
 * Variants (see cg_tests.h):
 *   no suffix  FP64 data and arithmetic
 *   _fp32      FP32 data and arithmetic
 *   _p32       FP64 data and arithmetic, the vector p stored in FP32
 *              (cg_p32; Octave: p = double(single(...)))
 *   _s32       FP32 data, FP64 arithmetic, each result rounded to FP32 once
 *              (cg_s32).  The product of two floats is exact in double, so
 *              in dot_s32 and spmv_s32 only the sums are rounded, in FP64.
 *   _p16       FP32 data and arithmetic, the vector p stored in BF16
 *              (cg_p16; Octave: p = bf16_to_single(single_to_bf16(...)))
 *   _p16d      FP64 data and arithmetic, the vector p stored in BF16
 *              (cg_fp64_p16; Octave: p = double(bf16_to_single(
 *              double_to_bf16(...)))), FP64 -> BF16 rounded once
 *   _bf16      every vector stored in BF16, FP32 arithmetic, each vector
 *              result rounded to BF16 once (cg_bf16; Octave: the same
 *              single operations, then bf16_to_single(single_to_bf16(...)))
 *
 * Notes on rounding (to reproduce Octave closely):
 *   - Every operation is rounded in the working precision of the routine;
 *     the FP32 routines also accumulate in FP32.  Build with
 *     -ffp-contract=off (see Makefile) so the compiler does not fuse a*b+c
 *     into an FMA, which Octave's elementwise operations do not do.
 *   - dot sums in index order, like the reference BLAS ddot/sdot.
 *   - nrm2 uses the scaled accumulation of Octave's norm(), which avoids
 *     overflow/underflow of the squares.  Note that cg.m computes
 *     res0 = sqrt(r'*r) (unscaled) but rnrm = norm(r) (scaled); the C code
 *     keeps that distinction.
 */
#include <math.h>

#include "cg_tests.h"

/* ---------------------------------------------------------------- FP64 -- */

void copy_ref(int n, const double *x, double *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = x[i];
}

void axpy_ref(int n, double alpha, const double *x, double *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = y[i] + alpha * x[i];
}

void aypx_ref(int n, double alpha, const double *x, double *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = x[i] + alpha * y[i];
}

double dot_ref(int n, const double *x, const double *y)
{
  int    i;
  double s = 0.0;
  for (i = 0; i < n; i++) s += x[i] * y[i];
  return s;
}

double nrm2_ref(int n, const double *x)
{
  int    i;
  double scl = 0.0, sum = 1.0, t, q;

  for (i = 0; i < n; i++) {
    t = fabs(x[i]);
    if (scl == t) {                 /* also handles Inf properly */
      sum += 1.0;
    } else if (scl < t) {
      q   = scl / t;
      sum = sum * (q * q) + 1.0;
      scl = t;
    } else if (t != 0.0) {
      q   = t / scl;
      sum += q * q;
    }
  }
  return scl * sqrt(sum);
}

void vmul_ref(int n, const double *x, const double *y, double *z)
{
  int i;
  for (i = 0; i < n; i++) z[i] = x[i] * y[i];
}

/* ---------------------------------------------------------------- FP32 -- */

void copy_fp32_ref(int n, const float *x, float *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = x[i];
}

void axpy_fp32_ref(int n, float alpha, const float *x, float *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = y[i] + alpha * x[i];
}

void aypx_fp32_ref(int n, float alpha, const float *x, float *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = x[i] + alpha * y[i];
}

float dot_fp32_ref(int n, const float *x, const float *y)
{
  int   i;
  float s = 0.0f;
  for (i = 0; i < n; i++) s += x[i] * y[i];
  return s;
}

float nrm2_fp32_ref(int n, const float *x)
{
  int   i;
  float scl = 0.0f, sum = 1.0f, t, q;

  for (i = 0; i < n; i++) {
    t = fabsf(x[i]);
    if (scl == t) {
      sum += 1.0f;
    } else if (scl < t) {
      q   = scl / t;
      sum = sum * (q * q) + 1.0f;
      scl = t;
    } else if (t != 0.0f) {
      q   = t / scl;
      sum += q * q;
    }
  }
  return scl * sqrtf(sum);
}

void vmul_fp32_ref(int n, const float *x, const float *y, float *z)
{
  int i;
  for (i = 0; i < n; i++) z[i] = x[i] * y[i];
}

/* ------------------------------------------- p32: FP64, p stored in FP32 -- */

/* y = y + alpha*x, x in FP32                Octave: x = x + alpha*p          */
void axpy_p32_ref(int n, double alpha, const float *x, double *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = y[i] + alpha * (double) x[i];
}

/* y = single(x + alpha*y), computed in FP64  Octave: p = double(single(u + beta*p)) */
void aypx_p32_ref(int n, double alpha, const double *x, float *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = (float) (x[i] + alpha * (double) y[i]);
}

/* x'*y, x in FP32, sum in FP64              Octave: pAp = p'*s               */
double dot_p32_ref(int n, const float *x, const double *y)
{
  int    i;
  double s = 0.0;
  for (i = 0; i < n; i++) s += (double) x[i] * y[i];
  return s;
}

/* ------------------------- s32: FP32 storage, FP64 arithmetic, FP32 result -- */

void axpy_s32_ref(int n, float alpha, const float *x, float *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = (float) ((double) y[i] + (double) alpha * (double) x[i]);
}

void aypx_s32_ref(int n, float alpha, const float *x, float *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = (float) ((double) x[i] + (double) alpha * (double) y[i]);
}

float dot_s32_ref(int n, const float *x, const float *y)
{
  int    i;
  double s = 0.0;
  for (i = 0; i < n; i++) s += (double) x[i] * (double) y[i];
  return (float) s;
}

float nrm2_s32_ref(int n, const float *x)
{
  int    i;
  double scl = 0.0, sum = 1.0, t, q;

  for (i = 0; i < n; i++) {
    t = fabs((double) x[i]);
    if (scl == t) {
      sum += 1.0;
    } else if (scl < t) {
      q   = scl / t;
      sum = sum * (q * q) + 1.0;
      scl = t;
    } else if (t != 0.0) {
      q   = t / scl;
      sum += q * q;
    }
  }
  return (float) (scl * sqrt(sum));
}

void vmul_s32_ref(int n, const float *x, const float *y, float *z)
{
  int i;
  for (i = 0; i < n; i++) z[i] = (float) ((double) x[i] * (double) y[i]);
}

/* --------------------------------------------------------- Conversions -- */

void to_single_ref(int n, const double *x, float *x32)
{
  int i;
  for (i = 0; i < n; i++) x32[i] = (float) x[i];     /* round to nearest */
}

void to_double_ref(int n, const float *x32, double *x)
{
  int i;
  for (i = 0; i < n; i++) x[i] = (double) x32[i];    /* exact */
}

/* ------------------------------------------------- p16: p stored in BF16 -- */

/* x16 = single_to_bf16(x): round to nearest, ties to even */
void to_bf16_ref(int n, const float *x, uint16_t *x16)
{
  int i;
  for (i = 0; i < n; i++) x16[i] = float_to_bf16(x[i]);
}

/* y = y + alpha*x, x in BF16 (x = x + alpha*p in cg_p16) */
void axpy_p16_ref(int n, float alpha, const uint16_t *x, float *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = y[i] + alpha * bf16_to_float(x[i]);
}

/* y = single_to_bf16(x + alpha*y), y in BF16, computed in FP32
 * (p = bf16_to_single(single_to_bf16(u + beta*p)) in cg_p16) */
void aypx_p16_ref(int n, float alpha, const float *x, uint16_t *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = float_to_bf16(x[i] + alpha * bf16_to_float(y[i]));
}

/* x'*y, x in BF16, sum in FP32 in index order (pAp = p'*s in cg_p16) */
float dot_p16_ref(int n, const uint16_t *x, const float *y)
{
  int   i;
  float s = 0.0f;
  for (i = 0; i < n; i++) s += bf16_to_float(x[i]) * y[i];
  return s;
}

/* ----------------------- bf16: vectors in BF16, FP32 arithmetic (cg_bf16) -- */

/* y = x (bit patterns) */
void copy_bf16_ref(int n, const uint16_t *x, uint16_t *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = x[i];
}

/* y = bf16(y + alpha*x)  (x = x + alpha*p, r = r - alpha*s in cg_bf16) */
void axpy_bf16_ref(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  int i;
  for (i = 0; i < n; i++)
    y[i] = float_to_bf16(bf16_to_float(y[i]) + alpha * bf16_to_float(x[i]));
}

/* y = bf16(x + alpha*y)  (p = u + beta*p in cg_bf16) */
void aypx_bf16_ref(int n, float alpha, const uint16_t *x, uint16_t *y)
{
  int i;
  for (i = 0; i < n; i++)
    y[i] = float_to_bf16(bf16_to_float(x[i]) + alpha * bf16_to_float(y[i]));
}

/* x'*y, summed in FP32 in index order (each product is exact in FP32) */
float dot_bf16_ref(int n, const uint16_t *x, const uint16_t *y)
{
  int   i;
  float s = 0.0f;
  for (i = 0; i < n; i++) s += bf16_to_float(x[i]) * bf16_to_float(y[i]);
  return s;
}

/* norm(x) of a BF16 vector, in FP32: the scaled accumulation of nrm2_fp32 */
float nrm2_bf16_ref(int n, const uint16_t *x)
{
  int   i;
  float scl = 0.0f, sum = 1.0f, t, q;

  for (i = 0; i < n; i++) {
    t = fabsf(bf16_to_float(x[i]));
    if (scl == t) {
      sum += 1.0f;
    } else if (scl < t) {
      q   = scl / t;
      sum = sum * (q * q) + 1.0f;
      scl = t;
    } else if (t != 0.0f) {
      q   = t / scl;
      sum += q * q;
    }
  }
  return scl * sqrtf(sum);
}

/* z = bf16(x.*y)  (u = M.*r in cg_bf16; the product is exact in FP32) */
void vmul_bf16_ref(int n, const uint16_t *x, const uint16_t *y, uint16_t *z)
{
  int i;
  for (i = 0; i < n; i++) z[i] = float_to_bf16(bf16_to_float(x[i]) * bf16_to_float(y[i]));
}

/* --------------- p16d: FP64 arithmetic, p stored in BF16 (cg_fp64_p16) -- */

/* x16 = double_to_bf16(x): one rounding from FP64 to BF16 */
void to_bf16d_ref(int n, const double *x, uint16_t *x16)
{
  int i;
  for (i = 0; i < n; i++) x16[i] = double_to_bf16(x[i]);
}

/* y = y + alpha*x, x in BF16 (x = x + alpha*p; also x + rnrm*y in MPIR) */
void axpy_p16d_ref(int n, double alpha, const uint16_t *x, double *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = y[i] + alpha * (double) bf16_to_float(x[i]);
}

/* y = double_to_bf16(x + alpha*y), y in BF16, computed in FP64 */
void aypx_p16d_ref(int n, double alpha, const double *x, uint16_t *y)
{
  int i;
  for (i = 0; i < n; i++) y[i] = double_to_bf16(x[i] + alpha * (double) bf16_to_float(y[i]));
}

/* x'*y, x in BF16, in FP64 in index order */
double dot_p16d_ref(int n, const uint16_t *x, const double *y)
{
  int    i;
  double s = 0.0;
  for (i = 0; i < n; i++) s += (double) bf16_to_float(x[i]) * y[i];
  return s;
}
