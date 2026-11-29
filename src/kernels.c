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
