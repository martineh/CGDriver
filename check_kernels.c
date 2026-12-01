/*
 * check_kernels.c -- Check every kernel of every backend against the
 *                    reference kernels (make check).
 *
 * Usage:  ./check_kernels [id ... | file.mtx ...]
 *
 * Vector kernels are run on lengths chosen to hit every tail case (0, 1,
 * around the vector length, odd lengths, long vectors) with values of mixed
 * magnitude; nrm2 also on vectors whose squares overflow or underflow.
 * SpMV kernels are run on a synthetic matrix with empty, short and long
 * rows, and on the matrices given as ids (UFget) or .mtx files (UFread).
 *
 * The backends use FMA and sum in a different order, so their results are
 * compared with a rounding-error bound, not for equality:
 *   element-wise    |v - r| <= 2 u_acc s + 2 u_out |r|,  s = sum of |terms|
 *   dot, nrm2, spmv |v - r| <= 2 n u_acc s + 2 u_out |r|
 * with u = 2^-53 (FP64) or 2^-24 (FP32); a result rounded to BF16 adds
 * 2 u_bf16 |r| with u_bf16 = 2^-8.  copy, vmul (also vmul_bf16: the product
 * of two BF16 numbers is exact in FP32) and the conversions must be exact.  spmv_adaptive is checked on splits of each matrix made with three
 * tolerances, so that the FP64, FP32, BF16 and dropped parts all occur.  The column "worst" is the largest |v - r| / bound (<= 1
 * passes).  The exit status is 1 if anything fails.
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cg_tests.h"

static const double U64 = 1.1102230246251565e-16;   /* 2^-53 */
static const double U32 = 5.9604644775390625e-08;   /* 2^-24 */
static const double U16 = 3.90625e-03;              /* 2^-8: BF16 */

static const int lengths[] = { 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33,
                               63, 64, 65, 127, 128, 129, 1000, 1001, 4099 };
#define NLEN ((int) (sizeof(lengths) / sizeof(lengths[0])))
#define NMAX 4099

static int failures = 0;

/* xorshift: reproducible values in [-1, 1] times 10^[-3, 3] */
static unsigned long long rng = 88172645463325252ULL;
static double urand(void)
{
  rng ^= rng << 13;  rng ^= rng >> 7;  rng ^= rng << 17;
  return (double) (rng >> 11) / 9007199254740992.0;
}
static double rand_value(void) { return (2.0 * urand() - 1.0) * pow(10.0, 6.0 * urand() - 3.0); }

static void fill(int n, double *x, float *x32)
{
  int i;
  for (i = 0; i < n; i++) { x32[i] = (float) rand_value(); x[i] = rand_value(); }
}

/* ratio |v - r| / bound; bound 0 means the results must be equal */
static double ratio(double v, double r, double bound)
{
  double d = fabs(v - r);
  if (v == r || (isnan(v) && isnan(r))) return 0.0;
  if (bound == 0.0 || !isfinite(d)) return INFINITY;
  return d / bound;
}

static void report(const char *backend, const char *kernel, double worst)
{
  int ok = worst <= 1.0;
  if (!ok) failures++;
  printf("  %-6s %-13s worst %8.3f  %s\n", backend, kernel, worst, ok ? "ok" : "FAIL");
}

/* ------------------------------------------------------- vector kernels -- */

static void check_vectors(const char *b)
{
  static double x[NMAX], y[NMAX], z[NMAX], yr[NMAX], zr[NMAX];
  static float  x32[NMAX], y32[NMAX], z32[NMAX], yr32[NMAX], zr32[NMAX];
  static uint16_t x16[NMAX + 1], y16[NMAX + 1], z16[NMAX + 1], yr16[NMAX + 1];
  double w[37] = { 0 };
  int    l, i;

  for (l = 0; l < NLEN; l++) {
    int    n = lengths[l];
    double a = rand_value();
    float  a32 = (float) rand_value();
    double s, r, v;

    fill(n, x, x32);  fill(n, y, y32);

    /* FP64 */
    copy(n, x, z);  copy_ref(n, x, zr);
    for (i = 0; i < n; i++) w[0] = fmax(w[0], ratio(z[i], zr[i], 0));
    memcpy(yr, y, n * sizeof(double));  memcpy(z, y, n * sizeof(double));
    axpy(n, a, x, z);  axpy_ref(n, a, x, yr);
    for (i = 0; i < n; i++) w[1] = fmax(w[1], ratio(z[i], yr[i], 2 * U64 * (fabs(y[i]) + fabs(a * x[i])) + 2 * U64 * fabs(yr[i])));
    memcpy(yr, y, n * sizeof(double));  memcpy(z, y, n * sizeof(double));
    aypx(n, a, x, z);  aypx_ref(n, a, x, yr);
    for (i = 0; i < n; i++) w[2] = fmax(w[2], ratio(z[i], yr[i], 2 * U64 * (fabs(x[i]) + fabs(a * y[i])) + 2 * U64 * fabs(yr[i])));
    for (s = 0, i = 0; i < n; i++) s += fabs(x[i] * y[i]);
    v = dot(n, x, y);  r = dot_ref(n, x, y);
    w[3] = fmax(w[3], ratio(v, r, 2 * n * U64 * s + 2 * U64 * fabs(r)));
    v = nrm2(n, x);  r = nrm2_ref(n, x);
    w[4] = fmax(w[4], ratio(v, r, 2 * n * U64 * r + 2 * U64 * r));
    vmul(n, x, y, z);  vmul_ref(n, x, y, zr);
    for (i = 0; i < n; i++) w[5] = fmax(w[5], ratio(z[i], zr[i], 0));

    /* FP32 */
    copy_fp32(n, x32, z32);  copy_fp32_ref(n, x32, zr32);
    for (i = 0; i < n; i++) w[6] = fmax(w[6], ratio(z32[i], zr32[i], 0));
    memcpy(yr32, y32, n * sizeof(float));  memcpy(z32, y32, n * sizeof(float));
    axpy_fp32(n, a32, x32, z32);  axpy_fp32_ref(n, a32, x32, yr32);
    for (i = 0; i < n; i++) w[7] = fmax(w[7], ratio(z32[i], yr32[i], 2 * U32 * (fabs(y32[i]) + fabs((double) a32 * x32[i])) + 2 * U32 * fabs(yr32[i])));
    memcpy(yr32, y32, n * sizeof(float));  memcpy(z32, y32, n * sizeof(float));
    aypx_fp32(n, a32, x32, z32);  aypx_fp32_ref(n, a32, x32, yr32);
    for (i = 0; i < n; i++) w[8] = fmax(w[8], ratio(z32[i], yr32[i], 2 * U32 * (fabs(x32[i]) + fabs((double) a32 * y32[i])) + 2 * U32 * fabs(yr32[i])));
    for (s = 0, i = 0; i < n; i++) s += fabs((double) x32[i] * y32[i]);
    v = dot_fp32(n, x32, y32);  r = dot_fp32_ref(n, x32, y32);
    w[9] = fmax(w[9], ratio(v, r, 2 * n * U32 * s + 2 * U32 * fabs(r)));
    v = nrm2_fp32(n, x32);  r = nrm2_fp32_ref(n, x32);
    w[10] = fmax(w[10], ratio(v, r, 2 * n * U32 * r + 2 * U32 * r));
    vmul_fp32(n, x32, y32, z32);  vmul_fp32_ref(n, x32, y32, zr32);
    for (i = 0; i < n; i++) w[11] = fmax(w[11], ratio(z32[i], zr32[i], 0));

    /* p32: FP64 arithmetic, p in FP32 */
    memcpy(yr, y, n * sizeof(double));  memcpy(z, y, n * sizeof(double));
    axpy_p32(n, a, x32, z);  axpy_p32_ref(n, a, x32, yr);
    for (i = 0; i < n; i++) w[12] = fmax(w[12], ratio(z[i], yr[i], 2 * U64 * (fabs(y[i]) + fabs(a * x32[i])) + 2 * U64 * fabs(yr[i])));
    memcpy(yr32, y32, n * sizeof(float));  memcpy(z32, y32, n * sizeof(float));
    aypx_p32(n, a, x, z32);  aypx_p32_ref(n, a, x, yr32);
    for (i = 0; i < n; i++) w[13] = fmax(w[13], ratio(z32[i], yr32[i], 2 * U64 * (fabs(x[i]) + fabs(a * y32[i])) + 2 * U32 * fabs(yr32[i])));
    for (s = 0, i = 0; i < n; i++) s += fabs(x32[i] * y[i]);
    v = dot_p32(n, x32, y);  r = dot_p32_ref(n, x32, y);
    w[14] = fmax(w[14], ratio(v, r, 2 * n * U64 * s + 2 * U64 * fabs(r)));

    /* s32: FP32 storage, FP64 arithmetic */
    memcpy(yr32, y32, n * sizeof(float));  memcpy(z32, y32, n * sizeof(float));
    axpy_s32(n, a32, x32, z32);  axpy_s32_ref(n, a32, x32, yr32);
    for (i = 0; i < n; i++) w[15] = fmax(w[15], ratio(z32[i], yr32[i], 2 * U64 * (fabs(y32[i]) + fabs((double) a32 * x32[i])) + 2 * U32 * fabs(yr32[i])));
    memcpy(yr32, y32, n * sizeof(float));  memcpy(z32, y32, n * sizeof(float));
    aypx_s32(n, a32, x32, z32);  aypx_s32_ref(n, a32, x32, yr32);
    for (i = 0; i < n; i++) w[16] = fmax(w[16], ratio(z32[i], yr32[i], 2 * U64 * (fabs(x32[i]) + fabs((double) a32 * y32[i])) + 2 * U32 * fabs(yr32[i])));
    for (s = 0, i = 0; i < n; i++) s += fabs((double) x32[i] * y32[i]);
    v = dot_s32(n, x32, y32);  r = dot_s32_ref(n, x32, y32);
    w[17] = fmax(w[17], ratio(v, r, 2 * n * U64 * s + 2 * U32 * fabs(r)));
    v = nrm2_s32(n, x32);  r = nrm2_s32_ref(n, x32);
    w[18] = fmax(w[18], ratio(v, r, 2 * n * U64 * r + 2 * U32 * r));
    vmul_s32(n, x32, y32, z32);  vmul_s32_ref(n, x32, y32, zr32);
    for (i = 0; i < n; i++) w[19] = fmax(w[19], ratio(z32[i], zr32[i], 0));

    /* conversions */
    to_single(n, x, z32);  to_single_ref(n, x, zr32);
    for (i = 0; i < n; i++) w[20] = fmax(w[20], ratio(z32[i], zr32[i], 0));
    to_double(n, x32, z);  to_double_ref(n, x32, zr);
    for (i = 0; i < n; i++) w[21] = fmax(w[21], ratio(z[i], zr[i], 0));

    /* p16: FP32 arithmetic, p in BF16 */
    to_bf16(n, x32, z16);  to_bf16_ref(n, x32, x16);
    for (i = 0; i < n; i++) w[22] = fmax(w[22], ratio(bf16_to_float(z16[i]), bf16_to_float(x16[i]), 0));
    to_bf16_ref(n, y32, y16);
    memcpy(yr32, y32, n * sizeof(float));  memcpy(z32, y32, n * sizeof(float));
    axpy_p16(n, a32, x16, z32);  axpy_p16_ref(n, a32, x16, yr32);
    for (i = 0; i < n; i++) w[23] = fmax(w[23], ratio(z32[i], yr32[i], 2 * U32 * (fabs(y32[i]) + fabs((double) a32 * bf16_to_float(x16[i]))) + 2 * U32 * fabs(yr32[i])));
    memcpy(yr16, y16, n * sizeof(uint16_t));  memcpy(z16, y16, n * sizeof(uint16_t));
    aypx_p16(n, a32, x32, z16);  aypx_p16_ref(n, a32, x32, yr16);
    for (i = 0; i < n; i++) {
      double r16 = bf16_to_float(yr16[i]);
      w[24] = fmax(w[24], ratio(bf16_to_float(z16[i]), r16, 2 * U32 * (fabs(x32[i]) + fabs((double) a32 * bf16_to_float(y16[i]))) + 2 * U16 * fabs(r16)));
    }
    for (s = 0, i = 0; i < n; i++) s += fabs((double) bf16_to_float(x16[i]) * y32[i]);
    v = dot_p16(n, x16, y32);  r = dot_p16_ref(n, x16, y32);
    w[25] = fmax(w[25], ratio(v, r, 2 * n * U32 * s + 2 * U32 * fabs(r)));

    /* bf16: every vector in BF16, FP32 arithmetic */
    to_bf16_ref(n, x32, x16);  to_bf16_ref(n, y32, y16);
    copy_bf16(n, x16, z16);
    for (i = 0; i < n; i++) w[26] = fmax(w[26], z16[i] == x16[i] ? 0.0 : INFINITY);
    memcpy(yr16, y16, n * sizeof(uint16_t));  memcpy(z16, y16, n * sizeof(uint16_t));
    axpy_bf16(n, a32, x16, z16);  axpy_bf16_ref(n, a32, x16, yr16);
    for (i = 0; i < n; i++) {
      double r16 = bf16_to_float(yr16[i]);
      w[27] = fmax(w[27], ratio(bf16_to_float(z16[i]), r16, 2 * U32 * (fabs(bf16_to_float(y16[i])) + fabs((double) a32 * bf16_to_float(x16[i]))) + 2 * U16 * fabs(r16)));
    }
    memcpy(yr16, y16, n * sizeof(uint16_t));  memcpy(z16, y16, n * sizeof(uint16_t));
    aypx_bf16(n, a32, x16, z16);  aypx_bf16_ref(n, a32, x16, yr16);
    for (i = 0; i < n; i++) {
      double r16 = bf16_to_float(yr16[i]);
      w[28] = fmax(w[28], ratio(bf16_to_float(z16[i]), r16, 2 * U32 * (fabs(bf16_to_float(x16[i])) + fabs((double) a32 * bf16_to_float(y16[i]))) + 2 * U16 * fabs(r16)));
    }
    for (s = 0, i = 0; i < n; i++) s += fabs((double) bf16_to_float(x16[i]) * bf16_to_float(y16[i]));
    v = dot_bf16(n, x16, y16);  r = dot_bf16_ref(n, x16, y16);
    w[29] = fmax(w[29], ratio(v, r, 2 * n * U32 * s + 2 * U32 * fabs(r)));
    v = nrm2_bf16(n, x16);  r = nrm2_bf16_ref(n, x16);
    w[30] = fmax(w[30], ratio(v, r, 2 * n * U32 * r + 2 * U32 * r));
    vmul_bf16(n, x16, y16, z16);  vmul_bf16_ref(n, x16, y16, yr16);
    for (i = 0; i < n; i++) w[31] = fmax(w[31], ratio(bf16_to_float(z16[i]), bf16_to_float(yr16[i]), 0));

    /* p16d: FP64 arithmetic, p in BF16 (FP64 -> BF16 rounded once) */
    to_bf16d(n, x, z16);  to_bf16d_ref(n, x, x16);
    for (i = 0; i < n; i++) w[32] = fmax(w[32], ratio(bf16_to_float(z16[i]), bf16_to_float(x16[i]), 0));
    to_bf16d_ref(n, y, y16);
    memcpy(yr, y, n * sizeof(double));  memcpy(z, y, n * sizeof(double));
    axpy_p16d(n, a, x16, z);  axpy_p16d_ref(n, a, x16, yr);
    for (i = 0; i < n; i++) w[33] = fmax(w[33], ratio(z[i], yr[i], 2 * U64 * (fabs(y[i]) + fabs(a * bf16_to_float(x16[i]))) + 2 * U64 * fabs(yr[i])));
    memcpy(yr16, y16, n * sizeof(uint16_t));  memcpy(z16, y16, n * sizeof(uint16_t));
    aypx_p16d(n, a, x, z16);  aypx_p16d_ref(n, a, x, yr16);
    for (i = 0; i < n; i++) {
      double r16 = bf16_to_float(yr16[i]);
      w[34] = fmax(w[34], ratio(bf16_to_float(z16[i]), r16, 2 * U64 * (fabs(x[i]) + fabs(a * bf16_to_float(y16[i]))) + 2 * U16 * fabs(r16)));
    }
    for (s = 0, i = 0; i < n; i++) s += fabs((double) bf16_to_float(x16[i]) * y[i]);
    v = dot_p16d(n, x16, y);  r = dot_p16d_ref(n, x16, y);
    w[35] = fmax(w[35], ratio(v, r, 2 * n * U64 * s + 2 * U64 * fabs(r)));
  }

  /* nrm2 where the squares overflow, underflow, or the vector is zero */
  {
    const double big[3] = { 1e200, 1e-200, 0.0 };
    const float  big32[3] = { 1e30f, 1e-30f, 0.0f };
    int c, n = 1001;
    for (c = 0; c < 3; c++) {
      double r, v;
      for (i = 0; i < n; i++) { x[i] = big[c] * (1.0 + urand()); x32[i] = big32[c] * (float) (1.0 + urand()); }
      v = nrm2(n, x);       r = nrm2_ref(n, x);
      w[4]  = fmax(w[4],  ratio(v, r, 2 * n * U64 * r + 2 * U64 * r));
      v = nrm2_fp32(n, x32); r = nrm2_fp32_ref(n, x32);
      w[10] = fmax(w[10], ratio(v, r, 2 * n * U32 * r + 2 * U32 * r));
      v = nrm2_s32(n, x32);  r = nrm2_s32_ref(n, x32);
      w[18] = fmax(w[18], ratio(v, r, 2 * n * U64 * r + 2 * U32 * r));
      to_bf16_ref(n, x32, x16);
      v = nrm2_bf16(n, x16);  r = nrm2_bf16_ref(n, x16);
      w[30] = fmax(w[30], ratio(v, r, 2 * n * U32 * r + 2 * U32 * r));
    }
  }

  {
    static const char *names[36] = {
      "copy", "axpy", "aypx", "dot", "nrm2", "vmul",
      "copy_fp32", "axpy_fp32", "aypx_fp32", "dot_fp32", "nrm2_fp32", "vmul_fp32",
      "axpy_p32", "aypx_p32", "dot_p32",
      "axpy_s32", "aypx_s32", "dot_s32", "nrm2_s32", "vmul_s32",
      "to_single", "to_double",
      "to_bf16", "axpy_p16", "aypx_p16", "dot_p16",
      "copy_bf16", "axpy_bf16", "aypx_bf16", "dot_bf16", "nrm2_bf16", "vmul_bf16",
      "to_bf16d", "axpy_p16d", "aypx_p16d", "dot_p16d" };
    for (i = 0; i < 36; i++) report(b, names[i], w[i]);
  }
}

/* --------------------------------------------------------- SpMV kernels -- */

/* Random CSR matrix: row lengths 0..40, every 37th row long (300), sorted
 * columns without duplicates */
static void synthetic(int m, sparse_t *A)
{
  int    *I = xmalloc((size_t) m * 320 * sizeof(int));
  int    *J = xmalloc((size_t) m * 320 * sizeof(int));
  double *V = xmalloc((size_t) m * 320 * sizeof(double));
  long long nz = 0;
  int i, k;
  for (i = 0; i < m; i++) {
    int len = (i % 37 == 5) ? 300 : (int) (41 * urand());
    if (i % 23 == 3) len = 0;
    for (k = 0; k < len; k++) {
      I[nz] = i;  J[nz] = (int) (m * urand()) % m;  V[nz] = rand_value();  nz++;
    }
  }
  coo2csr(m, m, nz, I, J, V, A);        /* sorts, merges duplicates */
  free(I);  free(J);  free(V);
}

static void check_spmv(const char *b, const char *matname, const sparse_t *A)
{
  int     m = A->m, nnz = A->nnz, i, k;
  double *x = xmalloc((size_t) A->n * sizeof(double)), *y = xmalloc((size_t) m * sizeof(double));
  double *yr = xmalloc((size_t) m * sizeof(double)), *s = xmalloc((size_t) m * sizeof(double));
  double *s32 = xmalloc((size_t) m * sizeof(double));
  float  *x32 = xmalloc((size_t) A->n * sizeof(float)), *v32 = xmalloc((size_t) nnz * sizeof(float));
  float  *y32 = xmalloc((size_t) m * sizeof(float)), *yr32 = xmalloc((size_t) m * sizeof(float));
  int    *len = xmalloc((size_t) m * sizeof(int));
  double  w[4] = { 0, 0, 0, 0 };
  char    label[64];

  for (i = 0; i < A->n; i++) { x[i] = rand_value(); x32[i] = (float) rand_value(); }
  to_single_ref(nnz, A->values, v32);
  for (i = 0; i < m; i++) {
    s[i] = s32[i] = 0.0;
    len[i] = A->rows[i + 1] - A->rows[i];
    for (k = A->rows[i]; k < A->rows[i + 1]; k++) {
      s[i]   += fabs(A->values[k] * x[A->cols[k]]);
      s32[i] += fabs((double) v32[k] * x32[A->cols[k]]);
    }
  }

  spmv(m, A->rows, A->cols, A->values, x, y);  spmv_ref(m, A->rows, A->cols, A->values, x, yr);
  for (i = 0; i < m; i++) w[0] = fmax(w[0], ratio(y[i], yr[i], 2 * len[i] * U64 * s[i] + 2 * U64 * fabs(yr[i])));
  spmv_fp32(m, A->rows, A->cols, v32, x32, y32);  spmv_fp32_ref(m, A->rows, A->cols, v32, x32, yr32);
  for (i = 0; i < m; i++) w[1] = fmax(w[1], ratio(y32[i], yr32[i], 2 * len[i] * U32 * s32[i] + 2 * U32 * fabs(yr32[i])));
  for (i = 0; i < m; i++) {
    s[i] = 0.0;
    for (k = A->rows[i]; k < A->rows[i + 1]; k++) s[i] += fabs(A->values[k] * x32[A->cols[k]]);
  }
  spmv_p32(m, A->rows, A->cols, A->values, x32, y);  spmv_p32_ref(m, A->rows, A->cols, A->values, x32, yr);
  for (i = 0; i < m; i++) w[2] = fmax(w[2], ratio(y[i], yr[i], 2 * len[i] * U64 * s[i] + 2 * U64 * fabs(yr[i])));
  spmv_s32(m, A->rows, A->cols, v32, x32, y32);  spmv_s32_ref(m, A->rows, A->cols, v32, x32, yr32);
  for (i = 0; i < m; i++) w[3] = fmax(w[3], ratio(y32[i], yr32[i], 2 * len[i] * U64 * s32[i] + 2 * U32 * fabs(yr32[i])));

  snprintf(label, sizeof(label), "spmv       on %s", matname);    report(b, label, w[0]);
  snprintf(label, sizeof(label), "spmv_fp32  on %s", matname);    report(b, label, w[1]);
  snprintf(label, sizeof(label), "spmv_p32   on %s", matname);    report(b, label, w[2]);
  snprintf(label, sizeof(label), "spmv_s32   on %s", matname);    report(b, label, w[3]);

  /* spmv_p16: x in BF16, with one element of padding */
  {
    uint16_t *x16 = xmalloc((size_t) (A->n + 1) * sizeof(uint16_t));
    double    w16 = 0.0;
    to_bf16_ref(A->n, x32, x16);  x16[A->n] = 0;
    for (i = 0; i < m; i++) {
      s32[i] = 0.0;
      for (k = A->rows[i]; k < A->rows[i + 1]; k++) s32[i] += fabs((double) v32[k] * bf16_to_float(x16[A->cols[k]]));
    }
    spmv_p16(m, A->rows, A->cols, v32, x16, y32);  spmv_p16_ref(m, A->rows, A->cols, v32, x16, yr32);
    for (i = 0; i < m; i++) w16 = fmax(w16, ratio(y32[i], yr32[i], 2 * len[i] * U32 * s32[i] + 2 * U32 * fabs(yr32[i])));
    snprintf(label, sizeof(label), "spmv_p16   on %s", matname);  report(b, label, w16);

    /* spmv_bf16: matrix and x in BF16 (x with its padding), result in BF16 */
    {
      uint16_t *v16 = xmalloc((size_t) (nnz > 0 ? nnz : 1) * sizeof(uint16_t));
      uint16_t *z16 = xmalloc((size_t) (m > 0 ? m : 1) * sizeof(uint16_t));
      uint16_t *zr16 = xmalloc((size_t) (m > 0 ? m : 1) * sizeof(uint16_t));
      double    wb = 0.0;
      to_bf16_ref(nnz, v32, v16);
      for (i = 0; i < m; i++) {
        s32[i] = 0.0;
        for (k = A->rows[i]; k < A->rows[i + 1]; k++)
          s32[i] += fabs((double) bf16_to_float(v16[k]) * bf16_to_float(x16[A->cols[k]]));
      }
      spmv_bf16(m, A->rows, A->cols, v16, x16, z16);  spmv_bf16_ref(m, A->rows, A->cols, v16, x16, zr16);
      for (i = 0; i < m; i++) {
        double r16 = bf16_to_float(zr16[i]);
        wb = fmax(wb, ratio(bf16_to_float(z16[i]), r16, 2 * len[i] * U32 * s32[i] + 2 * U16 * fabs(r16)));
      }
      snprintf(label, sizeof(label), "spmv_bf16  on %s", matname);  report(b, label, wb);
      free(v16);  free(z16);  free(zr16);
    }

    /* spmv_p16d: FP64 matrix, x in BF16 (with its padding), FP64 result */
    {
      double *zd  = xmalloc((size_t) (m > 0 ? m : 1) * sizeof(double));
      double *zdr = xmalloc((size_t) (m > 0 ? m : 1) * sizeof(double));
      double  wd  = 0.0;
      for (i = 0; i < m; i++) {
        s32[i] = 0.0;
        for (k = A->rows[i]; k < A->rows[i + 1]; k++)
          s32[i] += fabs(A->values[k] * bf16_to_float(x16[A->cols[k]]));
      }
      spmv_p16d(m, A->rows, A->cols, A->values, x16, zd);  spmv_p16d_ref(m, A->rows, A->cols, A->values, x16, zdr);
      for (i = 0; i < m; i++) wd = fmax(wd, ratio(zd[i], zdr[i], 2 * len[i] * U64 * s32[i] + 2 * U64 * fabs(zdr[i])));
      snprintf(label, sizeof(label), "spmv_p16d  on %s", matname);  report(b, label, wd);
      free(zd);  free(zdr);
    }
    free(x16);
  }

  /* spmv_adaptive on three splits: the solver's (1e-4) and two that move
   * entries to the FP64 and FP32 parts (1e-12) or to BF16 and dropped (1e-1) */
  {
    const double tols[3] = { 1e-4, 1e-12, 1e-1 };
    double       wa = 0.0, wm = 0.0;
    long long    nk[4] = { 0, 0, 0, 0 };
    int          t;
    for (t = 0; t < 3; t++) {
      adaptive_t P;
      adaptive_split(A, tols[t], &P);
      for (k = 0; k < 4; k++) nk[k] += P.n_k[k];
      for (i = 0; i < m; i++) {
        s[i] = 0.0;
        len[i] = (P.rows1[i + 1] - P.rows1[i]) + (P.rows2[i + 1] - P.rows2[i]) + (P.rows3[i + 1] - P.rows3[i]) + 2;
        for (k = P.rows1[i]; k < P.rows1[i + 1]; k++) s[i] += fabs(P.values1[k] * x[P.cols1[k]]);
        for (k = P.rows2[i]; k < P.rows2[i + 1]; k++) s[i] += fabs(P.values2[k] * x[P.cols2[k]]);
        for (k = P.rows3[i]; k < P.rows3[i + 1]; k++) s[i] += fabs(bf16_to_float(P.values3[k]) * x[P.cols3[k]]);
      }
      spmv_adaptive(&P, x, y);  spmv_adaptive_ref(&P, x, yr);
      for (i = 0; i < m; i++) wa = fmax(wa, ratio(y[i], yr[i], 2 * len[i] * U64 * s[i] + 2 * U64 * fabs(yr[i])));
      /* the ref kernel on the merged FP64 S must give the same bits */
      adaptive_merge(&P);  spmv_adaptive_ref(&P, x, y);
      for (i = 0; i < m; i++) wm = fmax(wm, y[i] == yr[i] ? 0.0 : INFINITY);
      adaptive_free(&P);
    }
    snprintf(label, sizeof(label), "spmv_adaptive on %s (%lld/%lld/%lld/%lld)", matname, nk[0], nk[1], nk[2], nk[3]);
    report(b, label, wa);
    snprintf(label, sizeof(label), "spmv_adaptive_ref merged S on %s", matname);
    report(b, label, wm);
  }

  free(x); free(y); free(yr); free(s); free(s32); free(x32); free(v32); free(y32); free(yr32); free(len);
}

int main(int argc, char **argv)
{
  char      list[64], *names[8], *tok;
  int       nb = 0, k, a;
  sparse_t  S;

  strcpy(list, backend_list());
  for (tok = strtok(list, " "); tok != NULL && nb < 8; tok = strtok(NULL, " ")) names[nb++] = tok;
  printf("Backends compiled in: %s   (OMP_NUM_THREADS = %s)\n", backend_list(),
         getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "unset");
  if (nb == 1) {
    printf("Only ref is compiled in: nothing to compare.\n");
    return EXIT_SUCCESS;
  }

  synthetic(3000, &S);
  for (k = 1; k < nb; k++) {
    backend_select(names[k]);
    check_vectors(names[k]);
    check_spmv(names[k], "synthetic", &S);
    for (a = 1; a < argc; a++) {
      Problem_t *P = IS_MTX_FILE(argv[a]) ? UFread(argv[a]) : UFget(atoi(argv[a]));
      if (P == NULL) { failures++; continue; }
      check_spmv(names[k], P->name, &P->A);
      UFfree(P);
    }
  }
  sparse_free(&S);

  printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
