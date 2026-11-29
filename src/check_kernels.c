/*
 * check_kernels.c -- Check every kernel of every backend against the
 *                    reference kernels (make check).
 *
 * Usage:  ./check_kernels [id ...]
 *
 * Vector kernels are run on lengths chosen to hit every tail case (0, 1,
 * around the vector length, odd lengths, long vectors) with values of mixed
 * magnitude; nrm2 also on vectors whose squares overflow or underflow.
 * SpMV kernels are run on a synthetic matrix with empty, short and long
 * rows, and on the SuiteSparse matrices given as ids (read with UFget).
 *
 * The backends use FMA and sum in a different order, so their results are
 * compared with a rounding-error bound, not for equality:
 *   element-wise    |v - r| <= 2 u_acc s + 2 u_out |r|,  s = sum of |terms|
 *   dot, nrm2, spmv |v - r| <= 2 n u_acc s + 2 u_out |r|
 * with u = 2^-53 (FP64) or 2^-24 (FP32).  copy, vmul and the conversions
 * must be exact.  The column "worst" is the largest |v - r| / bound (<= 1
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
  printf("  %-4s %-10s worst %8.3f  %s\n", backend, kernel, worst, ok ? "ok" : "FAIL");
}

/* ------------------------------------------------------- vector kernels -- */

static void check_vectors(const char *b)
{
  static double x[NMAX], y[NMAX], z[NMAX], yr[NMAX], zr[NMAX];
  static float  x32[NMAX], y32[NMAX], z32[NMAX], yr32[NMAX], zr32[NMAX];
  double w[22] = { 0 };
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
    }
  }

  {
    static const char *names[22] = {
      "copy", "axpy", "aypx", "dot", "nrm2", "vmul",
      "copy_fp32", "axpy_fp32", "aypx_fp32", "dot_fp32", "nrm2_fp32", "vmul_fp32",
      "axpy_p32", "aypx_p32", "dot_p32",
      "axpy_s32", "aypx_s32", "dot_s32", "nrm2_s32", "vmul_s32",
      "to_single", "to_double" };
    for (i = 0; i < 22; i++) report(b, names[i], w[i]);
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
      Problem_t *P = UFget(atoi(argv[a]));
      if (P == NULL) { failures++; continue; }
      check_spmv(names[k], P->name, &P->A);
      UFfree(P);
    }
  }
  sparse_free(&S);

  printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
