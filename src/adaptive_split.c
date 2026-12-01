/*
 * adaptive_split.c -- The split of A used by CG-adaptive, as the first part
 *                     of run_test_cg_adaptive.m.
 *
 *   f = tol_res/10 * min(share(i), share(j))   for the entry a_ij, with
 *   share = ||a_i||_1 / sqrt(n_i)               (row 1-norm / sqrt(entries))
 *
 *     A4        | A3        | A2        | A1
 *     Drop      | BF16      | FP32      | FP64
 *  0 -----------|-----------|-----------|----------- +infty   (|a_ij|)
 *               f          f/u3        f/u2           u3 = 2^-8, u2 = 2^-24
 *
 * Diagonal entries are never dropped.  Octave builds
 *     S = sparse(A1) + sparse(double(single(A2))) + sparse(round_to_bf16(A3))
 * in FP64.  Here A1, A2 and A3 are kept as three CSR matrices with values in
 * FP64, FP32 and BF16, which hold the same numbers with that storage.
 *
 * round_to_bf16 keeps the double exponent.  A value of A3 whose rounded
 * value is outside the normal FP32 range (|v| < 2^-126 or overflow) cannot
 * be stored in BF16; it is stored in A1 with its rounded value, so S is
 * still Octave's matrix.  n_k counts it in A3, as Octave's sum(m3).
 */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

enum { B1, B2, B3, B4, B1_ROUNDED };   /* B1_ROUNDED: an A3 value kept in A1 */

/* The BF16 pattern of a value rounded with round_to_bf16, if it has one */
static int to_bf16_exact(double d, uint16_t *h)
{
  float f = (float) d;
  if (!(fabsf(f) >= FLT_MIN && fabsf(f) <= FLT_MAX) || (double) f != d) return 0;
  *h = float_to_bf16(f);                 /* exact: the low 16 bits are zero */
  return 1;
}

/* Bucket of every entry of A, in CSR order */
static unsigned char *classify(const sparse_t *A, double tol_res, long long *n_k)
{
  const double   u3 = 0x1p-8;            /* BF16 */
  const double   u2 = 0x1p-24;           /* FP32 */
  int            m = A->m, i, k;
  double        *share  = xmalloc((size_t) m * sizeof(double));
  unsigned char *bucket = xmalloc((size_t) A->nnz);
  double         tol_part = tol_res / 10;

  for (i = 0; i < m; i++) {
    double rs = 0.0;                                       /* rs = full(sum(abs(A), 2));    */
    int    nr = A->rows[i + 1] - A->rows[i];               /* nr = full(sum(spones(A), 2)); */
    for (k = A->rows[i]; k < A->rows[i + 1]; k++) rs += fabs(A->values[k]);
    share[i] = rs / sqrt((double) nr);                     /* share = rs ./ sqrt(nr);       */
  }

  n_k[0] = n_k[1] = n_k[2] = n_k[3] = 0;
  for (i = 0; i < m; i++) {
    for (k = A->rows[i]; k < A->rows[i + 1]; k++) {
      int    j   = A->cols[k];
      double av  = fabs(A->values[k]);
      double f   = tol_part * fmin(share[i], share[j]);    /* f = tol_part*min(share(ri), share(ci)) */
      int    isd = (i == j);
      int    b;
      if (av <= f && !isd)  b = B4;                        /* dropped (never the diagonal) */
      else if (av <= f / u3) b = B3;                       /* BF16 */
      else if (av <= f / u2) b = B2;                       /* FP32 */
      else                   b = B1;                       /* FP64 */
      bucket[k] = (unsigned char) b;
      n_k[b]++;
    }
  }
  free(share);
  return bucket;
}

void adaptive_split(const sparse_t *A, double tol_res, adaptive_t *S)
{
  int            m = A->m, i, k;
  unsigned char *bucket = classify(A, tol_res, S->n_k);
  long long      n1 = 0, n2 = 0, n3 = 0;
  uint16_t       h = 0;

  /* Entries stored in each matrix (an A3 value without BF16 form goes to A1) */
  for (k = 0; k < A->nnz; k++) {
    if (bucket[k] == B3 && !to_bf16_exact(round_to_bf16(A->values[k]), &h)) bucket[k] = B1_ROUNDED;
    switch (bucket[k]) {
    case B1: case B1_ROUNDED: n1++; break;
    case B2: n2++; break;
    case B3: n3++; break;
    }
  }

  S->m       = m;
  S->rows_s  = NULL;  S->cols_s = NULL;  S->values_s = NULL;   /* adaptive_merge */
  S->rows1   = xmalloc((size_t) (m + 1) * sizeof(int));
  S->rows2   = xmalloc((size_t) (m + 1) * sizeof(int));
  S->rows3   = xmalloc((size_t) (m + 1) * sizeof(int));
  S->cols1   = xmalloc((size_t) n1 * sizeof(int));
  S->cols2   = xmalloc((size_t) n2 * sizeof(int));
  S->cols3   = xmalloc((size_t) n3 * sizeof(int));
  S->values1 = xmalloc((size_t) n1 * sizeof(double));
  S->values2 = xmalloc((size_t) n2 * sizeof(float));
  S->values3 = xmalloc((size_t) (n3 + 1) * sizeof(uint16_t));

  n1 = n2 = n3 = 0;
  for (i = 0; i < m; i++) {
    S->rows1[i] = (int) n1;  S->rows2[i] = (int) n2;  S->rows3[i] = (int) n3;
    for (k = A->rows[i]; k < A->rows[i + 1]; k++) {
      int    j = A->cols[k];
      double v = A->values[k];
      switch (bucket[k]) {
      case B1:      S->cols1[n1] = j;  S->values1[n1++] = v;                 break;
      case B1_ROUNDED: S->cols1[n1] = j;  S->values1[n1++] = round_to_bf16(v);  break;
      case B2:      S->cols2[n2] = j;  S->values2[n2++] = (float) v;         break;  /* double(single(v)) */
      case B3:      to_bf16_exact(round_to_bf16(v), &h);
                    S->cols3[n3] = j;  S->values3[n3++] = h;                 break;  /* round_to_bf16(v)  */
      default:      break;                                                           /* A4: dropped       */
      }
    }
  }
  S->rows1[m] = (int) n1;  S->rows2[m] = (int) n2;  S->rows3[m] = (int) n3;
  free(bucket);
}

/* S as Octave stores it: sparse(A1) + sparse(A2) + sparse(A3), i.e. the
 * three parts merged row by row in increasing column order (each column of
 * a row is in one part), with the values widened exactly to FP64. */
void adaptive_merge(adaptive_t *S)
{
  int       m = S->m, i;
  long long n = (long long) S->rows1[m] + S->rows2[m] + S->rows3[m], e = 0;

  S->rows_s   = xmalloc((size_t) (m + 1) * sizeof(int));
  S->cols_s   = xmalloc((size_t) (n > 0 ? n : 1) * sizeof(int));
  S->values_s = xmalloc((size_t) (n > 0 ? n : 1) * sizeof(double));
  S->rows_s[0] = 0;
  for (i = 0; i < m; i++) {
    int k1 = S->rows1[i], e1 = S->rows1[i + 1];
    int k2 = S->rows2[i], e2 = S->rows2[i + 1];
    int k3 = S->rows3[i], e3 = S->rows3[i + 1];
    for (;;) {
      int c1 = k1 < e1 ? S->cols1[k1] : INT_MAX;
      int c2 = k2 < e2 ? S->cols2[k2] : INT_MAX;
      int c3 = k3 < e3 ? S->cols3[k3] : INT_MAX;
      if (c1 < c2 && c1 < c3) {
        S->cols_s[e] = c1;  S->values_s[e++] = S->values1[k1++];
      } else if (c2 < c3) {
        S->cols_s[e] = c2;  S->values_s[e++] = (double) S->values2[k2++];
      } else if (c3 != INT_MAX) {
        S->cols_s[e] = c3;  S->values_s[e++] = (double) bf16_to_float(S->values3[k3++]);
      } else {
        break;
      }
    }
    S->rows_s[i + 1] = (int) e;
  }
}

void adaptive_free(adaptive_t *S)
{
  free(S->rows1);  free(S->cols1);  free(S->values1);
  free(S->rows2);  free(S->cols2);  free(S->values2);
  free(S->rows3);  free(S->cols3);  free(S->values3);
  free(S->rows_s); free(S->cols_s); free(S->values_s);
  S->rows_s = S->cols_s = NULL;  S->values_s = NULL;
}
