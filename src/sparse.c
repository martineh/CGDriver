/*
 * sparse.c -- CSR helpers used by mmread, UFget and All_tests.
 *
 *   coo2csr      : triplets (I, J, V) -> CSR, like Octave's sparse(I, J, V, m, n)
 *   diag         : d = full(diag(A))
 *   sparse_free  : release a CSR matrix
 *   xmalloc      : malloc that aborts on failure
 */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

#include "cg_tests.h"

void *(xmalloc)(size_t nbytes)
{
  void *p = malloc(nbytes > 0 ? nbytes : 1);
  if (p == NULL) {
    fprintf(stderr, "xmalloc: out of memory (%zu bytes)\n", nbytes);
    exit(EXIT_FAILURE);
  }
  return p;
}

void sparse_free(sparse_t *A)
{
  if (A == NULL) return;
  free(A->rows);
  free(A->cols);
  free(A->values);
  A->rows   = NULL;
  A->cols   = NULL;
  A->values = NULL;
  A->m = A->n = A->nnz = 0;
}

/*
 * A = sparse(I, J, V, m, n) with 0-based indices.
 *
 * Same result as Octave: duplicates are summed and zero entries dropped.
 * Columns come out sorted within each row, because the triplets are first
 * bucketed by column (CSC) and then scattered into rows column by column.
 * Cost O(nz + m + n), no comparison sort.
 */
static int coo2csr_impl(int m, int n, long long nz, int own,
            const int *I, const int *J, const double *V, sparse_t *A)
{
  long long k;
  int       i, j, p, q;

  A->m = m;  A->n = n;  A->nnz = 0;
  A->rows = NULL;  A->cols = NULL;  A->values = NULL;

  if (m < 0 || n < 0 || nz < 0) return -1;
  if (nz > INT_MAX) {
    fprintf(stderr, "coo2csr: %lld entries do not fit in int indices\n", nz);
    return -1;
  }
  for (k = 0; k < nz; k++) {
    if (I[k] < 0 || I[k] >= m || J[k] < 0 || J[k] >= n) {
      fprintf(stderr, "coo2csr: entry %lld (%d, %d) out of range %d x %d\n",
              k, I[k] + 1, J[k] + 1, m, n);
      return -1;
    }
  }

  /* 1. Bucket by column (CSC): colptr, crow, cval */
  int    *colptr = xmalloc((size_t)(n + 1) * sizeof(int));
  int    *crow   = xmalloc((size_t) nz * sizeof(int));
  double *cval   = xmalloc((size_t) nz * sizeof(double));
  for (j = 0; j <= n; j++) colptr[j] = 0;
  for (k = 0; k < nz; k++) colptr[J[k] + 1]++;
  for (j = 0; j < n; j++)  colptr[j + 1] += colptr[j];
  {
    int *next = xmalloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    for (j = 0; j < n; j++) next[j] = colptr[j];
    for (k = 0; k < nz; k++) {
      p = next[J[k]]++;
      crow[p] = I[k];
      cval[p] = V[k];
    }
    free(next);
  }

  /* The triplets are not needed any more: free them now if they are ours */
  if (own) { free((void *) I);  free((void *) J);  free((void *) V); }

  /* 2. Scatter columns, in increasing order, into rows (CSR) */
  int    *rows   = xmalloc((size_t)(m + 1) * sizeof(int));
  int    *cols   = xmalloc((size_t) nz * sizeof(int));
  double *values = xmalloc((size_t) nz * sizeof(double));
  for (i = 0; i <= m; i++) rows[i] = 0;
  for (p = 0; p < (int) nz; p++) rows[crow[p] + 1]++;
  for (i = 0; i < m; i++)  rows[i + 1] += rows[i];
  {
    int *next = xmalloc((size_t)(m > 0 ? m : 1) * sizeof(int));
    for (i = 0; i < m; i++) next[i] = rows[i];
    for (j = 0; j < n; j++) {
      for (p = colptr[j]; p < colptr[j + 1]; p++) {
        q = next[crow[p]]++;
        cols[q]   = j;
        values[q] = cval[p];
      }
    }
    free(next);
  }
  free(colptr);  free(crow);  free(cval);

  /* 3. Sum duplicates (adjacent now) and drop zeros, compacting in place */
  int nnz = 0, start = 0;
  for (i = 0; i < m; i++) {
    int end = rows[i + 1];
    p = start;
    rows[i] = nnz;
    while (p < end) {
      j = cols[p];
      double v = values[p++];
      while (p < end && cols[p] == j) v += values[p++];
      if (v != 0.0) {
        cols[nnz]   = j;
        values[nnz] = v;
        nnz++;
      }
    }
    start = end;
  }
  rows[m] = nnz;

  A->nnz    = nnz;
  A->rows   = rows;
  A->cols   = cols;
  A->values = values;
  return 0;
}

/* d = full(diag(A)) -- zero where the diagonal entry is not stored */
void diag(const sparse_t *A, double *d)
{
  int i, k;
  int mn = (A->m < A->n) ? A->m : A->n;

  for (i = 0; i < mn; i++) {
    d[i] = 0.0;
    for (k = A->rows[i]; k < A->rows[i + 1]; k++) {
      if (A->cols[k] == i) { d[i] = A->values[k]; break; }
    }
  }
}

/* coo2csr: the triplets stay with the caller */
int coo2csr(int m, int n, long long nz,
            const int *I, const int *J, const double *V, sparse_t *A)
{
  return coo2csr_impl(m, n, nz, 0, I, J, V, A);
}

/* coo2csr_own: the same, but I, J and V are freed as soon as they are no
 * longer needed (on success; on failure they are left to the caller).  It
 * lowers the peak memory of reading a matrix from about 40 to about 28
 * bytes per entry.                                                         */
int coo2csr_own(int m, int n, long long nz, int *I, int *J, double *V, sparse_t *A)
{
  return coo2csr_impl(m, n, nz, 1, I, J, V, A);
}
