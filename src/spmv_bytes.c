/*
 * spmv_bytes.c -- Bytes moved by one SpMV in CSR format.
 *
 *   m      : number of rows
 *   nb     : number of buckets, numel(n_k) in Octave
 *   n_k    : number of entries in each bucket (vector of length nb)
 *   bval_k : bytes per stored value in each bucket (vector of length nb)
 *   bx, by : bytes per element of the operand and of the result
 *   x_per_nnz : true  -> every nonzero gathers its own x(j) (nnz*bx bytes)
 *               false -> the operand is read once            (m*bx bytes)
 *
 * In Octave x_per_nnz is optional (default false); in C it is always given.
 */
#include "cg_tests.h"

double spmv_bytes(int m, int nb, const long long *n_k, const int *bval_k,
                  int bx, int by, bool x_per_nnz)
{
  const int bidx = 4;               /* int32 column index */
  const int bptr = 4;               /* int32 row pointer  */
  double    vals = 0.0, x_reads = 0.0;
  int       k;

  for (k = 0; k < nb; k++) {
    vals    += (double) n_k[k] * (bval_k[k] + bidx);  /* values + column indices */
    x_reads += (double) n_k[k];
  }
  if (!x_per_nnz) x_reads = m;

  return vals
       + (double) nb * (m + 1.0) * bptr             /* row pointers (one array per bucket) */
       + x_reads * bx                               /* operand                             */
       + (double) m * by;                           /* result                              */
}
