/* util.c -- allocation, static partition shared by all kernels (and by the first touch), timer */
#include "pcg_lp.h"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

void *xalloc(size_t bytes)
{
  size_t sz = (bytes + 63) / 64 * 64;
  void *p = aligned_alloc(64, sz ? sz : 64);
  if (!p) { fprintf(stderr, "xalloc: cannot allocate %zu bytes\n", bytes); exit(1); }
  return p;
}

/* Partition of [0,n) among the threads of the current team, in blocks of PART_BLOCK elements
 * (16, or the SELL chunk size if larger), identical in every kernel and in the first-touch
 * initialization, so that each thread always works on the memory pages it touched first (NUMA
 * locality). Since PART_BLOCK is a multiple of SELL_C32 and SELL_C64, every thread's range is
 * also a whole number of SELL chunks (the last one may be partial). */
void prange(int n, int *lo, int *hi)
{
  int nt = omp_get_num_threads(), t = omp_get_thread_num();
  long nb = (n + PART_BLOCK - 1) / PART_BLOCK;
  long b0 = nb * t / nt, b1 = nb * (t + 1) / nt;
  long l = (long)PART_BLOCK * b0, h = (long)PART_BLOCK * b1;
  if (l > n) l = n;
  if (h > n) h = n;
  *lo = (int)l;  *hi = (int)h;
}

double wtime(void) { return omp_get_wtime(); }

int g_stop_l2 = 0;

int nthreads(void)
{
  int nt = 1;
#pragma omp parallel
#pragma omp single
  nt = omp_get_num_threads();
  return nt;
}
