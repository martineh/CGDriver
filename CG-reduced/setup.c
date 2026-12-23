/*
 * setup.c -- MatrixMarket input, Jacobi scaling, OpenFOAM stopping threshold, stored operators,
 *            and the final FP64 check. Nothing here is part of the timed solve, except that the
 *            time of the FP64 computation of r0, s and R0 is recorded (problem.t_r0).
 */
#include "pcg_lp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <omp.h>

/* ------------------------------------------------------------------ input */

static char *slurp(const char *file, size_t *len)
{
  FILE *f = fopen(file, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", file); exit(1); }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  char *buf = malloc((size_t)sz + 1);
  if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
    fprintf(stderr, "cannot read %s\n", file); exit(1);
  }
  buf[sz] = '\0';
  fclose(f);
  *len = (size_t)sz;
  return buf;
}

typedef struct { int coord, symmetric, pattern; } mmhdr;

/* parses the banner and skips comments; returns a pointer to the size line */
static char *mm_header(char *buf, mmhdr *h, const char *file)
{
  if (strncmp(buf, "%%MatrixMarket", 14) != 0) {
    fprintf(stderr, "%s: not a MatrixMarket file\n", file); exit(1);
  }
  char *eol = strchr(buf, '\n');
  char line[256] = {0};
  size_t l = eol ? (size_t)(eol - buf) : strlen(buf);
  if (l > 255) l = 255;
  for (size_t i = 0; i < l; i++) line[i] = (char)tolower((unsigned char)buf[i]);
  h->coord     = strstr(line, "coordinate") != NULL;
  h->symmetric = strstr(line, "symmetric") != NULL;
  h->pattern   = strstr(line, "pattern") != NULL;
  if (strstr(line, "complex")) { fprintf(stderr, "%s: complex not supported\n", file); exit(1); }
  char *p = eol ? eol + 1 : buf + strlen(buf);
  while (*p == '%') {                      /* comment lines */
    char *e = strchr(p, '\n');
    p = e ? e + 1 : p + strlen(p);
  }
  return p;
}

static int cmp_dummy;   /* (keeps some compilers quiet about unused statics) */

csr64 *read_matrix(const char *file)
{
  size_t len;
  char *buf = slurp(file, &len);
  mmhdr h;
  char *p = mm_header(buf, &h, file);
  if (!h.coord) { fprintf(stderr, "%s: the matrix must be in coordinate format\n", file); exit(1); }
  long m = strtol(p, &p, 10), nc = strtol(p, &p, 10), ne = strtol(p, &p, 10);
  if (m != nc || m <= 0) { fprintf(stderr, "%s: matrix not square\n", file); exit(1); }
  int n = (int)m;

  int    *I = malloc(sizeof(int) * (size_t)ne);
  int    *J = malloc(sizeof(int) * (size_t)ne);
  double *V = malloc(sizeof(double) * (size_t)ne);
  for (long k = 0; k < ne; k++) {
    I[k] = (int)strtol(p, &p, 10) - 1;
    J[k] = (int)strtol(p, &p, 10) - 1;
    V[k] = h.pattern ? 1.0 : strtod(p, &p);
  }
  free(buf);

  /* CSR with the symmetric part expanded */
  csr64 *A = malloc(sizeof(csr64));
  A->n  = n;
  A->rp = calloc((size_t)n + 1, sizeof(int));
  for (long k = 0; k < ne; k++) {
    A->rp[I[k] + 1]++;
    if (h.symmetric && I[k] != J[k]) A->rp[J[k] + 1]++;
  }
  for (int i = 0; i < n; i++) A->rp[i + 1] += A->rp[i];
  int64_t nnz = A->rp[n];
  A->ci  = malloc(sizeof(int) * (size_t)nnz);
  A->val = malloc(sizeof(double) * (size_t)nnz);
  int *pos = malloc(sizeof(int) * (size_t)n);
  memcpy(pos, A->rp, sizeof(int) * (size_t)n);
  for (long k = 0; k < ne; k++) {
    int i = I[k], j = J[k];
    A->ci[pos[i]] = j;  A->val[pos[i]++] = V[k];
    if (h.symmetric && i != j) { A->ci[pos[j]] = i;  A->val[pos[j]++] = V[k]; }
  }
  free(pos); free(I); free(J); free(V);

  /* sort each row by column and sum duplicates */
  int64_t out = 0;
  int start = 0;
  for (int i = 0; i < n; i++) {
    int k0 = start, k1 = A->rp[i + 1];
    for (int k = k0 + 1; k < k1; k++) {           /* insertion sort: rows are short */
      int c = A->ci[k]; double v = A->val[k]; int t = k - 1;
      while (t >= k0 && A->ci[t] > c) { A->ci[t + 1] = A->ci[t]; A->val[t + 1] = A->val[t]; t--; }
      A->ci[t + 1] = c; A->val[t + 1] = v;
    }
    int64_t rowstart = out;
    for (int k = k0; k < k1; k++) {
      if (out > rowstart && A->ci[out - 1] == A->ci[k]) A->val[out - 1] += A->val[k];
      else { A->ci[out] = A->ci[k]; A->val[out] = A->val[k]; out++; }
    }
    start = k1;
    A->rp[i + 1] = (int)out;
  }
  A->nnz = out;
  (void)cmp_dummy;
  return A;
}

double *read_vector(const char *file, int n)
{
  double *x = calloc((size_t)n, sizeof(double));
  if (!file || !file[0] || strcmp(file, "-") == 0) return x;      /* zero vector */
  size_t len;
  char *buf = slurp(file, &len);
  mmhdr h;
  char *p = mm_header(buf, &h, file);
  long m = strtol(p, &p, 10), nc = strtol(p, &p, 10);
  if (h.coord) {
    long ne = strtol(p, &p, 10);
    if (m * nc != n) { fprintf(stderr, "%s: size %ldx%ld does not match n = %d\n", file, m, nc, n); exit(1); }
    for (long k = 0; k < ne; k++) {
      long i = strtol(p, &p, 10) - 1, j = strtol(p, &p, 10) - 1;
      x[i + j * m] = strtod(p, &p);
    }
  } else {
    if (m * nc != n) { fprintf(stderr, "%s: size %ldx%ld does not match n = %d\n", file, m, nc, n); exit(1); }
    for (long k = 0; k < n; k++) x[k] = strtod(p, &p);
  }
  free(buf);
  return x;
}

/* ------------------------------------------------------------------ FP64 helpers */

void spmv_csr64(const csr64 *A, const double *x, double *y)
{
#pragma omp parallel
  {
    int lo, hi;
    prange(A->n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      double s = 0.0;
      for (int k = A->rp[i]; k < A->rp[i + 1]; k++) s += A->val[k] * x[A->ci[k]];
      y[i] = s;
    }
  }
}

static double diag_of(const csr64 *A, int i)
{
  for (int k = A->rp[i]; k < A->rp[i + 1]; k++) if (A->ci[k] == i) return A->val[k];
  return 0.0;
}

/* ------------------------------------------------------------------ problem */

/* matrix-dependent part: D_A^{-1/2} and the M-matrix classification */
static void classify_matrix(const csr64 *A, problem *P)
{
  int n = A->n;
  P->dh = malloc(sizeof(double) * (size_t)n);

  /* diagonal, M-matrix check (off-diagonals <= 0, row sums >= 0 up to rounding) */
  int mm = 1;
  double minrs = 0.0;
  for (int i = 0; i < n; i++) {
    double d = diag_of(A, i), rs = 0.0, ra = 0.0;
    if (!(d > 0.0)) { fprintf(stderr, "row %d: diagonal %g is not positive\n", i, d); exit(1); }
    P->dh[i] = 1.0 / sqrt(d);
    for (int k = A->rp[i]; k < A->rp[i + 1]; k++) {
      rs += A->val[k];  ra += fabs(A->val[k]);
      if (A->ci[k] != i && A->val[k] > 0.0) mm = 0;
    }
    double rel = rs / ra;
    if (rel < minrs) minrs = rel;
  }
  if (minrs < -1e-10) mm = 0;
  P->is_mmatrix = mm;
}

/* right-hand-side-dependent part: needs P->b, P->x0, P->dh; sets bh, s, R0, thr, relres0 */
static void rhs_part(const csr64 *A, double tol, double relTol, problem *P)
{
  int n = A->n;
  P->tol = tol;  P->relTol = relTol;
  P->bh = malloc(sizeof(double) * (size_t)n);

  /* what OpenFOAM computes before iterating (FP64): r0, s, R0 */
  double *Ax0 = malloc(sizeof(double) * (size_t)n);
  double *rsum = malloc(sizeof(double) * (size_t)n);
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int k = A->rp[i]; k < A->rp[i + 1]; k++) s += A->val[k];
    rsum[i] = s;                                  /* A*ones (A*x_ref = mean(x0)*rsum) */
  }
  double t0 = wtime();
  spmv_csr64(A, P->x0, Ax0);
  double sx = 0.0;
#pragma omp parallel for reduction(+:sx) schedule(static)
  for (int i = 0; i < n; i++) sx += P->x0[i];
  double xm = sx / n, s1 = 0.0, s2 = 0.0, r1 = 0.0, r2 = 0.0, b2 = 0.0;
#pragma omp parallel for reduction(+:s1,s2,r1,r2,b2) schedule(static)
  for (int i = 0; i < n; i++) {
    double axr = xm * rsum[i], r = P->b[i] - Ax0[i];
    s1 += fabs(Ax0[i] - axr);
    s2 += fabs(P->b[i] - axr);
    r1 += fabs(r);  r2 += r * r;  b2 += P->b[i] * P->b[i];
    P->bh[i] = P->dh[i] * r;
  }
  P->t_r0 = wtime() - t0;
  P->s  = s1 + s2 + 1e-20;                        /* SMALL as in OpenFOAM */
  P->R0 = r1 / P->s;
  if (tol >= relTol * P->R0) { P->thr = tol * P->s;              P->branch = "tol"; }
  else                       { P->thr = relTol * P->R0 * P->s;   P->branch = "relTol"; }
  P->relres0 = sqrt(r2 / b2);
  free(Ax0); free(rsum);
}

void setup_matrix(const csr64 *A, problem *Pm)
{
  Pm->n = A->n;
  classify_matrix(A, Pm);
}

void setup_problem(const csr64 *A, const char *rhs, const char *x0f, double tol, double relTol,
                   problem *P)
{
  int n = A->n;
  P->n = n;
  P->b  = read_vector(rhs, n);
  P->x0 = read_vector(x0f, n);
  classify_matrix(A, P);
  rhs_part(A, tol, relTol, P);
}

void setup_problem_rhs(const csr64 *A, const problem *Pm, const double *b, double tol,
                       double relTol, problem *P)
{
  int n = A->n;
  P->n  = n;
  P->b  = malloc(sizeof(double) * (size_t)n);
  memcpy(P->b, b, sizeof(double) * (size_t)n);
  P->x0 = calloc((size_t)n, sizeof(double));      /* x0 = 0 */
  P->dh = Pm->dh;                                 /* shared, not copied */
  P->is_mmatrix = Pm->is_mmatrix;
  rhs_part(A, tol, relTol, P);
}

/* ------------------------------------------------------------------ stored operators */

/* row pointers of the off-diagonal part */
static int *offdiag_rp(const csr64 *A, int64_t *nnz)
{
  int n = A->n;
  int *rp = xalloc(sizeof(int) * ((size_t)n + 1));
  rp[0] = 0;
  for (int i = 0; i < n; i++) {
    int c = 0;
    for (int k = A->rp[i]; k < A->rp[i + 1]; k++) if (A->ci[k] != i) c++;
    rp[i + 1] = rp[i] + c;
  }
  *nnz = rp[n];
  return rp;
}

/* Scaled entry ah_ij = a_ij * (dh_i*dh_j): exactly symmetric, since dh_i*dh_j = dh_j*dh_i. */
static inline double ahat(double a, const double *dh, int i, int j) { return a * (dh[i] * dh[j]); }

void build_op64(const csr64 *A, const problem *P, op64 *O)
{
  int n = A->n;
  O->n  = n;
  O->rp = offdiag_rp(A, &O->nnz);
  O->ci = xalloc(sizeof(int) * (size_t)O->nnz);
  O->val  = xalloc(sizeof(double) * (size_t)O->nnz);
  O->diag = xalloc(sizeof(double) * (size_t)n);
  O->invd = xalloc(sizeof(double) * (size_t)n);
  O->fmt = FMT_CSR;  O->C = 0;  O->sigma = 1;  O->nchunks = 0;  O->nstored = O->nnz;
  O->cp = NULL;  O->perm = NULL;
#pragma omp parallel
  {
    int lo, hi;
    prange(n, &lo, &hi);                         /* first touch by the owning thread */
    for (int i = lo; i < hi; i++) {
      int o = O->rp[i];
      for (int k = A->rp[i]; k < A->rp[i + 1]; k++) {
        int j = A->ci[k];
        double v = ahat(A->val[k], P->dh, i, j);
        if (j == i) O->diag[i] = v;
        else { O->ci[o] = j;  O->val[o] = v;  o++; }
      }
      O->invd[i] = 1.0 / O->diag[i];
    }
  }
}

/* float(x) rounded upward */
static float round_up_f32(double x)
{
  float f = (float)x;
  if ((double)f < x) f = nextafterf(f, INFINITY);
  return f;
}

/*
 * FP32 family. f16vals = 0: FP32 off-diagonal entries and diagonal (PCG_FP32).
 * f16vals = 1: FP16 off-diagonal entries (round to nearest; |ah_ij| < 1, so no overflow) and
 * FP32 diagonal 1 + c_i with
 *   - the row-sum-preserving compensation c_i = -(sum_j e_ij v_j)/v_i, v = D_A^{1/2} ones,
 *     if A is an M-matrix (A~ v = Ah v; (1-u)Ah <= A~ <= (1+u)Ah), rounded to nearest, or
 *   - the diagonal correction c_i = sum_j |e_ij|, rounded upward (A~ >= Ah), otherwise.
 * eps_inf returns ||A~ - Ah||_inf.
 */
void build_op32(const csr64 *A, const problem *P, int f16vals, op32 *O, double *eps_inf)
{
  int n = A->n;
  O->n  = n;
  O->rp = offdiag_rp(A, &O->nnz);
  O->ci = xalloc(sizeof(int) * (size_t)O->nnz);
  O->vtype = f16vals ? VAL_F16 : VAL_F32;
  O->val  = xalloc((f16vals ? sizeof(f16) : sizeof(float)) * (size_t)O->nnz);
  O->diag = xalloc(sizeof(float) * (size_t)n);
  O->invd = xalloc(sizeof(float) * (size_t)n);
  O->fmt = FMT_CSR;  O->C = 0;  O->sigma = 1;  O->nchunks = 0;  O->nstored = O->nnz;
  O->cp = NULL;  O->perm = NULL;
  float *vf = (float *)O->val;
  f16   *vh = (f16 *)O->val;
  int rs = P->is_mmatrix;
  double eps = 0.0;
#pragma omp parallel reduction(max:eps)
  {
    int lo, hi;
    prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) {
      int o = O->rp[i];
      double aii = 0.0, csum = 0.0, eabs = 0.0;
      double vi = 1.0 / P->dh[i];                           /* v_i = sqrt(a_ii) */
      for (int k = A->rp[i]; k < A->rp[i + 1]; k++) {
        int j = A->ci[k];
        double v = ahat(A->val[k], P->dh, i, j);
        if (j == i) { aii = v; continue; }
        O->ci[o] = j;
        double e;
        if (f16vals) { vh[o] = (f16)v;   e = (double)vh[o] - v; }
        else         { vf[o] = (float)v; e = (double)vf[o] - v; }
        eabs += fabs(e);
        csum += rs ? e * (1.0 / P->dh[j]) : fabs(e);
        o++;
      }
      double d;
      if (!f16vals)  d = (double)(O->diag[i] = (float)aii);
      else if (rs)   d = (double)(O->diag[i] = (float)(aii - csum / vi));
      else           d = (double)(O->diag[i] = round_up_f32(aii + csum));
      O->invd[i] = (float)(1.0 / d);
      double ei = eabs + fabs(d - aii);
      if (ei > eps) eps = ei;
    }
  }
  if (eps_inf) *eps_inf = eps;
}

void free_op64(op64 *O)
{
  free(O->rp); free(O->ci); free(O->val); free(O->diag); free(O->invd); free(O->cp); free(O->perm);
}
void free_op32(op32 *O)
{
  free(O->rp); free(O->ci); free(O->val); free(O->diag); free(O->invd); free(O->cp); free(O->perm);
}

/* ------------------------------------------------------------------ SELL-C-sigma */

/*
 * Layout shared by op32_to_sell and op64_to_sell (esize = bytes per stored value):
 *  1. perm: within each window of sigma consecutive rows, rows sorted by decreasing number of
 *     off-diagonal entries (stable, so sigma = 1 or equal lengths keep the original order).
 *     iperm is its inverse. The operator becomes P A P^T: row i of the new operator is row
 *     perm[i] of the old one, and a column index j becomes iperm[j].
 *  2. chunk b holds rows b*C ... b*C+C-1 (the last chunk may be partial); its length is the
 *     longest of its rows; cp[b+1] = cp[b] + C * length.
 *  3. entry j of row r = b*C + s is stored at cp[b] + j*C + s. Padding (j >= length of the row,
 *     or rows >= n in the last chunk) has value 0 and column index min(r, n-1), i.e. the row's
 *     own index, so that the padded gather stays in a cache line the kernel reads anyway.
 *  4. the chunks are filled in parallel with the partition of prange (whole chunks per
 *     thread), so each thread first-touches the chunks its SpMV will read.
 */
static void sell_layout(int n, const int *rp, int C, int sigma, int **perm_out, int **iperm_out,
                        int64_t **cp_out, int *nchunks_out)
{
  int *perm = malloc(sizeof(int) * (size_t)n), *iperm = malloc(sizeof(int) * (size_t)n);
  for (int i = 0; i < n; i++) perm[i] = i;
  if (sigma > 1) {
    /* counting sort by length (descending) inside each window: stable */
    int maxlen = 0;
    for (int i = 0; i < n; i++) { int l = rp[i + 1] - rp[i]; if (l > maxlen) maxlen = l; }
    int *cnt = malloc(sizeof(int) * (size_t)(maxlen + 2));
    for (int w0 = 0; w0 < n; w0 += sigma) {
      int w1 = w0 + sigma < n ? w0 + sigma : n;
      for (int l = 0; l <= maxlen + 1; l++) cnt[l] = 0;
      for (int i = w0; i < w1; i++) cnt[maxlen - (rp[i + 1] - rp[i]) + 1]++;
      for (int l = 1; l <= maxlen + 1; l++) cnt[l] += cnt[l - 1];
      for (int i = w0; i < w1; i++) perm[w0 + cnt[maxlen - (rp[i + 1] - rp[i])]++] = i;
    }
    free(cnt);
  }
  for (int i = 0; i < n; i++) iperm[perm[i]] = i;
  int nchunks = (n + C - 1) / C;
  int64_t *cp = xalloc(sizeof(int64_t) * ((size_t)nchunks + 1));
  cp[0] = 0;
  for (int b = 0; b < nchunks; b++) {
    int len = 0;
    for (int s = 0; s < C && b * C + s < n; s++) {
      int r = perm[b * C + s], l = rp[r + 1] - rp[r];
      if (l > len) len = l;
    }
    cp[b + 1] = cp[b] + (int64_t)C * len;
  }
  *perm_out = perm;  *iperm_out = iperm;  *cp_out = cp;  *nchunks_out = nchunks;
}

void op32_to_sell(op32 *O, int sigma)
{
  const int n = O->n, C = SELL_C32;
  if (sigma < 1) sigma = 1;
  int *perm, *iperm, nchunks;
  int64_t *cp;
  sell_layout(n, O->rp, C, sigma, &perm, &iperm, &cp, &nchunks);
  const int64_t ns = cp[nchunks];
  const int vh = O->vtype == VAL_F16;
  int *ci = xalloc(sizeof(int) * (size_t)(ns > 0 ? ns : 1));
  void *val = xalloc((vh ? sizeof(f16) : sizeof(float)) * (size_t)(ns > 0 ? ns : 1));
  float *diag = xalloc(sizeof(float) * (size_t)n), *invd = xalloc(sizeof(float) * (size_t)n);
  const float *vf = (const float *)O->val;  const f16 *vhs = (const f16 *)O->val;
  float *nvf = (float *)val;  f16 *nvh = (f16 *)val;
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) { diag[i] = O->diag[perm[i]];  invd[i] = O->invd[perm[i]]; }
    int b0 = lo / C, b1 = (hi + C - 1) / C;
    if (lo >= hi) b1 = b0;
    for (int b = b0; b < b1; b++) {
      const int len = (int)((cp[b + 1] - cp[b]) / C);
      for (int s = 0; s < C; s++) {
        const int r = b * C + s;                         /* new row */
        const int pad = r < n ? r : n - 1;
        int k0 = 0, l = 0;
        if (r < n) { k0 = O->rp[perm[r]];  l = O->rp[perm[r] + 1] - k0; }
        for (int j = 0; j < len; j++) {
          const int64_t q = cp[b] + (int64_t)j * C + s;
          if (j < l) {
            ci[q] = iperm[O->ci[k0 + j]];
            if (vh) nvh[q] = vhs[k0 + j]; else nvf[q] = vf[k0 + j];
          } else {
            ci[q] = pad;
            if (vh) nvh[q] = (f16)0.0f; else nvf[q] = 0.0f;
          }
        }
      }
    }
  }
  free(O->rp); free(O->ci); free(O->val); free(O->diag); free(O->invd);
  O->rp = NULL;  O->ci = ci;  O->val = val;  O->diag = diag;  O->invd = invd;
  O->fmt = FMT_SELL;  O->C = C;  O->sigma = sigma;  O->nchunks = nchunks;  O->nstored = ns;
  O->cp = cp;
  free(iperm);
  if (sigma > 1) O->perm = perm; else { free(perm); O->perm = NULL; }
}

void op64_to_sell(op64 *O, int sigma)
{
  const int n = O->n, C = SELL_C64;
  if (sigma < 1) sigma = 1;
  int *perm, *iperm, nchunks;
  int64_t *cp;
  sell_layout(n, O->rp, C, sigma, &perm, &iperm, &cp, &nchunks);
  const int64_t ns = cp[nchunks];
  int *ci = xalloc(sizeof(int) * (size_t)(ns > 0 ? ns : 1));
  double *val = xalloc(sizeof(double) * (size_t)(ns > 0 ? ns : 1));
  double *diag = xalloc(sizeof(double) * (size_t)n), *invd = xalloc(sizeof(double) * (size_t)n);
#pragma omp parallel
  {
    int lo, hi; prange(n, &lo, &hi);
    for (int i = lo; i < hi; i++) { diag[i] = O->diag[perm[i]];  invd[i] = O->invd[perm[i]]; }
    int b0 = lo / C, b1 = (hi + C - 1) / C;
    if (lo >= hi) b1 = b0;
    for (int b = b0; b < b1; b++) {
      const int len = (int)((cp[b + 1] - cp[b]) / C);
      for (int s = 0; s < C; s++) {
        const int r = b * C + s;
        const int pad = r < n ? r : n - 1;
        int k0 = 0, l = 0;
        if (r < n) { k0 = O->rp[perm[r]];  l = O->rp[perm[r] + 1] - k0; }
        for (int j = 0; j < len; j++) {
          const int64_t q = cp[b] + (int64_t)j * C + s;
          if (j < l) { ci[q] = iperm[O->ci[k0 + j]];  val[q] = O->val[k0 + j]; }
          else       { ci[q] = pad;                   val[q] = 0.0; }
        }
      }
    }
  }
  free(O->rp); free(O->ci); free(O->val); free(O->diag); free(O->invd);
  O->rp = NULL;  O->ci = ci;  O->val = val;  O->diag = diag;  O->invd = invd;
  O->fmt = FMT_SELL;  O->C = C;  O->sigma = sigma;  O->nchunks = nchunks;  O->nstored = ns;
  O->cp = cp;
  free(iperm);
  if (sigma > 1) O->perm = perm; else { free(perm); O->perm = NULL; }
}

/* x = x0 + D^{-1/2} ch, R = ||b - A x||_1 / s, relres = ||b - A x||_2 / ||b||_2 (FP64) */
void final_check(const csr64 *A, const problem *P, const double *ch, double *R, double *relres)
{
  int n = A->n;
  double *x = malloc(sizeof(double) * (size_t)n), *y = malloc(sizeof(double) * (size_t)n);
  for (int i = 0; i < n; i++) x[i] = P->x0[i] + P->dh[i] * ch[i];
  spmv_csr64(A, x, y);
  double r1 = 0.0, r2 = 0.0, b2 = 0.0;
  for (int i = 0; i < n; i++) {
    double r = P->b[i] - y[i];
    r1 += fabs(r);  r2 += r * r;  b2 += P->b[i] * P->b[i];
  }
  *R = r1 / P->s;
  *relres = sqrt(r2 / b2);
  free(x); free(y);
}
