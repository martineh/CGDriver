/*
 * pcg_lp.h -- low-precision PCG solvers for the OpenFOAM pressure systems (3DCavity, DrivAerB10)
 *
 * Solvers (all on the Jacobi-scaled correction system Ah*c = D^{-1/2} r0, see setup.c):
 *   PCG_FP64        FP64 matrix, vectors and arithmetic (reference)
 *   PCG_FP32        FP32 matrix, vectors and arithmetic (baseline)
 *   PCG_FP32_p16    FP32 matrix; the SpMV gathers from an FP16 copy of p (power-of-two scaling)
 *   PCG_U16RS       FP16 off-diagonal entries + FP32 diagonal with row-sum-preserving compensation
 *   PCG_U16RS_p16   both
 * each one unfused (one pass per vector operation) or fused (three passes per iteration),
 * with scalar kernels (kernels_scalar.c) or Arm SVE2 kernels (kernels_sve.c, vector-length
 * agnostic; 512 bits on the target).
 *
 * Storage of the off-diagonal entries, plus a separate diagonal vector, for all solvers:
 *   CSR         int32 row pointers and column indices
 *   SELL-C-sigma rows grouped in chunks of C consecutive rows, each chunk padded to its longest
 *               row and stored column by column (C values of the j-th entry of every row, then
 *               the (j+1)-th, ...), so that one vector instruction processes one entry of C rows.
 *               C = vector length / element size, fixed at compile time from VLEN (Makefile):
 *               SELL_C32 = VLEN/32 for the FP32 family, SELL_C64 = VLEN/64 for FP64. Within
 *               windows of sigma rows, rows are sorted by decreasing length (sigma = 1: no
 *               sorting); the sorting is applied as a symmetric permutation P A P^T, so the
 *               solvers work in the permuted numbering and only the right-hand side, the weights
 *               and the solution are permuted, once per solve, outside the timed region.
 */
#ifndef PCG_LP_H
#define PCG_LP_H

#include <stdint.h>
#include <stddef.h>

typedef _Float16 f16;

/* ------------------------------------------------------------------ SELL-C-sigma */
#ifndef SELL_VLEN
#define SELL_VLEN 512                 /* vector length in bits (Makefile: VLEN=...) */
#endif
#define SELL_C32 (SELL_VLEN / 32)     /* rows per chunk, FP32 family */
#define SELL_C64 (SELL_VLEN / 64)     /* rows per chunk, FP64 solver */
/* block of the static partition (util.c): a multiple of both chunk sizes and of 16 elements */
#define PART_BLOCK (SELL_C32 > 16 ? SELL_C32 : 16)

enum { FMT_CSR = 0, FMT_SELL = 1 };

/* ------------------------------------------------------------------ matrices */

/* Full matrix in CSR, FP64 (as read; used for r0, s and the final check) */
typedef struct {
  int     n;
  int64_t nnz;
  int    *rp;      /* n+1 */
  int    *ci;      /* nnz */
  double *val;     /* nnz */
} csr64;

enum { VAL_F64 = 0, VAL_F32 = 1, VAL_F16 = 2 };

/* Stored operator of the FP32 family: off-diagonal CSR (FP32 or FP16 values) + FP32 diagonal */
typedef struct {
  int     n;
  int64_t nnz;     /* off-diagonal entries */
  int    *rp;
  int    *ci;
  int     vtype;   /* VAL_F32 or VAL_F16 */
  void   *val;     /* float* or f16* */
  float  *diag;
  float  *invd;    /* 1/diag (Jacobi), FP32 */
  /* storage format; for SELL, rp is NULL and ci/val hold the chunks (see the header comment) */
  int      fmt;      /* FMT_CSR or FMT_SELL */
  int      C;        /* SELL: rows per chunk (SELL_C32) */
  int      sigma;    /* SELL: sorting window (1 = no sorting) */
  int      nchunks;  /* SELL: ceil(n / C) */
  int64_t  nstored;  /* stored off-diagonal entries (SELL: including padding) */
  int64_t *cp;       /* SELL: nchunks+1 offsets of the chunks in ci/val (elements) */
  int     *perm;     /* SELL with sigma > 1: perm[new row] = original row; NULL otherwise */
} op32;

/* Stored operator of the FP64 solver */
typedef struct {
  int     n;
  int64_t nnz;
  int    *rp;
  int    *ci;
  double *val;
  double *diag;
  double *invd;
  int      fmt, C, sigma, nchunks;   /* as in op32, with C = SELL_C64 */
  int64_t  nstored;
  int64_t *cp;
  int     *perm;
} op64;

/* ------------------------------------------------------------------ problem */

typedef struct {
  int     n;
  double *b, *x0;          /* original variables (FP64) */
  double *dh;              /* D_A^{-1/2} */
  double *bh;              /* scaled rhs of the correction system, D^{-1/2} (b - A x0) */
  double  s, R0, thr;      /* OpenFOAM normalization, initial residual, threshold on ||b-Ax||_1 */
  double  tol, relTol;
  const char *branch;      /* "tol" or "relTol" */
  double  relres0;         /* ||r0||_2 / ||b||_2 */
  int     is_mmatrix;      /* off-diagonals <= 0 and row sums >= 0 (to rounding) */
  double  t_r0;            /* time of the FP64 computation of r0, s, R0 (what OpenFOAM does anyway) */
} problem;

/* ------------------------------------------------------------------ kernels */

/* FP32 family. invd == NULL means no Jacobi step (M = I). Reductions are returned in double. */
typedef struct {
  const char *name;
  /* y = A*x, x FP32 (xh == NULL) or FP16 (x == NULL); if gamma != NULL, gamma = x'*y (fused) */
  void   (*spmv)(const op32 *A, const float *x, const f16 *xh, float *y, double *gamma);
  /* unfused vector operations */
  double (*dot)(int n, const float *a, const float *b);
  double (*dot_h)(int n, const float *a, const f16 *h);
  void   (*mul)(int n, const float *a, const float *b, float *z);           /* z = a.*b */
  void   (*xpby)(int n, const float *z, float beta, float *p);              /* p = z + beta*p */
  void   (*axpy)(int n, float a, const float *x, float *y);                 /* y += a*x */
  void   (*axpy_h)(int n, float a, const f16 *h, float *y);                 /* y += a*h */
  double (*norm1w)(int n, const float *w, const float *r);                  /* sum w_i |r_i| */
  float  (*maxabs)(int n, const float *p);
  void   (*cvt_h)(int n, const float *p, float scale, f16 *h);              /* h = fl16(scale*p) */
  void   (*copy_zero)(int n, const float *b, float *r, float *c);           /* r = b, c = 0 */
  /* fused kernels */
  /* K0: c = 0, r = b, p = invd.*r, rho = r'*p, nu = sum w|r|, pmax = max|p| (if pmax != NULL) */
  void   (*k0)(int n, const float *b, const float *invd, const float *w, float *c, float *r,
               float *p, double *rho, double *nu, float *pmax);
  /* K2: c += alpha*d, r -= alpha*q, with d = p (h == NULL) or h; rho = r'*(invd.*r),
         nu = sum w|r|, tmax = max|invd.*r| (if tmax != NULL) */
  void   (*k2)(int n, float alpha, float *c, const float *p, const f16 *h, float *r,
               const float *q, const float *invd, const float *w, double *rho, double *nu,
               float *tmax);
  /* K3: p = invd.*r + beta*p; if h != NULL: h = fl16(scale*p), sigma = r'*h, pmax = max|p| */
  void   (*k3)(int n, float beta, const float *r, const float *invd, float *p, f16 *h,
               float scale, double *sigma, float *pmax);
} kern32;

/* FP64 solver */
typedef struct {
  const char *name;
  void   (*spmv)(const op64 *A, const double *x, double *y, double *gamma);
  double (*dot)(int n, const double *a, const double *b);
  void   (*mul)(int n, const double *a, const double *b, double *z);
  void   (*xpby)(int n, const double *z, double beta, double *p);
  void   (*axpy)(int n, double a, const double *x, double *y);
  double (*norm1w)(int n, const double *w, const double *r);
  void   (*copy_zero)(int n, const double *b, double *r, double *c);
  void   (*k0)(int n, const double *b, const double *invd, const double *w, double *c,
               double *r, double *p, double *rho, double *nu);
  void   (*k2)(int n, double alpha, double *c, const double *p, double *r, const double *q,
               const double *invd, const double *w, double *rho, double *nu);
  void   (*k3)(int n, double beta, const double *r, const double *invd, double *p);
} kern64;

extern const kern32 kern32_scalar;
extern const kern64 kern64_scalar;
#ifdef USE_SVE
extern const kern32 kern32_sve;
extern const kern64 kern64_sve;
#endif

/* ------------------------------------------------------------------ solvers */

typedef struct {
  int    fused;
  int    p16;          /* FP16 copy of p in the SpMV (FP32 family only) */
  int    jacobi;       /* apply the Jacobi step (1/diag of the stored operator) */
  double margin;       /* stop at margin*thr (recursive residual) */
  int    maxit;
} solver_opts;

typedef struct {
  int    iter;
  int    breakdown;
  int    converged;    /* recursive residual below margin*thr */
  double nu;           /* final recursive L1 residual (original variables) */
  double bytes;        /* bytes moved (model: compulsory traffic, operand of the SpMV read once) */
  double t;            /* solve time (s) */
} solver_stats;

/* workspace: all vectors allocated (and first-touched) once, outside the solvers */
typedef struct {
  int    n;
  float *c, *r, *z, *p, *q, *w, *bh;
  f16   *h;
} work32;

typedef struct {
  int     n;
  double *c, *r, *z, *p, *q, *w, *bh;
} work64;

void pcg32(const op32 *A, const kern32 *K, work32 *W, double thr, const solver_opts *o,
           solver_stats *st);
void pcg64(const op64 *A, const kern64 *K, work64 *W, double thr, const solver_opts *o,
           solver_stats *st);

/* ------------------------------------------------------------------ setup (setup.c) */

csr64  *read_matrix(const char *file);                      /* MatrixMarket, symmetric expanded */
double *read_vector(const char *file, int n);               /* MatrixMarket array or coordinate */
void    setup_problem(const csr64 *A, const char *rhs, const char *x0, double tol, double relTol,
                      problem *P);
void    build_op64(const csr64 *A, const problem *P, op64 *O);
void    build_op32(const csr64 *A, const problem *P, int f16vals, op32 *O, double *eps_inf);
/* convert a CSR operator built by build_op32/build_op64 to SELL-C-sigma in place (the diagonal,
 * 1/diagonal and column indices are permuted when sigma > 1) */
void    op32_to_sell(op32 *O, int sigma);
void    op64_to_sell(op64 *O, int sigma);
void    free_op64(op64 *O);
void    free_op32(op32 *O);
void    final_check(const csr64 *A, const problem *P, const double *ch, double *R, double *relres);
void    spmv_csr64(const csr64 *A, const double *x, double *y);
/* matrix-dependent part only: fills Pm->n, Pm->dh and Pm->is_mmatrix */
void    setup_matrix(const csr64 *A, problem *Pm);
/* Same as setup_problem for x0 = 0 and a right-hand side given in memory (b is copied). The
 * matrix-dependent part (dh, is_mmatrix) is taken from Pm, a problem already set up for the same
 * matrix, so the classification is computed once per matrix. P->dh is SHARED with Pm. */
void    setup_problem_rhs(const csr64 *A, const problem *Pm, const double *b, double tol,
                          double relTol, problem *P);

/* ------------------------------------------------------------------ utilities (util.c) */

void  *xalloc(size_t bytes);                               /* 64-byte aligned, aborts on failure */
void   prange(int n, int *lo, int *hi);                    /* static partition of [0,n) for the calling thread,
                                                             in blocks of PART_BLOCK elements */
double wtime(void);

/* Stopping norm of the solvers. 0 (default): nu = sum w_i |r_i| (L1 norm of the residual of the
 * original system, OpenFOAM's criterion; w = D^{1/2} 1). 1: nu = sum w_i r_i^2 with w = D_A
 * diagonal, i.e. nu = ||b - Ax||_2^2 of the original system (the caller must then pass
 * w_i = a_ii in work.w and the threshold as ||.||_2; the solvers square margin*thr). */
extern int g_stop_l2;
int    nthreads(void);

#define MAXTHREADS 1024

#endif
