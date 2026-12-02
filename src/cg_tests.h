/*
 * cg_tests.h -- C port of the Octave CG test suite: FP64 reference,
 *               reduced precision (FP64-p32, FP64-p16, FP32, S32-A64,
 *               FP32-p16),
 *               adaptive precision and MPIR (FP64/FP32, FP32/BF16 and
 *               FP64/BF16).
 *
 * Conventions (see README.md for the full map Octave -> C):
 *
 *  - One .c file per .m file, with the same routine names.  Input arguments
 *    keep their Octave names and order.  Octave outputs, as in
 *        [x, stats] = cg(...)
 *    become pointer arguments appended at the END of the C argument list.
 *
 *  - Precision.  A routine without suffix works in FP64 (double).  Suffixes:
 *      _fp32  FP32 data and FP32 arithmetic.  Octave gets this variant
 *             implicitly by calling the same routine with single() data;
 *             C needs a separate function.
 *      _p32   FP64 data and arithmetic, except the CG direction p, which is
 *             stored in FP32 (kernels used by cg_p32).
 *      _s32   all data stored in FP32, arithmetic in FP64: each kernel
 *             converts its FP32 inputs to FP64, computes (sums included) in
 *             FP64 and rounds its result, vector or scalar, to FP32 once
 *             (kernels used by cg_s32).
 *      _p16   FP32 data and arithmetic, except the CG direction p, which is
 *             stored in BF16 (kernels used by cg_p16).  BF16 values are kept
 *             as their bit patterns in uint16_t, as single_to_bf16.m does.
 *      _p16d  FP64 data and arithmetic, except the CG direction p, which is
 *             stored in BF16 (kernels used by cg_fp64_p16; to_bf16d and
 *             axpy_p16d also by cg_mpir64_bf16).  FP64 -> BF16 rounds once,
 *             as Octave's double_to_bf16.m:
 *             single_to_bf16(single(round_to_bf16(x))).
 *      _bf16  the matrix and every vector stored in BF16, arithmetic in
 *             FP32: each kernel widens its BF16 inputs to FP32 (exact),
 *             computes in FP32 and rounds its vector result to BF16 once
 *             (kernels used by cg_bf16, the inner solver of CG-MP-FP32+16).
 *
 *  - Sparse matrices are stored in CSR with 0-based int indices (4 bytes, as
 *    assumed by spmv_bytes).  The names follow  [rows, cols, values] = find(A)
 *    in the Octave code, but in C:
 *        rows   : row pointer,    length m+1   (rows[m] = nnz)
 *        cols   : column indices, length nnz   (increasing within each row)
 *        values : values,         length nnz
 *
 *  - Vectors are plain arrays of length m, allocated by the caller unless a
 *    comment says otherwise.
 */
#ifndef CG_TESTS_H
#define CG_TESTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <cstdlib>

#ifdef __cplusplus
extern "C" {
#endif

/* ======================================================================== */
/* Matrix input: sparse.c, mmread.c, UFget.c                                */
/* ======================================================================== */

typedef struct {
  void *r;
  void *u;
  void *p;
  void *s;
} cg_memspace_t;

cg_memspace_t *new_memspace(int m);
void free_memspace(cg_memspace_t *memspace);

typedef struct {
  int     m, n;       /* number of rows and columns                         */
  int     nnz;        /* number of stored entries (= rows[m])               */
  int    *rows;       /* CSR row pointer,    length m+1                     */
  int    *cols;       /* CSR column indices, length nnz                     */
  double *values;     /* CSR values,         length nnz                     */
} sparse_t;

#define UF_STRLEN 256

/* Equivalent of the struct returned by Problem = UFget(mat_id) in Octave. */
typedef struct {
  sparse_t A;                    /* Problem.A  (no explicit zeros)          */
  int      id;                   /* Problem.id                              */
  char     name[UF_STRLEN];      /* Problem.name    e.g. "HB/1138_bus"      */
  char     title[UF_STRLEN];     /* Problem.title                           */
  char     date[UF_STRLEN];      /* Problem.date                            */
  char     author[UF_STRLEN];    /* Problem.author                          */
  char     ed[UF_STRLEN];        /* Problem.ed                              */
  char     kind[UF_STRLEN];      /* Problem.kind                            */
} Problem_t;

/* Problem = UFget(mat_id).  Returns NULL on failure (message on stderr).
 * Free the result with UFfree.  Environment variables:
 *   UFGET_DIR  local cache (default ./UFget): files/ssstats.csv and
 *              MM/Group/Name/Name.mtx  (same layout as SuiteSparse's ssget)
 *   UFGET_URL  collection URL (default https://sparse.tamu.edu)            */
Problem_t *UFget(int mat_id);
void       UFfree(Problem_t *Problem);

/* Problem = UFread(filename): a local .mtx file, no index, no download.
 * Name and id from the SuiteSparse header if present (else file name, 0). */
Problem_t *UFread(const char *filename);

/* true if a command-line argument names a Matrix Market file */
#define IS_MTX_FILE(s) (strchr((s), '/') != NULL || \
                        (strlen(s) > 4 && strcmp((s) + strlen(s) - 4, ".mtx") == 0))

/* Read a Matrix Market file into Problem->A (CSR) and the header metadata.
 * Symmetric storage is expanded to the full matrix, duplicates are summed
 * and explicit zeros are dropped, as in Octave's Problem.A.
 * Returns 0 on success.                                                    */
int        mmread(const char *filename, Problem_t *Problem);

/* Build a CSR matrix from coordinate (COO) triplets I, J, V of length nz.
 * Duplicates are summed and zeros dropped.  Returns 0 on success.          */
int        coo2csr(int m, int n, long long nz,
                   const int *I, const int *J, const double *V, sparse_t *A);
int        coo2csr_own(int m, int n, long long nz,          /* frees I, J, V */
                       int *I, int *J, double *V, sparse_t *A);
void       sparse_free(sparse_t *A);

/* d = full(diag(A)) */
void       diag(const sparse_t *A, double *d);

/* malloc that aborts with a message if memory runs out */
void      *xmalloc(size_t nbytes);

/* ======================================================================== */
/* Reference kernels: kernels.c, spmv.c                                     */
/* ======================================================================== */

/* FP64 */
void   copy     (int n, const double *x, double *y);              /* y = x           */
void   axpy     (int n, double alpha, const double *x, double *y);/* y = y + alpha*x */
void   aypx     (int n, double alpha, const double *x, double *y);/* y = x + alpha*y */
double dot      (int n, const double *x, const double *y);        /* x'*y            */
double nrm2     (int n, const double *x);                         /* norm(x)         */
void   vmul     (int n, const double *x, const double *y, double *z); /* z = x.*y    */

/* FP32 */
void   copy_fp32(int n, const float *x, float *y);
void   axpy_fp32(int n, float alpha, const float *x, float *y);
void   aypx_fp32(int n, float alpha, const float *x, float *y);
float  dot_fp32 (int n, const float *x, const float *y);
float  nrm2_fp32(int n, const float *x);
void   vmul_fp32(int n, const float *x, const float *y, float *z);

/* p32: FP64 vectors and arithmetic, the operand x (= p) stored in FP32 */
void   axpy_p32 (int n, double alpha, const float *x, double *y); /* y = y + alpha*x */
void   aypx_p32 (int n, double alpha, const double *x, float *y); /* y = single(x + alpha*y) */
double dot_p32  (int n, const float *x, const double *y);         /* x'*y            */

/* s32: FP32 storage, FP64 arithmetic, every result rounded to FP32 */
void   axpy_s32 (int n, float alpha, const float *x, float *y);
void   aypx_s32 (int n, float alpha, const float *x, float *y);
float  dot_s32  (int n, const float *x, const float *y);
float  nrm2_s32 (int n, const float *x);
void   vmul_s32 (int n, const float *x, const float *y, float *z);

/* Conversions */
void   to_single(int n, const double *x, float *x32);             /* x32 = single(x) */
void   to_double(int n, const float *x32, double *x);             /* x = double(x32) */

/* ---- BF16 ------------------------------------------------------------------
 * A BF16 number is the upper half of an FP32 number (sign, 8-bit exponent,
 * 7-bit mantissa).  It is stored as its bit pattern in a uint16_t.
 *   float_to_bf16  single_to_bf16.m: round to nearest, ties to even
 *   bf16_to_float  bf16_to_single.m: exact
 *   round_to_bf16  round_to_bf16.m:  a double rounded to 8 significant
 *                  bits, keeping the double exponent (used by CG-adaptive) */
static inline uint16_t float_to_bf16(float x)
{
  uint32_t u;
  memcpy(&u, &x, sizeof(u));
  u = u + 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t) (u >> 16);
}
static inline float bf16_to_float(uint16_t h)
{
  uint32_t u = (uint32_t) h << 16;
  float    x;
  memcpy(&x, &u, sizeof(x));
  return x;
}
static inline double round_to_bf16(double x)
{
  uint64_t u;
  memcpy(&u, &x, sizeof(u));
  u = u + ((UINT64_C(1) << 44) - 1) + ((u >> 45) & 1u);
  u = (u >> 45) << 45;
  memcpy(&x, &u, sizeof(x));
  return x;
}

/* An FP64 value as the BF16 pattern nearest to it (one rounding), as
 * Octave's double_to_bf16.m: single_to_bf16(single(round_to_bf16(x))).
 * For values in the FP32 range the conversion to float is exact. */
static inline uint16_t double_to_bf16(double x)
{
  return float_to_bf16((float) round_to_bf16(x));
}

/* p16: FP32 vectors and arithmetic, the vector p stored in BF16 (cg_p16) */
void   to_bf16  (int n, const float *x, uint16_t *x16);           /* x16 = single_to_bf16(x) */
void   axpy_p16 (int n, float alpha, const uint16_t *x, float *y);/* y = y + alpha*x         */
void   aypx_p16 (int n, float alpha, const float *x, uint16_t *y);/* y = bf16(x + alpha*y)   */
float  dot_p16  (int n, const uint16_t *x, const float *y);       /* x'*y                    */

/* p16d: FP64 arithmetic, p stored in BF16 (cg_fp64_p16) */
void   to_bf16d (int n, const double *x, uint16_t *x16);           /* x16 = double_to_bf16(x) */
void   axpy_p16d(int n, double alpha, const uint16_t *x, double *y); /* y = y + alpha*x        */
void   aypx_p16d(int n, double alpha, const double *x, uint16_t *y); /* y = bf16(x + alpha*y)  */
double dot_p16d (int n, const uint16_t *x, const double *y);       /* x'*y                    */

/* bf16: matrix and vectors stored in BF16, FP32 arithmetic (cg_bf16).  Every
 * vector result is rounded to BF16 once; scalar results stay in FP32.  The
 * product of two BF16 numbers is exact in FP32, so vmul_bf16, dot_bf16 and
 * spmv_bf16 only round their sums and their result. */
void   copy_bf16(int n, const uint16_t *x, uint16_t *y);              /* y = x                   */
void   axpy_bf16(int n, float alpha, const uint16_t *x, uint16_t *y); /* y = bf16(y + alpha*x)   */
void   aypx_bf16(int n, float alpha, const uint16_t *x, uint16_t *y); /* y = bf16(x + alpha*y)   */
float  dot_bf16 (int n, const uint16_t *x, const uint16_t *y);        /* x'*y, summed in FP32    */
float  nrm2_bf16(int n, const uint16_t *x);                           /* norm(x), in FP32        */
void   vmul_bf16(int n, const uint16_t *x, const uint16_t *y, uint16_t *z); /* z = bf16(x.*y)    */

/* ---- CG-adaptive: A split by magnitude (run_test_cg_adaptive.m) ------------
 * Each entry of A goes to one of four buckets, by its size relative to the
 * threshold of its row and column:
 *   A1  FP64 values      A2  FP32 values      A3  BF16 values      A4  dropped
 * A1, A2 and A3 are stored as three CSR matrices of the size of A, with
 * their own row pointers (as spmv_bytes assumes), so the memory saving is
 * real.  The SpMV is  y = A1*x + A2*x + A3*x  in FP64.
 *
 * Octave builds S = sparse(A1) + sparse(A2) + sparse(A3) with FP64 values
 * and computes S*x, adding the entries of each row in increasing column
 * order whatever their part.  spmv_adaptive_ref does the same, so ref gives
 * Octave's numbers bit for bit.  rows_s, cols_s, values_s hold that S (the
 * three parts merged by column, FP64 values): adaptive_merge builds it, and
 * run_test_cg_adaptive calls it only when the active spmv_adaptive is the
 * ref one (ref, hwy), outside the timing; without it spmv_adaptive_ref
 * merges the three parts on the fly, which gives the same result but is
 * several times slower.  The vector backends read A1, A2 and A3.            */
typedef struct {
  int        m;
  long long  n_k[4];                  /* entries in A1, A2, A3, A4 (as Octave's
                                         sum(m1), sum(m2), sum(m3), sum(m4)) */
  int       *rows1, *cols1;  double   *values1;     /* A1: FP64              */
  int       *rows2, *cols2;  float    *values2;     /* A2: FP32              */
  int       *rows3, *cols3;  uint16_t *values3;     /* A3: BF16 bit patterns */
  int       *rows_s, *cols_s; double  *values_s;    /* S merged, FP64 (or NULL) */
} adaptive_t;

/* y = A*x, with A in CSR (rows, cols, values).
 * spmv, spmv_fp32, spmv_p32 and spmv_s32 run the kernel of the active
 * backend (backend.c); the _ref, _rvv and _hwy versions are below.          */
void   spmv     (int m, const int *rows, const int *cols, const double *values,
                 const double *x, double *y);
void   spmv_fp32(int m, const int *rows, const int *cols, const float *values,
                 const float *x, float *y);
/* FP64 matrix, FP32 operand, FP64 arithmetic and result */
void   spmv_p32 (int m, const int *rows, const int *cols, const double *values,
                 const float *x, double *y);
/* FP32 matrix and operand, FP64 arithmetic, result rounded to FP32 */
void   spmv_s32 (int m, const int *rows, const int *cols, const float *values,
                 const float *x, float *y);
/* FP32 matrix, BF16 operand, FP32 arithmetic and result.  x must be readable
 * one element past its end (x[n] with n = number of columns): the avx512
 * kernel gathers 32-bit words.  cg_p16 allocates p with that padding.      */
void   spmv_p16 (int m, const int *rows, const int *cols, const float *values,
                 const uint16_t *x, float *y);
/* FP64 matrix, BF16 operand (p of CG-FP64-p16), FP64 arithmetic and result;
 * x needs one element of padding, as in spmv_p16.                          */
void   spmv_p16d(int m, const int *rows, const int *cols, const double *values,
                 const uint16_t *x, double *y);
/* BF16 matrix and operand, FP32 arithmetic, result rounded to BF16
 * (cg_bf16).  x needs one element of padding, as in spmv_p16.              */
void   spmv_bf16(int m, const int *rows, const int *cols, const uint16_t *values,
                 const uint16_t *x, uint16_t *y);
/* y = A1*x + A2*x + A3*x (CG-adaptive), FP64 operand, arithmetic and result */
void   spmv_adaptive(const adaptive_t *S, const double *x, double *y);

/* ======================================================================== */
/* Backends: kernels.c + spmv.c (ref), kernels_rvv.c + spmv_rvv.c (rvv),     */
/*           kernels_neon.c + spmv_neon.c (neon), kernels_avx2.c +           */
/*           spmv_avx2.c (avx2), kernels_avx512.c + spmv_avx512.c (avx512),  */
/*           kernels_hwy.c + spmv_hwy.c (hwy),                               */
/*           backend.c (dispatch)                                            */
/* ======================================================================== */
/* Every kernel above exists as name_ref, name_rvv and name_hwy, with the same
 * arguments; the names without suffix call the active backend's version.    */

#define CG_DECLARE_KERNELS(S)                                                   \
  void   copy##S     (int n, const double *x, double *y);                       \
  void   axpy##S     (int n, double alpha, const double *x, double *y);         \
  void   aypx##S     (int n, double alpha, const double *x, double *y);         \
  double dot##S      (int n, const double *x, const double *y);                 \
  double nrm2##S     (int n, const double *x);                                  \
  void   vmul##S     (int n, const double *x, const double *y, double *z);      \
  void   copy_fp32##S(int n, const float *x, float *y);                         \
  void   axpy_fp32##S(int n, float alpha, const float *x, float *y);            \
  void   aypx_fp32##S(int n, float alpha, const float *x, float *y);            \
  float  dot_fp32##S (int n, const float *x, const float *y);                   \
  float  nrm2_fp32##S(int n, const float *x);                                   \
  void   vmul_fp32##S(int n, const float *x, const float *y, float *z);         \
  void   axpy_p32##S (int n, double alpha, const float *x, double *y);          \
  void   aypx_p32##S (int n, double alpha, const double *x, float *y);          \
  double dot_p32##S  (int n, const float *x, const double *y);                  \
  void   axpy_s32##S (int n, float alpha, const float *x, float *y);            \
  void   aypx_s32##S (int n, float alpha, const float *x, float *y);            \
  float  dot_s32##S  (int n, const float *x, const float *y);                   \
  float  nrm2_s32##S (int n, const float *x);                                   \
  void   vmul_s32##S (int n, const float *x, const float *y, float *z);         \
  void   to_single##S(int n, const double *x, float *x32);                      \
  void   to_double##S(int n, const float *x32, double *x);                      \
  void   spmv##S     (int m, const int *rows, const int *cols,                  \
                      const double *values, const double *x, double *y);        \
  void   spmv_fp32##S(int m, const int *rows, const int *cols,                  \
                      const float *values, const float *x, float *y);           \
  void   spmv_p32##S (int m, const int *rows, const int *cols,                  \
                      const double *values, const float *x, double *y);         \
  void   spmv_s32##S (int m, const int *rows, const int *cols,                  \
                      const float *values, const float *x, float *y);         \
  void   to_bf16##S  (int n, const float *x, uint16_t *x16);                    \
  void   axpy_p16##S (int n, float alpha, const uint16_t *x, float *y);         \
  void   aypx_p16##S (int n, float alpha, const float *x, uint16_t *y);         \
  float  dot_p16##S  (int n, const uint16_t *x, const float *y);                \
  void   spmv_p16##S (int m, const int *rows, const int *cols,                  \
                      const float *values, const uint16_t *x, float *y);      \
  void   spmv_adaptive##S(const adaptive_t *S_, const double *x, double *y);    \
  void   copy_bf16##S(int n, const uint16_t *x, uint16_t *y);                   \
  void   axpy_bf16##S(int n, float alpha, const uint16_t *x, uint16_t *y);      \
  void   aypx_bf16##S(int n, float alpha, const uint16_t *x, uint16_t *y);      \
  float  dot_bf16##S (int n, const uint16_t *x, const uint16_t *y);             \
  float  nrm2_bf16##S(int n, const uint16_t *x);                                \
  void   vmul_bf16##S(int n, const uint16_t *x, const uint16_t *y, uint16_t *z);\
  void   spmv_bf16##S(int m, const int *rows, const int *cols,                  \
                      const uint16_t *values, const uint16_t *x, uint16_t *y);   \
  void   to_bf16d##S (int n, const double *x, uint16_t *x16);                   \
  void   axpy_p16d##S(int n, double alpha, const uint16_t *x, double *y);       \
  void   aypx_p16d##S(int n, double alpha, const double *x, uint16_t *y);       \
  double dot_p16d##S (int n, const uint16_t *x, const double *y);               \
  void   spmv_p16d##S(int m, const int *rows, const int *cols,                  \
                      const double *values, const uint16_t *x, double *y);

CG_DECLARE_KERNELS(_ref)     /* reference: plain loops, the baseline          */
CG_DECLARE_KERNELS(_rvv)     /* RVV 1.0 intrinsics, one thread                */
CG_DECLARE_KERNELS(_neon)    /* NEON intrinsics (AArch64), one thread         */
CG_DECLARE_KERNELS(_avx2)    /* AVX2 intrinsics (x86-64), one thread          */
CG_DECLARE_KERNELS(_avx512)  /* AVX-512 intrinsics (x86-64), one thread       */
CG_DECLARE_KERNELS(_hwy)     /* Google Highway, OpenMP threads                */

/* Select the backend by name ("ref", "rvv", "neon", "avx2", "avx512", "hwy");
 * 0 if it is compiled in.  The BF16 kernels (those of CG-FP32-p16,
 * CG-FP64-p16, CG-adaptive, CG-MP-FP32+16 and CG-MP-FP64+16) exist in every
 * backend (ref, rvv, neon, avx2, avx512, hwy).                              */
int         backend_select(const char *name);
const char *backend_active(void);
/* 1 if the active backend computes spmv_adaptive with the ref kernel */
int         backend_spmv_adaptive_is_ref(void);
const char *backend_list(void);            /* backends compiled in          */
void        backend_describe(FILE *f);     /* which kernels each one has    */

/* ======================================================================== */
/* Solvers: check_convergence.c, cg.c, cg_mpir.c                            */
/* ======================================================================== */

typedef struct {
  bool   breakdown;     /* p'*A*p <= 0 was detected                         */
  int    iter;          /* number of iterations                             */
  int    convergence;   /* 1 if the residual criterion was met              */
  double residual;      /* norm(b - A*x) recomputed at the end              */
} cg_stats_t;

typedef struct {
  int    outer_iter;    /* number of refinement steps                       */
  int   *inner_iter;    /* inner CG iterations per step, length outer_iter.
                           Allocated by cg_mpir; release with free().       */
  double residual;      /* final FP64 residual norm                         */
  bool   converged;
  bool   breakdown;     /* any inner solve broke down                       */
} cg_mpir_stats_t;

/* convergence = check_convergence(res_norm, res0, tolres, conv_criterion) */
int  check_convergence(double res_norm, double res0, double tolres,
                       const char *conv_criterion);

/* [x, stats] = cg(m, rows, cols, values, M, b, xi, max_iter, tol_res,
 *                 conv_criterion)
 * Preconditioned CG.  M holds the diagonal (Jacobi) preconditioner as a
 * vector, applied as u = M.*r.  x may be the same array as xi.             */
void cg     (int m, const int *rows, const int *cols, const double *values,
             const double *M, const double *b, const double *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             double *x, cg_stats_t *stats, cg_memspace_t *memspace);

void cg_fp32(int m, const int *rows, const int *cols, const float *values,
             const float *M, const float *b, const float *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             float *x, cg_stats_t *stats, cg_memspace_t *memspace);

/* [x, stats] = cg_p32(...): A, vectors and arithmetic in FP64, p stored in FP32 */
void cg_p32 (int m, const int *rows, const int *cols, const double *values,
             const double *M, const double *b, const double *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             double *x, cg_stats_t *stats, cg_memspace_t *memspace);

/* [x, stats] = cg_s32(...): A, vectors and scalars stored in FP32,
 * arithmetic in FP64 */
void cg_s32 (int m, const int *rows, const int *cols, const float *values,
             const float *M, const float *b, const float *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             float *x, cg_stats_t *stats, cg_memspace_t *memspace);

/* [x, stats] = cg_p16(...): A, vectors and arithmetic in FP32, p stored in
 * BF16 */
void cg_p16 (int m, const int *rows, const int *cols, const float *values,
             const float *M, const float *b, const float *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             float *x, cg_stats_t *stats);

/* [x, stats] = cg_adaptive(m, S, M, b, xi, max_iter, tol_res, conv_criterion)
 * FP64 CG with the split matrix S (spmv_adaptive)                          */
void cg_adaptive(int m, const adaptive_t *S,
                 const double *M, const double *b, const double *xi,
                 int max_iter, double tol_res, const char *conv_criterion,
                 double *x, cg_stats_t *stats);

/* S = the split of A done by run_test_cg_adaptive.m (adaptive_split.c).
 * Release with adaptive_free.                                               */
void adaptive_split(const sparse_t *A, double tol_res, adaptive_t *S);
/* Build S->rows_s, cols_s, values_s: S as Octave stores it (see adaptive_t) */
void adaptive_merge(adaptive_t *S);
void adaptive_free(adaptive_t *S);

/* [x, stats] = cg_mpir(m, rows, cols, values, M, b, x, max_outer, tol_outer,
 *                      max_inner, tol_inner, conv_criterion)
 * x is the initial guess on entry and the solution on exit.                */
void cg_mpir(int m, const int *rows, const int *cols, const double *values,
             const double *M, const double *b, double *x,
             int max_outer, double tol_outer, int max_inner, double tol_inner,
             const char *conv_criterion, cg_mpir_stats_t *stats, cg_memspace_t *memspace);

/* [x, stats] = cg_fp64_p16(m, rows, cols, values, M, b, xi, max_iter,
 *                          tol_res, conv_criterion)
 * Preconditioned CG in FP64 except the search vector p, stored in BF16:
 * cg_p32 with BF16 instead of FP32.                                        */
void cg_fp64_p16(int m, const int *rows, const int *cols, const double *values,
                 const double *M, const double *b, const double *xi,
                 int max_iter, double tol_res, const char *conv_criterion,
                 double *x, cg_stats_t *stats);

/* [x, stats] = cg_bf16(m, rows, cols, values, M, b, xi, max_iter, tol_res,
 *                      conv_criterion)
 * Preconditioned CG with the matrix (values), M, b, xi, x and every work
 * vector stored in BF16 (uint16_t bit patterns), arithmetic in FP32.
 * x must have m+1 elements (spmv_bf16 reads x[m]); x may not be xi.       */
void cg_bf16(int m, const int *rows, const int *cols, const uint16_t *values,
             const uint16_t *M, const uint16_t *b, const uint16_t *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             uint16_t *x, cg_stats_t *stats);

/* [x, stats] = cg_mpir_bf16(m, rows, cols, values, M, b, x, max_outer,
 *                           tol_outer, max_inner, tol_inner, conv_criterion)
 * MPIR with the refinement in FP32 (values, M, b and x are FP32) and the
 * inner PCG in BF16 (cg_bf16).  x is the initial guess on entry and the
 * solution on exit; stats->inner_iter is released by the caller (free).   */
void cg_mpir_bf16(int m, const int *rows, const int *cols, const float *values,
                  const float *M, const float *b, float *x,
                  int max_outer, double tol_outer, int max_inner, double tol_inner,
                  const char *conv_criterion, cg_mpir_stats_t *stats);

/* [x, stats] = cg_mpir64_bf16(m, rows, cols, values, M, b, x, max_outer,
 *                             tol_outer, max_inner, tol_inner, conv_criterion)
 * MPIR with the refinement in FP64 (as cg_mpir) and the inner PCG in BF16
 * (cg_bf16).  x is the initial guess on entry and the solution on exit;
 * stats->inner_iter is released by the caller (free).                     */
void cg_mpir64_bf16(int m, const int *rows, const int *cols, const double *values,
                    const double *M, const double *b, double *x,
                    int max_outer, double tol_outer, int max_inner, double tol_inner,
                    const char *conv_criterion, cg_mpir_stats_t *stats);

/* ======================================================================== */
/* Test harness: spmv_bytes.c, disp_results_*.c, run_test_*.c               */
/* ======================================================================== */

/* c = spmv_bytes(m, n_k, bval_k, bx, by, x_per_nnz)
 * nb = numel(n_k) is passed explicitly in C.                               */
double spmv_bytes(int m, int nb, const long long *n_k, const int *bval_k,
                  int bx, int by, bool x_per_nnz);

/* snprintf(buf, size, format, v), but NaN/Inf written as Octave does */
const char *octave_fmt(char *buf, size_t size, const char *format, double v);

/* ---- Benchmark mode (bench.c) ---------------------------------------------
 * All_tests sets `bench`; the run_test_* routines read it, so their argument
 * lists stay those of the Octave versions.
 *   Octave mode (default): each selected solver runs once, and the result
 *                lines are exactly those of the Octave code.
 *   Bench mode (--backends ...): each solve is timed `reps` times; the line
 *                adds the backend and the times, and a CSV row is written.  */
enum {
  SOLVER_FP64     = 1,      /* CG-FP64       run_test_cg_ref     */
  SOLVER_FP64_P32 = 2,      /* CG-FP64-p32   run_test_cg_reduced */
  SOLVER_FP32     = 4,      /* CG-FP32       run_test_cg_reduced */
  SOLVER_S32_A64  = 8,      /* CG-S32-A64    run_test_cg_reduced */
  SOLVER_MPIR     = 16,     /* CG-MP-FP64+32 run_test_cg_mpir    */
  SOLVER_FP32_P16 = 32,     /* CG-FP32-p16   run_test_cg_reduced */
  SOLVER_ADAPTIVE = 64,     /* CG-adaptive   run_test_cg_adaptive */
  SOLVER_MPIR_BF16 = 128,   /* CG-MP-FP32+16 run_test_cg_mpir_bf16 */
  SOLVER_FP64_P16 = 256,    /* CG-FP64-p16   run_test_cg_reduced */
  SOLVER_MPIR64_BF16 = 512, /* CG-MP-FP64+16 run_test_cg_mpir64_bf16 */
  SOLVER_ALL      = 1023
};

typedef struct {
  bool        enabled;      /* bench mode                                     */
  bool        quiet;        /* run but print nothing (cost_ref only)          */
  unsigned    run;          /* SOLVER_* bits that run_test_* should run       */
  int         reps;         /* repetitions of each timed solve                */
  FILE       *csv;          /* CSV output, or NULL                            */
  const char *matrix;       /* Problem name, for the CSV                      */
  int         m;            /* matrix size, for the CSV                       */
  int         nnz;          /* stored entries, for the CSV                    */
} bench_t;

extern bench_t     bench;
extern const char *bench_csv_header;

double wtime(void);                                    /* wall clock, seconds */

/* Bench-mode result line and CSV row.  inner < 0 for plain CG; for MPIR,
 * iter = outer iterations and inner = total inner iterations.
 * t holds the `bench.reps` timings of the solve.                            */
void disp_bench(const char *name, int mat_id, int iter, int inner,
                double rel_error, double rel_residual, bool breakdown,
                double spmv_transfers, double *t);

/* Summary of the bench run: bench_next_case() before each matrix, and
 * disp_bench_summary() at the end prints every matrix by name with the time
 * of each solver and backend and the speed-up over ref.                     */
void bench_next_case(void);
void disp_bench_summary(FILE *f);

/* Time `reps` executions of a statement into t[0..reps-1] */
#define TIMED(t, reps, statement)                         \
  do {                                                    \
    int r_;                                               \
    for (r_ = 0; r_ < (reps); r_++) {                     \
      double t0_ = wtime();                               \
      statement;                                          \
      (t)[r_] = wtime() - t0_;                            \
    }                                                     \
  } while (0)

void disp_results_cg     (const char *name, int mat_id, int iter,
                          double rel_error, double rel_residual,
                          bool breakdown, double spmv_transfers);
/* inner_iter has length outer_iter */
void disp_results_cg_mpir(const char *name, int mat_id, int outer_iter,
                          const int *inner_iter,
                          double rel_error, double rel_residual,
                          bool breakdown, double spmv_transfers);

/* [cost_ref] = run_test_cg_ref(mat_id, A, M, max_iter, tol_res, xpn) */
double run_test_cg_ref (int mat_id, const sparse_t *A, const double *M,
                        int max_iter, double tol_res, bool xpn);

/* run_test_cg_reduced(mat_id, A, M, max_iter, tol_res, cost_ref, xpn)
 * CG-FP64-p32, CG-FP32, CG-S32-A64 and CG-FP32-p16                         */
void   run_test_cg_reduced(int mat_id, const sparse_t *A, const double *M,
                           int max_iter, double tol_res, double cost_ref, bool xpn);

/* run_test_cg_adaptive(mat_id, A, M, max_iter, tol_res, cost_ref, xpn)
 * CG-adaptive                                                               */
void   run_test_cg_adaptive(int mat_id, const sparse_t *A, const double *M,
                            int max_iter, double tol_res, double cost_ref, bool xpn);

/* run_test_cg_mpir(mat_id, A, M, max_iter_outer, tol_res_outer,
 *                  max_iter_inner, tol_res_inner, cost_ref, xpn)           */
void   run_test_cg_mpir(int mat_id, const sparse_t *A, const double *M,
                        int max_iter_outer, double tol_res_outer,
                        int max_iter_inner, double tol_res_inner,
                        double cost_ref, bool xpn);

/* run_test_cg_mpir_bf16(mat_id, A, M, max_iter_outer, tol_res_outer,
 *                       max_iter_inner, tol_res_inner, cost_ref, xpn)
 * CG-MP-FP32+16: FP32 refinement, BF16 inner PCG                           */
void   run_test_cg_mpir_bf16(int mat_id, const sparse_t *A, const double *M,
                             int max_iter_outer, double tol_res_outer,
                             int max_iter_inner, double tol_res_inner,
                             double cost_ref, bool xpn);

/* run_test_cg_mpir64_bf16(mat_id, A, M, max_iter_outer, tol_res_outer,
 *                         max_iter_inner, tol_res_inner, cost_ref, xpn)
 * CG-MP-FP64+16: FP64 refinement, BF16 inner PCG                           */
void   run_test_cg_mpir64_bf16(int mat_id, const sparse_t *A, const double *M,
                               int max_iter_outer, double tol_res_outer,
                               int max_iter_inner, double tol_res_inner,
                               double cost_ref, bool xpn);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
/* Compiled as C++ (CC = g++): C++ does not convert void* to T* implicitly,
 * so xmalloc returns a small proxy that converts to any pointer type. */
struct cg_void_ptr { void *p; template <class T> operator T *() const { return static_cast<T *>(p); } };
#define xmalloc(n) (cg_void_ptr{ (xmalloc)(n) })
#endif

#endif /* CG_TESTS_H */

/* ---- Time of each kernel (backend.c), read by bench.c -------------------- */
#ifndef CG_TESTS_OPTIMES_H
#define CG_TESTS_OPTIMES_H
int         backend_nkernels(void);          /* number of kernels             */
const char *backend_kernel_name(int k);      /* "spmv_fp32", "dot", ...       */
double      backend_kernel_time(int k);      /* seconds since the last reset  */
void        backend_reset_times(void);
#endif
