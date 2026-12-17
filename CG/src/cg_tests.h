/*
 * cg_tests.h -- C port of the Octave CG test suite: FP64 reference,
 *               reduced precision (FP64-p32, FP32, S32-A64) and MPIR.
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

/* Read a Matrix Market file into Problem->A (CSR) and the header metadata.
 * Symmetric storage is expanded to the full matrix, duplicates are summed
 * and explicit zeros are dropped, as in Octave's Problem.A.
 * Returns 0 on success.                                                    */
int        mmread(const char *filename, Problem_t *Problem);

/* Build a CSR matrix from coordinate (COO) triplets I, J, V of length nz.
 * Duplicates are summed and zeros dropped.  Returns 0 on success.          */
int        coo2csr(int m, int n, long long nz,
                   const int *I, const int *J, const double *V, sparse_t *A);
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

/* ======================================================================== */
/* Backends: kernels.c + spmv.c (ref), kernels_rvv.c + spmv_rvv.c (rvv),     */
/*           kernels_hwy.cc + spmv_hwy.cc (hwy), backend.c (dispatch)        */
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
                      const float *values, const float *x, float *y);

CG_DECLARE_KERNELS(_ref)     /* reference: plain loops, the baseline          */
CG_DECLARE_KERNELS(_rvv)     /* RVV 1.0 intrinsics, one thread                */
CG_DECLARE_KERNELS(_hwy)     /* Google Highway, OpenMP threads                */
CG_DECLARE_KERNELS(_sve2)    /* ARM SVE2 intrinsics                           */

/* Select the backend by name ("ref", "rvv", "hwy"); 0 if it is compiled in */
int         backend_select(const char *name);
const char *backend_active(void);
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

/* [x, stats] = cg_mpir(m, rows, cols, values, M, b, x, max_outer, tol_outer,
 *                      max_inner, tol_inner, conv_criterion)
 * x is the initial guess on entry and the solution on exit.                */
void cg_mpir(int m, const int *rows, const int *cols, const double *values,
             const double *M, const double *b, double *x,
             int max_outer, double tol_outer, int max_inner, double tol_inner,
             const char *conv_criterion, cg_mpir_stats_t *stats, cg_memspace_t *memspace);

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
  SOLVER_ALL      = 31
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
 * CG-FP64-p32, CG-FP32 and CG-S32-A64 (CG-FP32-p16 not ported yet)         */
void   run_test_cg_reduced(int mat_id, const sparse_t *A, const double *M,
                           int max_iter, double tol_res, double cost_ref, bool xpn);

/* run_test_cg_mpir(mat_id, A, M, max_iter_outer, tol_res_outer,
 *                  max_iter_inner, tol_res_inner, cost_ref, xpn)           */
void   run_test_cg_mpir(int mat_id, const sparse_t *A, const double *M,
                        int max_iter_outer, double tol_res_outer,
                        int max_iter_inner, double tol_res_inner,
                        double cost_ref, bool xpn);

/* ---- Matrices by name or file, and the summary of the bench run --------- */

/* Problem = UFread(filename): a local .mtx file, no index, no download.
 * Name and id from the SuiteSparse header if present (else file name, 0). */
Problem_t *UFread(const char *filename);

/* true if a command-line argument names a Matrix Market file */
#ifndef IS_MTX_FILE
#define IS_MTX_FILE(s) (strchr((s), '/') != NULL || \
                        (strlen(s) > 4 && strcmp((s) + strlen(s) - 4, ".mtx") == 0))
#endif

/* Summary of the bench run: bench_next_case() before each matrix, and
 * disp_bench_summary() at the end prints every matrix by name with the time
 * of each solver and backend and the speed-up over ref.                     */
void bench_next_case(void);
void disp_bench_summary(FILE *f);

/* ---- Time of each kernel (backend.c), read by bench.c -------------------- */
int         backend_nkernels(void);          /* number of kernels             */
const char *backend_kernel_name(int k);      /* "spmv_fp32", "dot", ...       */
double      backend_kernel_time(int k);      /* seconds since the last reset  */
void        backend_reset_times(void);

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


