/*
 * backend.c -- Kernel backends and dispatch.
 *
 * The solvers call copy, axpy, dot, spmv, ... as before.  Each of these
 * names forwards the call to the active backend, chosen at run time with
 * backend_select().  The backends compiled in are set in make.inc:
 *
 *   ref   reference kernels (kernels.c, spmv.c), always present
 *   rvv   RVV 1.0 intrinsics (kernels_rvv.c, spmv_rvv.c)     -DHAVE_RVV
 *   neon  NEON intrinsics    (kernels_neon.c, spmv_neon.c)   AArch64 only
 *   avx2  AVX2 intrinsics    (kernels_avx2.c, spmv_avx2.c)   x86-64 with
 *                            AVX2 and FMA (also built with SIMD = AVX512)
 *   avx512 AVX-512 intrinsics (kernels_avx512.c, spmv_avx512.c) x86-64
 *                            with AVX-512F/BW/DQ/VL
 *   hwy   Google Highway     (kernels_hwy.c, spmv_hwy.c)     -DGO_HIGHWAY
 *
 * The lists CG_KERNELS_BASE and CG_KERNELS_BF16 below are the single place
 * where kernels are named: they build the table of each backend (name##_ref,
 * name##_rvv, ...), the dispatch functions and the fallback to ref for a
 * backend that sets a kernel to NULL.  CG_KERNELS_BF16 holds the kernels of
 * CG-FP32-p16, CG-FP64-p16, CG-adaptive, CG-MP-FP32+16 and CG-MP-FP64+16;
 * every backend has them.  To add a kernel: add one
 * line to a list and write name_ref (and the other backends' versions if
 * they exist).
 */
#include <stdio.h>
#include <string.h>

#include "cg_tests.h"

/*  X(return type, kernel name, parameters, arguments) */
#define CG_KERNELS_BASE(X)                                                                \
  X(void,   copy,      (int n, const double *x, double *y),               (n, x, y))        \
  X(void,   axpy,      (int n, double alpha, const double *x, double *y), (n, alpha, x, y)) \
  X(void,   aypx,      (int n, double alpha, const double *x, double *y), (n, alpha, x, y)) \
  X(double, dot,       (int n, const double *x, const double *y),         (n, x, y))        \
  X(double, nrm2,      (int n, const double *x),                          (n, x))           \
  X(void,   vmul,      (int n, const double *x, const double *y, double *z), (n, x, y, z))  \
  X(void,   copy_fp32, (int n, const float *x, float *y),                 (n, x, y))        \
  X(void,   axpy_fp32, (int n, float alpha, const float *x, float *y),    (n, alpha, x, y)) \
  X(void,   aypx_fp32, (int n, float alpha, const float *x, float *y),    (n, alpha, x, y)) \
  X(float,  dot_fp32,  (int n, const float *x, const float *y),           (n, x, y))        \
  X(float,  nrm2_fp32, (int n, const float *x),                           (n, x))           \
  X(void,   vmul_fp32, (int n, const float *x, const float *y, float *z), (n, x, y, z))     \
  X(void,   axpy_p32,  (int n, double alpha, const float *x, double *y),  (n, alpha, x, y)) \
  X(void,   aypx_p32,  (int n, double alpha, const double *x, float *y),  (n, alpha, x, y)) \
  X(double, dot_p32,   (int n, const float *x, const double *y),          (n, x, y))        \
  X(void,   axpy_s32,  (int n, float alpha, const float *x, float *y),    (n, alpha, x, y)) \
  X(void,   aypx_s32,  (int n, float alpha, const float *x, float *y),    (n, alpha, x, y)) \
  X(float,  dot_s32,   (int n, const float *x, const float *y),           (n, x, y))        \
  X(float,  nrm2_s32,  (int n, const float *x),                           (n, x))           \
  X(void,   vmul_s32,  (int n, const float *x, const float *y, float *z), (n, x, y, z))     \
  X(void,   to_single, (int n, const double *x, float *x32),              (n, x, x32))      \
  X(void,   to_double, (int n, const float *x32, double *x),              (n, x32, x))      \
  X(void,   spmv,      (int m, const int *rows, const int *cols, const double *values,      \
                        const double *x, double *y),             (m, rows, cols, values, x, y)) \
  X(void,   spmv_fp32, (int m, const int *rows, const int *cols, const float *values,       \
                        const float *x, float *y),               (m, rows, cols, values, x, y)) \
  X(void,   spmv_p32,  (int m, const int *rows, const int *cols, const double *values,      \
                        const float *x, double *y),              (m, rows, cols, values, x, y)) \
  X(void,   spmv_s32,  (int m, const int *rows, const int *cols, const float *values,       \
                        const float *x, float *y),               (m, rows, cols, values, x, y))

/* Kernels of CG-FP32-p16 (BF16 p), CG-adaptive (split matrix), cg_bf16
 * (matrix and vectors in BF16, the inner solver of CG-MP-FP32+16 and
 * CG-MP-FP64+16) and CG-FP64-p16 (FP64 with a BF16 p) */
#define CG_KERNELS_BF16(X)                                                                \
  X(void,   to_bf16,   (int n, const float *x, uint16_t *x16),            (n, x, x16))      \
  X(void,   axpy_p16,  (int n, float alpha, const uint16_t *x, float *y), (n, alpha, x, y)) \
  X(void,   aypx_p16,  (int n, float alpha, const float *x, uint16_t *y), (n, alpha, x, y)) \
  X(float,  dot_p16,   (int n, const uint16_t *x, const float *y),        (n, x, y))        \
  X(void,   spmv_p16,  (int m, const int *rows, const int *cols, const float *values,       \
                        const uint16_t *x, float *y),            (m, rows, cols, values, x, y)) \
  X(void,   spmv_adaptive, (const adaptive_t *S, const double *x, double *y), (S, x, y)) \
  X(void,   copy_bf16, (int n, const uint16_t *x, uint16_t *y),           (n, x, y))        \
  X(void,   axpy_bf16, (int n, float alpha, const uint16_t *x, uint16_t *y), (n, alpha, x, y)) \
  X(void,   aypx_bf16, (int n, float alpha, const uint16_t *x, uint16_t *y), (n, alpha, x, y)) \
  X(float,  dot_bf16,  (int n, const uint16_t *x, const uint16_t *y),     (n, x, y))        \
  X(float,  nrm2_bf16, (int n, const uint16_t *x),                        (n, x))           \
  X(void,   vmul_bf16, (int n, const uint16_t *x, const uint16_t *y, uint16_t *z), (n, x, y, z)) \
  X(void,   spmv_bf16, (int m, const int *rows, const int *cols, const uint16_t *values,    \
                        const uint16_t *x, uint16_t *y),         (m, rows, cols, values, x, y)) \
  X(void,   to_bf16d,  (int n, const double *x, uint16_t *x16),           (n, x, x16))      \
  X(void,   axpy_p16d, (int n, double alpha, const uint16_t *x, double *y), (n, alpha, x, y)) \
  X(void,   aypx_p16d, (int n, double alpha, const double *x, uint16_t *y), (n, alpha, x, y)) \
  X(double, dot_p16d,  (int n, const uint16_t *x, const double *y),       (n, x, y))        \
  X(void,   spmv_p16d, (int m, const int *rows, const int *cols, const double *values,      \
                        const uint16_t *x, double *y),           (m, rows, cols, values, x, y))

#define CG_KERNELS(X) CG_KERNELS_BASE(X) CG_KERNELS_BF16(X)

/* One function pointer per kernel */
#define FIELD(ret, k, params, args) ret (*k) params;
typedef struct {
  const char *label;                 /* "ref", "rvv", "neon", "avx2", "avx512", "hwy" */
  CG_KERNELS(FIELD)
} backend_t;

/* The table of each backend: name##SUFFIX for every kernel */
#define CAT_(a, b) a##b
#define CAT(a, b)  CAT_(a, b)
#define ENTRY(ret, k, params, args) CAT(k, SUFFIX),
#define NO_ENTRY(ret, k, params, args) NULL,          /* use ref's */

static const backend_t backends[] = {
#define SUFFIX _ref
  { "ref", CG_KERNELS(ENTRY) },
#undef SUFFIX
#if defined(__riscv_vector)
#define SUFFIX _rvv
  { "rvv", CG_KERNELS(ENTRY) },
#undef SUFFIX
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#define SUFFIX _neon
  { "neon", CG_KERNELS(ENTRY) },
#undef SUFFIX
#endif
#if defined(__AVX2__) && defined(__FMA__)
#define SUFFIX _avx2
  { "avx2", CG_KERNELS(ENTRY) },
#undef SUFFIX
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#define SUFFIX _avx512
  { "avx512", CG_KERNELS(ENTRY) },
#undef SUFFIX
#endif
#ifdef GO_HIGHWAY
#define SUFFIX _hwy
  { "hwy", CG_KERNELS(ENTRY) },
#undef SUFFIX
#endif
};

#define NBACKENDS ((int) (sizeof(backends) / sizeof(backends[0])))

/* The active backend; it starts as ref */
#define SUFFIX _ref
static backend_t active = { "ref", CG_KERNELS(ENTRY) };
#undef SUFFIX

int backend_select(const char *name)
{
  const backend_t *ref = &backends[0];
  int k;
  for (k = 0; k < NBACKENDS; k++) {
    const backend_t *b = &backends[k];
    if (strcmp(b->label, name) == 0) {
      active.label = b->label;
#define FILL(ret, k, params, args) active.k = b->k ? b->k : ref->k;
      CG_KERNELS(FILL)
#undef FILL
      return 0;
    }
  }
  return -1;
}

const char *backend_active(void) { return active.label; }

int backend_spmv_adaptive_is_ref(void) { return active.spmv_adaptive == spmv_adaptive_ref; }

/* Space-separated list of the backends compiled in */
const char *backend_list(void)
{
  static char list[64];
  int k;
  list[0] = '\0';
  for (k = 0; k < NBACKENDS; k++) {
    if (k > 0) strcat(list, " ");
    strcat(list, backends[k].label);
  }
  return list;
}

/* One line per backend: its own kernels, or the ones that fall back to ref */
void backend_describe(FILE *f)
{
  int k;
  for (k = 0; k < NBACKENDS; k++) {
    const backend_t *b = &backends[k];
    int nown = 0, nref = 0;
    char fallback[512] = "";
#define COUNT(ret, kn, params, args)                                           \
    if (k > 0 && (b->kn == NULL || b->kn == backends[0].kn)) {                 \
      nref++; strcat(fallback, " " #kn);                                       \
    } else nown++;
    CG_KERNELS(COUNT)
#undef COUNT
    if (nref == 0) fprintf(f, "  %-6s all %d kernels\n", b->label, nown);
    else fprintf(f, "  %-6s %d kernels, from ref:%s\n", b->label, nown, fallback);
  }
}

/* ---- Time of each kernel ---------------------------------------------------
 * In bench mode every call that goes through the dispatch below is timed and
 * added to the counter of its kernel.  bench.c reads the counters after a
 * solve (backend_kernel_time) and clears them (backend_reset_times).  The
 * name_ref / name_rvv / name_hwy functions called directly are not counted,
 * so the set-up and the error checks of run_test_* stay out.                */
#define KERNEL_ID(ret, k, params, args)   K_##k,
enum { CG_KERNELS(KERNEL_ID) K_COUNT };
#define KERNEL_NAME(ret, k, params, args) #k,
static const char *kernel_names[K_COUNT] = { CG_KERNELS(KERNEL_NAME) };
static double      kernel_seconds[K_COUNT];

int         backend_nkernels(void)       { return K_COUNT; }
const char *backend_kernel_name(int k)   { return kernel_names[k]; }
double      backend_kernel_time(int k)   { return kernel_seconds[k]; }
void        backend_reset_times(void)
{
  int k;
  for (k = 0; k < K_COUNT; k++) kernel_seconds[k] = 0.0;
}

/* The names used by the solvers: forward to the active backend (timed in
 * bench mode) */
#define RESULT_void
#define RESULT_double double v_ =
#define RESULT_float  float  v_ =
#define RETURN_void
#define RETURN_double return v_;
#define RETURN_float  return v_;
#define DISPATCH(ret, k, params, args)                               \
  ret k params {                                                     \
    double t0_ = bench.enabled ? wtime() : 0.0;                      \
    RESULT_##ret active.k args;                                      \
    if (bench.enabled) kernel_seconds[K_##k] += wtime() - t0_;       \
    RETURN_##ret                                                     \
  }
CG_KERNELS(DISPATCH)
