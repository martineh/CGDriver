/*
 * backend.c -- Kernel backends and dispatch.
 *
 * The solvers call copy, axpy, dot, spmv, ... as before.  Each of these
 * names forwards the call to the active backend, chosen at run time with
 * backend_select().  The backends compiled in are set in make.inc:
 *
 *   ref   reference kernels (kernels.c, spmv.c), always present
 *   rvv   RVV 1.0 intrinsics (kernels_rvv.c, spmv_rvv.c)     -DHAVE_RVV
 *   hwy   Google Highway     (kernels_hwy.cc, spmv_hwy.cc)   -DHAVE_HWY
 *
 * The list CG_KERNELS below is the single place where kernels are named:
 * it builds the table of each backend (name##_ref, name##_rvv, ...), the
 * dispatch functions and the fallback to ref for a backend that sets a
 * kernel to NULL.  To add a kernel: add one line to the list and write
 * name_ref (and name_rvv / name_hwy if they exist).
 */
#include <stdio.h>
#include <string.h>

#include "cg_tests.h"

/*  X(return type, kernel name, parameters, arguments) */
#define CG_KERNELS(X)                                                                     \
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

/* One function pointer per kernel */
#define FIELD(ret, k, params, args) ret (*k) params;
typedef struct {
  const char *label;                 /* "ref", "rvv", "hwy" */
  CG_KERNELS(FIELD)
} backend_t;

/* The table of each backend: name##SUFFIX for every kernel */
#define CAT_(a, b) a##b
#define CAT(a, b)  CAT_(a, b)
#define ENTRY(ret, k, params, args) CAT(k, SUFFIX),


static const backend_t backends[] = {
#define SUFFIX _ref
  { "ref", CG_KERNELS(ENTRY) },
#undef SUFFIX

#if defined(__riscv_vector)
#define SUFFIX _rvv
  { "rvv", CG_KERNELS(ENTRY) },
#undef SUFFIX
#endif

#if defined(HAVE_SVE2) && defined(__ARM_FEATURE_SVE2)
#define SUFFIX _sve2
  { "sve2", CG_KERNELS(ENTRY) },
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
    if (nref == 0) fprintf(f, "  %-4s all %d kernels\n", b->label, nown);
    else fprintf(f, "  %-4s %d kernels, from ref:%s\n", b->label, nown, fallback);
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
