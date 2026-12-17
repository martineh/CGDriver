/*
 * bench.c -- Timing and benchmark output.
 *
 *   wtime               wall-clock time in seconds (CLOCK_MONOTONIC)
 *   disp_bench          bench-mode result lines on stdout and one CSV row
 *   bench_next_case     start of a new matrix (called by All_tests)
 *   disp_bench_summary  final table: every matrix by name, with the time of
 *                       each solver and backend and the speed-up over ref
 *
 * The time of a solve is the call to the solver only: cg, cg_p32, cg_fp32,
 * cg_s32 or cg_mpir, with their internal work vectors and the final
 * residual check they do.  Building b, converting data to FP32 and
 * computing errors are outside.  Each solve is repeated bench.reps times;
 * the mean of the repetitions is reported, as the total time of one solve
 * and as the time per CG iteration.
 *
 * Time of each operation: backend.c times every kernel call of the solve.
 * The kernels are grouped by operation (spmv, dot, axpy, ...), whatever
 * their precision; "other" is the rest of the solve (allocation of the work
 * vectors, scalar work, convergence check and the timers themselves).
 */
#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cg_tests.h"

bench_t bench = { false, false, SOLVER_ALL, 1, NULL, "", 0, 0 };

/* CSV columns, written once by All_tests */
const char *bench_csv_header =
  "id,matrix,m,nnz,solver,backend,threads,iter,inner_iter,breakdown,"
  "relerr,relres,cost_model,reps,t_total_s,t_iter_s,"
  "t_spmv_s,t_dot_s,t_axpy_s,t_aypx_s,t_nrm2_s,t_vmul_s,t_copy_s,t_conv_s,t_other_s\n";

/* Operations: every kernel whose name starts with the prefix */
#define NOPS 8
static const char *op_names[NOPS]  = { "spmv", "dot", "axpy", "aypx", "nrm2", "vmul", "copy", "conv" };
static const char *op_prefix[NOPS] = { "spmv", "dot", "axpy", "aypx", "nrm2", "vmul", "copy", "to_"  };

/* Seconds of each operation since the last reset, summed over its kernels;
 * returns their sum and clears the counters of backend.c. */
static double op_times(double *op)
{
  double sum = 0.0;
  int    k, o;
  for (o = 0; o < NOPS; o++) op[o] = 0.0;
  for (k = 0; k < backend_nkernels(); k++) {
    const char *name = backend_kernel_name(k);
    for (o = 0; o < NOPS; o++)
      if (strncmp(name, op_prefix[o], strlen(op_prefix[o])) == 0) {
        op[o] += backend_kernel_time(k);
        sum   += backend_kernel_time(k);
        break;
      }
  }
  backend_reset_times();
  return sum;
}

double wtime(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double) ts.tv_sec + 1.0e-9 * (double) ts.tv_nsec;
}

/* " CG-FP64:      " -> "CG-FP64" */
static void solver_label(const char *name, char *label, size_t size)
{
  size_t len;
  while (*name == ' ') name++;
  len = strcspn(name, ": ");
  if (len >= size) len = size - 1;
  memcpy(label, name, len);
  label[len] = '\0';
}

/* "Group/Name" -> "Name" */
static const char *short_name(const char *name)
{
  const char *s = strrchr(name, '/');
  return (s != NULL) ? s + 1 : name;
}

/* ---- Results kept for the summary ---------------------------------------- */
typedef struct {
  int    case_no;           /* matrix number in the run (bench_next_case)     */
  char   matrix[64];        /* short name                                     */
  int    m, nnz;
  char   solver[24];        /* "CG-FP64", ...                                 */
  char   backend[8];        /* "ref", "rvv", "hwy"                            */
  int    iter, inner;       /* inner < 0: plain CG                            */
  bool   breakdown;
  double tmean;             /* seconds: mean time of one solve                */
} bench_row_t;

static bench_row_t *rows    = NULL;
static int          nrows   = 0;
static int          maxrows = 0;
static int          case_no = 0;

void bench_next_case(void)
{
  case_no++;
}

static void record(const char *label, int iter, int inner, bool breakdown, double tmean)
{
  bench_row_t *r;
  if (nrows == maxrows) {
    maxrows = (maxrows > 0) ? 2 * maxrows : 64;
    rows    = (bench_row_t *) realloc(rows, (size_t) maxrows * sizeof(bench_row_t));
    if (rows == NULL) { fprintf(stderr, "bench: out of memory\n"); exit(EXIT_FAILURE); }
  }
  r = &rows[nrows++];
  r->case_no = case_no;
  snprintf(r->matrix,  sizeof(r->matrix),  "%s", short_name(bench.matrix));
  snprintf(r->solver,  sizeof(r->solver),  "%s", label);
  snprintf(r->backend, sizeof(r->backend), "%s", backend_active());
  r->m         = bench.m;
  r->nnz       = bench.nnz;
  r->iter      = iter;
  r->inner     = inner;
  r->breakdown = breakdown;
  r->tmean     = tmean;
}

void disp_bench(const char *name, int mat_id, int iter, int inner,
                double rel_error, double rel_residual, bool breakdown,
                double spmv_transfers, double *t)
{
  char   e[32], r[32], c[32], its[32], label[24];
  int    reps = bench.reps, k;
  int    total_iter = (inner >= 0) ? inner : iter;      /* CG iterations done */
  double ttotal = 0.0, titer, op[NOPS], other;

  /* Mean over the repetitions: total time of one solve, time per iteration
   * and time of each operation (the counters hold the sum of all the reps) */
  for (k = 0; k < reps; k++) ttotal += t[k];
  ttotal /= reps;
  titer   = (total_iter > 0) ? ttotal / total_iter : 0.0;
  other   = ttotal - op_times(op) / reps;
  for (k = 0; k < NOPS; k++) op[k] /= reps;

  if (inner >= 0) snprintf(its, sizeof(its), "%7d %7d", iter, inner);
  else            snprintf(its, sizeof(its), "%15d", iter);

  if (bench.quiet) return;

  solver_label(name, label, sizeof(label));
  record(label, iter, inner, breakdown, ttotal);

  if (breakdown) {
    printf("      *** Breakdown during solve\n");
  }
  printf("     %-14s | %s | %-4s|%s|%9s|%9s|%8s|%11.3f ms|%9.4f ms/it|\n",
         short_name(bench.matrix), name, backend_active(), its,
         octave_fmt(e, sizeof(e), "%.2e", rel_error),
         octave_fmt(r, sizeof(r), "%.2e", rel_residual),
         octave_fmt(c, sizeof(c), "%.2f", spmv_transfers),
         1.0e3 * ttotal, 1.0e3 * titer);

  /* Share of each operation in the solve */
  if (ttotal > 0.0) {
    printf("     %-14s |   %% of the time:", "");
    for (k = 0; k < NOPS; k++)
      if (op[k] > 0.0) printf("  %s %.1f", op_names[k], 100.0 * op[k] / ttotal);
    printf("  other %.1f\n", 100.0 * other / ttotal);
  }

  if (bench.csv != NULL) {
    fprintf(bench.csv, "%d,%s,%d,%d,%s,%s,%s,%d,%d,%d,%.6e,%.6e,%.6f,%d,%.9f,%.9f",
            mat_id, bench.matrix, bench.m, bench.nnz, label, backend_active(),
            getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "",
            iter, inner >= 0 ? inner : 0, breakdown ? 1 : 0,
            rel_error, rel_residual, spmv_transfers, reps, ttotal, titer);
    for (k = 0; k < NOPS; k++) fprintf(bench.csv, ",%.9f", op[k]);
    fprintf(bench.csv, ",%.9f\n", other);
    fflush(bench.csv);
  }
}

/* ---- Summary --------------------------------------------------------------- */
#define SUM_MAX 8

/* Index of s in list[0..*n-1], appending it if new (-1 if the list is full) */
static int find_or_add(char list[][24], int *n, const char *s)
{
  int k;
  for (k = 0; k < *n; k++)
    if (strcmp(list[k], s) == 0) return k;
  if (*n == SUM_MAX) return -1;
  snprintf(list[*n], 24, "%s", s);
  return (*n)++;
}

/* Row of (case, solver, backend), or NULL */
static const bench_row_t *lookup(int c, const char *solver, const char *backend)
{
  int k;
  for (k = 0; k < nrows; k++)
    if (rows[k].case_no == c && strcmp(rows[k].solver, solver) == 0 &&
        strcmp(rows[k].backend, backend) == 0) return &rows[k];
  return NULL;
}

static void fmt_iter(char *buf, size_t size, const bench_row_t *r)
{
  if (r->inner >= 0) snprintf(buf, size, "%d/%d", r->iter, r->inner);
  else               snprintf(buf, size, "%d", r->iter);
}

/*
 * One line per matrix and solver, one column per backend:
 *   time  mean time of the solve in ms
 *   (Nx)  speed-up over the ref backend (when ref was run)
 *   *     iterations differ from the first backend (shown in "iter")
 *   !     breakdown
 * Then the geometric mean of the speed-ups of each solver and backend.
 */
void disp_bench_summary(FILE *f)
{
  char   solvers[SUM_MAX][24], backends[SUM_MAX][24], it[32], cell[48];
  int    nsolvers = 0, nbackends = 0, ref = -1, width = 6, s, b, k, c, last_case;
  double logsum[SUM_MAX][SUM_MAX];
  int    count[SUM_MAX][SUM_MAX];

  if (nrows == 0) return;
  for (k = 0; k < nrows; k++) {
    find_or_add(solvers,  &nsolvers,  rows[k].solver);
    find_or_add(backends, &nbackends, rows[k].backend);
    if ((int) strlen(rows[k].matrix) > width) width = (int) strlen(rows[k].matrix);
  }
  for (b = 0; b < nbackends; b++)
    if (strcmp(backends[b], "ref") == 0) ref = b;
  memset(logsum, 0, sizeof(logsum));
  memset(count,  0, sizeof(count));

  fprintf(f, "\nSummary: mean time of each solve in ms");
  if (ref >= 0 && nbackends > 1) fprintf(f, " (in parentheses: speed-up over ref)");
  fprintf(f, "\n  * iterations differ from %s (column iter)    ! breakdown\n\n", backends[0]);

  fprintf(f, "%-*s %9s %10s  %-14s %9s", width, "matrix", "m", "nnz", "solver", "iter");
  for (b = 0; b < nbackends; b++) fprintf(f, " %21s", backends[b]);
  fprintf(f, "\n");

  last_case = -1;
  for (k = 0; k < nrows; k++) {
    c = rows[k].case_no;
    if (c == last_case) continue;               /* each case once, in run order */
    last_case = c;
    bool first = true;
    for (s = 0; s < nsolvers; s++) {
      const bench_row_t *r0 = NULL;
      for (b = 0; b < nbackends && r0 == NULL; b++) r0 = lookup(c, solvers[s], backends[b]);
      if (r0 == NULL) continue;                 /* solver not run on this case */
      const bench_row_t *rr = (ref >= 0) ? lookup(c, solvers[s], backends[ref]) : NULL;

      fmt_iter(it, sizeof(it), r0);
      if (first) fprintf(f, "%-*s %9d %10d  ", width, rows[k].matrix, r0->m, r0->nnz);
      else       fprintf(f, "%-*s %9s %10s  ", width, "", "", "");
      fprintf(f, "%-14s %9s", solvers[s], it);
      first = false;

      for (b = 0; b < nbackends; b++) {
        const bench_row_t *r = lookup(c, solvers[s], backends[b]);
        char mark[3] = "", *p = mark;
        if (r == NULL) { fprintf(f, " %21s", "- "); continue; }
        if (r->iter != r0->iter || r->inner != r0->inner) *p++ = '*';
        if (r->breakdown) *p++ = '!';
        *p = '\0';
        if (rr != NULL && b != ref && r->tmean > 0.0) {
          double sp = rr->tmean / r->tmean;
          snprintf(cell, sizeof(cell), "%.3f%-2s(%5.2fx)", 1.0e3 * r->tmean, mark, sp);
          logsum[s][b] += log(sp);
          count[s][b]++;
        } else {
          snprintf(cell, sizeof(cell), "%.3f%-2s", 1.0e3 * r->tmean, mark);
        }
        fprintf(f, " %21s", cell);
      }
      fprintf(f, "\n");
    }
  }

  if (ref >= 0 && nbackends > 1) {
    fprintf(f, "\nGeometric mean of the speed-ups over ref:\n");
    fprintf(f, "%-14s", "solver");
    for (b = 0; b < nbackends; b++) if (b != ref) fprintf(f, " %9s", backends[b]);
    fprintf(f, "\n");
    for (s = 0; s < nsolvers; s++) {
      fprintf(f, "%-14s", solvers[s]);
      for (b = 0; b < nbackends; b++) {
        if (b == ref) continue;
        if (count[s][b] > 0) fprintf(f, " %8.2fx", exp(logsum[s][b] / count[s][b]));
        else                 fprintf(f, " %9s", "-");
      }
      fprintf(f, "\n");
    }
  }
  fflush(f);
}
