/*
 * All_tests.c -- C equivalent of All_tests.m, plus a benchmark mode.
 *
 * It runs the FP64 reference CG (run_test_cg_ref), the reduced-precision
 * solvers CG-FP64-p32, CG-FP32, CG-S32-A64 and CG-FP32-p16
 * (run_test_cg_reduced), the adaptive-precision CG (run_test_cg_adaptive)
 * and the mixed-precision iterative refinements CG-MP-FP64+32
 * (run_test_cg_mpir), CG-MP-FP32+16 (run_test_cg_mpir_bf16: FP32
 * refinement, inner PCG with matrix and vectors in BF16) and CG-MP-FP64+16
 * (run_test_cg_mpir64_bf16: FP64 refinement, the same BF16 inner PCG), in
 * the order of All_tests.m.
 *
 * Usage:
 *   ./All_tests [options] [all | some | id ... | name ... | file.mtx ... | @list]
 *
 *   all  (default)  SPD problems in SPMC_collection
 *   some            the problems in some_cases
 *   id ...          only the given matrix ids (read with UFget)
 *   name ...        local matrices by name: MATRIX_DIR/name/name.mtx or
 *                   MATRIX_DIR/name.mtx (MATRIX_DIR default: matrix)
 *   file.mtx ...    local Matrix Market files (read with UFread; an argument
 *                   containing '/' or ending in .mtx).  Ids, names and files
 *                   can be mixed, and shell globs work (e.g. matrix/NAME/NAME.mtx
 *                   for every NAME).
 *   @list           the matrices listed in the file "list": names, ids or
 *                   .mtx files, by spaces, commas or lines; # comments.
 *
 * Options (each takes a comma- or space-separated list):
 *   --backends ref,rvv,hwy   run every solver with each backend and time it
 *                            (bench mode); "all" = every backend compiled in.
 *                            Without this option: reference backend only and
 *                            the result lines of the Octave version.
 *   --solvers  fp64,fp64-p32,fp64-p16,fp32,s32-a64,fp32-p16,adaptive,mpir,
 *              mpir-bf16,mpir64-bf16
 *                            (default: all)
 *   --reps N                 repetitions of each timed solve (default 1);
 *                            the minimum and median times are reported
 *   --csv FILE               also write one CSV row per solve
 *   --list                   show the backends compiled in and their kernels
 *
 * `make bench` calls it with the settings of Makefile.inc.  Ids are read (and
 * downloaded if needed) by UFget; UFGET_DIR chooses the cache directory
 * (default ./UFget).  OMP_NUM_THREADS sets the threads of the hwy kernels.
 * In bench mode the result lines show the matrix name, and a summary table
 * (every matrix by name, time of each solver and backend, speed-up over ref)
 * is printed at the end.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cg_tests.h"

#define NELEMS(a)    ((int) (sizeof(a) / sizeof((a)[0])))
#define MAX_BACKENDS 8

/*
 * SPD problems in University of Florida Matrix Collection (UFMC)
 */
static const int SPMC_collection[] = {
     1,    2,    3,    4,   23,   24,   25,   26,  27,  28,
    29,   30,   31,   32,   33,   34,   35,   36,  37,  38,
    41,   42,   43,   44,   45,   46,   48,   49,  50,  57,
    60,   61,   62,   63,   64,   66,   67,   69,  70,  71,
    72,   73,   74,   76,  206,  207,  217,  218, 219, 220,
   221,  222,  223,  228,  229,  315,  339,  353, 357, 358,
   359,  360,  407,  408,  411,  427,  430,  436, 440, 757,
   758,  759,  760,  872,  873,  874,  875,  876, 877, 878,
  1207, 1214, 1401, 1438, 1440, 1623, 1625, 1911
};
static const int some_cases[] = { 1440, 1623, 1625, 1911 };

static const struct { const char *name; unsigned bit; } solver_names[] = {
  { "fp64",     SOLVER_FP64     },
  { "fp64-p32", SOLVER_FP64_P32 },
  { "fp64-p16", SOLVER_FP64_P16 },
  { "fp32",     SOLVER_FP32     },
  { "s32-a64",  SOLVER_S32_A64  },
  { "fp32-p16", SOLVER_FP32_P16 },
  { "adaptive", SOLVER_ADAPTIVE },
  { "mpir",     SOLVER_MPIR     },
  { "mpir-bf16", SOLVER_MPIR_BF16 },
  { "mpir64-bf16", SOLVER_MPIR64_BF16 },
};

/* One test case: a collection id (UFget) or a local file (UFread) */
typedef struct {
  int         id;
  const char *file;
  char       *path;         /* file found for a name (to free), or NULL */
} case_t;

/* Arguments "@FILE": replaced by the matrices listed in FILE (names, ids or
 * .mtx files, separated by spaces, commas or newlines; '#' starts a comment
 * that runs to the end of the line).  Option values are not expanded.
 * Returns the new argument vector (argc updated), or NULL on error.         */
static char **expand_lists(int *argc, char **argv)
{
  int    n = 0, max = *argc + 1, a;
  char **out = (char **) malloc((size_t) max * sizeof(char *));
  char   line[4096];

  if (out == NULL) return NULL;
  for (a = 0; a < *argc; a++) {
    bool value = a > 0 && (strcmp(argv[a - 1], "--backends") == 0 ||
                           strcmp(argv[a - 1], "--solvers")  == 0 ||
                           strcmp(argv[a - 1], "--reps")     == 0 ||
                           strcmp(argv[a - 1], "--csv")      == 0);
    if (a == 0 || value || argv[a][0] != '@') {
      if (n + 1 >= max) {
        max *= 2;
        out = (char **) realloc(out, (size_t) max * sizeof(char *));
        if (out == NULL) return NULL;
      }
      out[n++] = argv[a];
      continue;
    }
    FILE *f = fopen(argv[a] + 1, "r");
    int   listed = 0;
    if (f == NULL) {
      fprintf(stderr, "%s: cannot read the list %s\n", argv[0], argv[a] + 1);
      free(out);
      return NULL;
    }
    while (fgets(line, sizeof(line), f) != NULL) {
      char *tok, *hash = strchr(line, '#');
      if (hash != NULL) *hash = '\0';
      for (tok = strtok(line, " ,\t\r\n"); tok != NULL; tok = strtok(NULL, " ,\t\r\n")) {
        char        full[4096];
        const char *home = getenv("HOME");
        if (strncmp(tok, "~/", 2) == 0 && home != NULL)   /* ~/x -> $HOME/x, as the shell does */
          snprintf(full, sizeof(full), "%s%s", home, tok + 1);
        else
          snprintf(full, sizeof(full), "%s", tok);
        size_t len = strlen(full) + 1;
        if (n + 1 >= max) {
          max *= 2;
          out = (char **) realloc(out, (size_t) max * sizeof(char *));
          if (out == NULL) { fclose(f); return NULL; }
        }
        out[n] = (char *) malloc(len);
        if (out[n] == NULL) { fclose(f); return NULL; }
        memcpy(out[n++], full, len);
        listed++;
      }
    }
    fclose(f);
    if (listed == 0) {                  /* an empty list would mean "all" */
      fprintf(stderr, "%s: the list %s has no matrices\n", argv[0], argv[a] + 1);
      free(out);
      return NULL;
    }
  }
  out[n] = NULL;
  *argc  = n;
  return out;
}

/* A name -> MATRIX_DIR/name/name.mtx or MATRIX_DIR/name.mtx, or NULL */
static char *matrix_file(const char *name)
{
  const char *dir = getenv("MATRIX_DIR");
  size_t      len;
  char       *path;
  FILE       *f;
  int         k;

  if (dir == NULL || *dir == '\0') dir = "matrix";
  len  = strlen(dir) + 2 * strlen(name) + 8;
  path = (char *) malloc(len);
  if (path == NULL) return NULL;
  for (k = 0; k < 2; k++) {
    if (k == 0) snprintf(path, len, "%s/%s/%s.mtx", dir, name, name);
    else        snprintf(path, len, "%s/%s.mtx", dir, name);
    f = fopen(path, "r");
    if (f != NULL) { fclose(f); return path; }
  }
  free(path);
  return NULL;
}

static void usage(const char *prog)
{
  fprintf(stderr,
          "usage: %s [--backends LIST] [--solvers LIST] [--reps N] [--csv FILE] [--list]\n"
          "          [all | some | id ... | name ... | file.mtx ... | @list]\n"
          "  backends compiled in: %s\n"
          "  solvers: fp64 fp64-p32 fp64-p16 fp32 s32-a64 fp32-p16 adaptive mpir mpir-bf16\n"
          "           mpir64-bf16 (or all)\n",
          prog, backend_list());
}

/* Split a comma/space separated list in place; returns the number of items */
static int split_list(char *s, char **items, int max)
{
  int   n = 0;
  char *tok;
  for (tok = strtok(s, ", "); tok != NULL && n < max; tok = strtok(NULL, ", "))
    items[n++] = tok;
  return n;
}

int main(int argc, char **argv)
{
  int i, j, k;

  /* @FILE arguments: the matrices listed in FILE */
  argv = expand_lists(&argc, argv);
  if (argv == NULL) return EXIT_FAILURE;

  /*
   * Parameters
   */
  int    max_iter       = 500;
  double tol_res        = 1.0e-4;

  int    max_iter_outer = 10;
  double tol_res_outer  = 1.0e-4;

  int    max_iter_inner = 500;
  double tol_res_inner  = 1.0e-2;

  /*
   * Options
   */
  const char *backend_names[MAX_BACKENDS] = { "ref" };
  int         nbackends = 1;
  unsigned    solvers   = SOLVER_ALL;
  const char *csv_file  = NULL;
  int         ncases    = 0;
  case_t     *cases     = xmalloc((size_t) (argc + NELEMS(SPMC_collection)) * sizeof(case_t));
  bool        use_some  = false;

  for (j = 1; j < argc; j++) {
    if (strcmp(argv[j], "--list") == 0) {
      printf("Backends compiled in:\n");
      backend_describe(stdout);
      free(cases);
      return EXIT_SUCCESS;
    } else if (strcmp(argv[j], "--backends") == 0 && j + 1 < argc) {
      char *items[MAX_BACKENDS];
      int   n = split_list(argv[++j], items, MAX_BACKENDS);
      if (n == 1 && strcmp(items[0], "all") == 0) {
        static char all[64];
        strcpy(all, backend_list());
        n = split_list(all, items, MAX_BACKENDS);
      }
      for (k = 0; k < n; k++) {
        if (backend_select(items[k]) != 0) {
          fprintf(stderr, "%s: backend '%s' is not compiled in (have: %s)\n",
                  argv[0], items[k], backend_list());
          free(cases);
          return EXIT_FAILURE;
        }
        backend_names[k] = items[k];
      }
      nbackends     = n;
      bench.enabled = true;
    } else if (strcmp(argv[j], "--solvers") == 0 && j + 1 < argc) {
      char *items[16];
      int   n = split_list(argv[++j], items, 16), s;
      solvers = 0;
      for (k = 0; k < n; k++) {
        if (strcmp(items[k], "all") == 0) { solvers = SOLVER_ALL; continue; }
        for (s = 0; s < NELEMS(solver_names); s++)
          if (strcmp(items[k], solver_names[s].name) == 0) break;
        if (s == NELEMS(solver_names)) {
          fprintf(stderr, "%s: unknown solver '%s'\n", argv[0], items[k]);
          usage(argv[0]);
          free(cases);
          return EXIT_FAILURE;
        }
        solvers |= solver_names[s].bit;
      }
    } else if (strcmp(argv[j], "--reps") == 0 && j + 1 < argc) {
      bench.reps = atoi(argv[++j]);
      if (bench.reps < 1) bench.reps = 1;
    } else if (strcmp(argv[j], "--csv") == 0 && j + 1 < argc) {
      csv_file = argv[++j];
    } else if (strcmp(argv[j], "some") == 0) {
      use_some = true;
    } else if (strcmp(argv[j], "all") == 0) {
      /* default */
    } else if (IS_MTX_FILE(argv[j])) {
      cases[ncases].id   = 0;
      cases[ncases].file = argv[j];
      cases[ncases].path = NULL;
      ncases++;
    } else {
      char *end;
      long  id = strtol(argv[j], &end, 10);
      cases[ncases].id   = (int) id;
      cases[ncases].file = NULL;
      cases[ncases].path = NULL;
      if (*argv[j] == '\0' || *end != '\0') {            /* not a number: a name */
        cases[ncases].path = matrix_file(argv[j]);
        cases[ncases].file = cases[ncases].path;
        cases[ncases].id   = 0;
        if (cases[ncases].file == NULL) {
          const char *dir = getenv("MATRIX_DIR");
          if (dir == NULL || *dir == '\0') dir = "matrix";
          fprintf(stderr, "%s: no matrix '%s' (looked for %s/%s/%s.mtx and %s/%s.mtx)\n",
                  argv[0], argv[j], dir, argv[j], argv[j], dir, argv[j]);
          usage(argv[0]);
          for (k = 0; k < ncases; k++) free(cases[k].path);
          free(cases);
          return EXIT_FAILURE;
        }
      } else if (id < 1) {
        usage(argv[0]);
        free(cases);
        return EXIT_FAILURE;
      }
      ncases++;
    }
  }
  if (!bench.enabled) bench.reps = 1;      /* Octave mode: one run of each solver */

  /*
   * Test cases:  test_cases = SPMC_collection;  % test_cases = some_cases;
   */
  if (ncases == 0) {
    const int *list = use_some ? some_cases : SPMC_collection;
    int        n    = use_some ? NELEMS(some_cases) : NELEMS(SPMC_collection);
    for (j = 0; j < n; j++) { cases[j].id = list[j];  cases[j].file = NULL;  cases[j].path = NULL; }
    ncases = n;
  }
  int tot_cases = ncases;

  if (csv_file != NULL) {
    bench.csv = fopen(csv_file, "w");
    if (bench.csv == NULL) {
      fprintf(stderr, "%s: cannot write %s\n", argv[0], csv_file);
      free(cases);
      return EXIT_FAILURE;
    }
    fputs(bench_csv_header, bench.csv);
  }

  if (bench.enabled) {
    printf("Backends (kernels used by each; ref = reference fallback):\n");
    backend_describe(stdout);
    printf("Repetitions per solve: %d (mean time shown)   OMP_NUM_THREADS = %s\n",
           bench.reps, getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "(unset)");
  }

  /*
   * Run tests
   */
  for (i = 0; i < tot_cases; i++) {
    printf("==================================================\n");
    int        mat_id  = cases[i].id;
    Problem_t *Problem = cases[i].file ? UFread(cases[i].file) : UFget(mat_id);
    if (Problem == NULL) {
      if (cases[i].file) printf("     %s | *** could not read, case skipped\n", cases[i].file);
      else               printf("     Case %7d | *** UFget failed, case skipped\n", mat_id);
      continue;
    }
    /* local file: the collection id from its header, else its position */
    if (cases[i].file) mat_id = (Problem->id > 0) ? Problem->id : i + 1;
    int m = Problem->A.m;
    bench.matrix = Problem->name;
    bench.m      = m;
    bench.nnz    = Problem->A.nnz;
    if (bench.enabled) {
      bench_next_case();
      if (mat_id > 0 && !cases[i].file)
        printf("     %s  (id %d)  m = %d, nnz = %d\n", Problem->name, mat_id, m, Problem->A.nnz);
      else if (Problem->id > 0)
        printf("     %s  (id %d, %s)  m = %d, nnz = %d\n", Problem->name, Problem->id,
               cases[i].file, m, Problem->A.nnz);
      else
        printf("     %s  (%s)  m = %d, nnz = %d\n", Problem->name, cases[i].file, m, Problem->A.nnz);
    }
    /* kA = condest(Problem.A);
     * printf("     %s\n", Problem->title);
     */

    /* M = ones(m, 1);              % No preconditioner */
    double *M = xmalloc((size_t) m * sizeof(double));
    diag(&Problem->A, M);                       /* M = 1./full(diag(Problem.A));  % Preconditioner */
    for (j = 0; j < m; j++) M[j] = 1.0 / M[j];

    /* The setting changes which solvers show a saving:
     *
     * xpn = false: the operand traffic is only m*bx bytes, which is small compared
     *  with the nnz*(bval+4) bytes of the matrix. Lowering the precision of p
     *  (CG-FP64-p32, CG-FP32-p16) then saves almost nothing, and the matrix precision dominates.
     *
     * xpn = true: every nonzero gathers its own x(j), so the operand costs nnz*bx.
     *  The reduced-p solvers now show a real saving. That is the pessimistic bound, valid when x
     *  does not fit in cache or access is irregular (large matrices with wide bandwidth).
     *
     * Reality lies between the two and depends on the matrix structure and cache size.
     * For banded or well-ordered matrices, false is close. For large, irregular ones, true is closer.
     */
    bool   xpn = false;
    double cost_ref[MAX_BACKENDS];

    /* Solver by solver, every backend in turn, so their lines are adjacent.
     * CG-FP64 always runs first: it gives cost_ref (silently, once, if it
     * was not selected). */
    for (k = 0; k < nbackends; k++) {
      int reps = bench.reps;
      backend_select(backend_names[k]);
      bench.quiet = !(solvers & SOLVER_FP64);
      if (bench.quiet) bench.reps = 1;
      cost_ref[k] = run_test_cg_ref(mat_id, &Problem->A, M, max_iter, tol_res, xpn);
      bench.quiet = false;
      bench.reps  = reps;
    }
    for (j = 1; j < NELEMS(solver_names); j++) {
      unsigned bit = solver_names[j].bit;
      if (!(solvers & bit)) continue;
      for (k = 0; k < nbackends; k++) {
        backend_select(backend_names[k]);
        if (bit == SOLVER_MPIR) {
          run_test_cg_mpir(mat_id, &Problem->A, M,
                           max_iter_outer, tol_res_outer, max_iter_inner, tol_res_inner,
                           cost_ref[k], xpn);
        } else if (bit == SOLVER_MPIR_BF16) {
          run_test_cg_mpir_bf16(mat_id, &Problem->A, M,
                                max_iter_outer, tol_res_outer, max_iter_inner, tol_res_inner,
                                cost_ref[k], xpn);
        } else if (bit == SOLVER_MPIR64_BF16) {
          run_test_cg_mpir64_bf16(mat_id, &Problem->A, M,
                                  max_iter_outer, tol_res_outer, max_iter_inner, tol_res_inner,
                                  cost_ref[k], xpn);
        } else if (bit == SOLVER_ADAPTIVE) {
          run_test_cg_adaptive(mat_id, &Problem->A, M, max_iter, tol_res, cost_ref[k], xpn);
        } else {
          bench.run = bit;
          run_test_cg_reduced(mat_id, &Problem->A, M, max_iter, tol_res, cost_ref[k], xpn);
          bench.run = SOLVER_ALL;
        }
      }
    }

    free(M);
    UFfree(Problem);
  }
  printf("==================================================\n");
  if (bench.enabled) disp_bench_summary(stdout);

  if (bench.csv != NULL) fclose(bench.csv);
  for (i = 0; i < ncases; i++) free(cases[i].path);
  free(cases);
  return EXIT_SUCCESS;
}
