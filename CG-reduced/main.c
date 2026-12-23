/*
 * main.c -- driver: reads one of the application cases (or an arbitrary matrix with generated
 *           right-hand sides), builds the stored operators, and runs every requested solver
 *           (unfused/fused, scalar/SVE2 kernels), timing several repetitions and checking the
 *           result in FP64.
 *
 *   ./pcg_lp --case 1|2 [options]      3DCavity (1) or DrivAerB10 (2): A, b and x0 are read from
 *                                      the fixed paths below; OpenFOAM's criterion (L1 residual).
 *   ./pcg_lp --mtx A.mtx [--tol 1e-10] [options]
 *                                      Generic matrix. No b or x0 is read: x0 = 0 and
 *                                      b = A x* for several x*:
 *                                        - 5 right-hand sides if n < 10000, 3 otherwise;
 *                                        - the first one with x* = 1/sqrt(n); the others with
 *                                          N(0,1) entries scaled to unit 2-norm, generated with a
 *                                          fixed seed per matrix (derived from the file name), so
 *                                          that all solvers see the same systems.
 *                                      The solvers stop when ||b-Ax||_2/||b||_2 <= margin*tol
 *                                      (recursive residual; margin 1 by default here), at most
 *                                      --maxit iterations (default 20000). A run is successful if
 *                                      the true ||b-Ax||_2/||b||_2, computed in FP64 with the FP64
 *                                      matrix after the run, is <= tol (default 1e-10).
 *                                      The classification of the matrix and the diagonal scaling
 *                                      are computed once and reused for all the right-hand sides.
 *
 *   ./pcg_lp --stencil 7|19|27|125 --grid N [--tol t] [--nrhs k] [options]
 *                                      Same as --mtx, but A is generated in memory: Neumann
 *                                      graph Laplacian on an N^3 grid (n = N^3) with a reference
 *                                      cell (SPD, M-matrix). nnz must stay below 2^31.
 *
 * Options:
 *   --nrhs k           number of right-hand sides in --mtx / --stencil mode (default 5 or 3)
 *   --solvers fp64,fp32,fp32_p16,u16rs,u16rs_p16  (default: all)
 *   --fused 0|1|2      0 unfused, 1 fused, 2 both (default)
 *   --sve 0|1|2        0 scalar, 1 SVE2, 2 both (default 2 if built with SVE, else 0)
 *   --reps N           timed repetitions after one warm-up run (default 5)
 *   --margin m         solvers stop at m*threshold (default 0.5 with --case, 1 with --mtx)
 *   --maxit N          (default 20000)
 *   --nojacobi         do not apply the Jacobi step (diagonal of the scaled operator = 1+O(u))
 *   --format csr|sell|both   storage of the off-diagonal entries (default csr). sell = SELL-C-sigma
 *                      with C = VLEN/32 rows per chunk for the FP32 family and VLEN/64 for FP64
 *                      (VLEN fixed in the Makefile; the SVE2 kernels require it to match the
 *                      vector length of the machine)
 *   --sigma S          SELL sorting window in rows (default 1: no sorting; S > 1 sorts the rows by
 *                      decreasing length inside each window of S rows, as a symmetric permutation)
 *   --csv file         append one line per run configuration (last column: right-hand side index)
 * The number of threads is set with OMP_NUM_THREADS (and OMP_PROC_BIND/OMP_PLACES).
 */
#include "pcg_lp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include <omp.h>
#ifdef USE_SVE
#include <arm_sve.h>
#endif

typedef struct {
  char   solver[32];
  int    fused, sve, fmt, iter, brk, ok;
  double R, red, relres, tmin, tmed, bytes;
} result;

#define MAXRHS 8
#define MAXRES 64

static int cmpd(const void *a, const void *b)
{
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static void usage(void)
{
  fprintf(stderr, "usage: pcg_lp --case 1|2 | --mtx A | --stencil 7|19|27|125 --grid N [--tol t] [--nrhs k]\n"
                  "       [--solvers list] [--fused 0|1|2] [--sve 0|1|2] [--reps N] [--margin m]\n"
                  "       [--maxit N] [--nojacobi] [--format csr|sell|both] [--sigma S] [--csv file]\n");
  exit(1);
}

/* ------------------------------------------------------------------------------------------
 * Right-hand sides of the generic (--mtx) mode
 * ------------------------------------------------------------------------------------------ */

/* xorshift64*: deterministic and independent of the platform's rand() */
static uint64_t rng_state;
static double rng_uniform(void)          /* in (0,1) */
{
  rng_state ^= rng_state >> 12;  rng_state ^= rng_state << 25;  rng_state ^= rng_state >> 27;
  uint64_t r = rng_state * 2685821657736338717ULL;
  return ((double)(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static double rng_normal(void)           /* Box-Muller */
{
  double u1 = rng_uniform(), u2 = rng_uniform();
  return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* fixed seed per matrix: FNV-1a hash of the file name (without directory) */
static uint64_t seed_from_name(const char *path)
{
  const char *s = strrchr(path, '/');
  s = s ? s + 1 : path;
  uint64_t h = 1469598103934665603ULL;
  for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ULL; }
  return h ? h : 88172645463325252ULL;
}

/* x* of right-hand side k (0-based). k = 0: 1/sqrt(n). k >= 1: normal entries, unit 2-norm.
 * The random vectors are drawn in order from the per-matrix seed, so right-hand side k is the
 * same vector in every run. */
static void make_xstar(int n, int k, double *x)
{
  if (k == 0) {
    double v = 1.0 / sqrt((double)n);
    for (int i = 0; i < n; i++) x[i] = v;
  } else {
    double nrm = 0.0;
    for (int i = 0; i < n; i++) { x[i] = rng_normal(); nrm += x[i] * x[i]; }
    nrm = 1.0 / sqrt(nrm);
    for (int i = 0; i < n; i++) x[i] *= nrm;
  }
}

/* ------------------------------------------------------------------------------------------
 * Generated matrix (--stencil S --grid N): graph Laplacian of an N^3 grid with Neumann
 * boundaries (off-diagonals -1, diagonal = number of neighbours), plus 1 on the diagonal of
 * cell 0 (reference cell). Symmetric, positive definite, M-matrix (like the pressure matrices).
 *   stencil  7: faces                       (6 off-diagonal entries per interior row)
 *   stencil 19: faces + edges               (18)
 *   stencil 27: full 3x3x3 cube             (26)
 *   stencil 57: cells with dx^2+dy^2+dz^2 <= 5 (56)
 *   stencil 125: full 5x5x5 cube            (124)
 * Rows have sorted columns and include the diagonal entry, as read_matrix() returns them.
 * ------------------------------------------------------------------------------------------ */

static int stencil_offsets(int stencil, int off[][3])       /* includes (0,0,0); sorted by (dz,dy,dx) */
{
  int r = (stencil == 125 || stencil == 57) ? 2 : 1, m = 0;
  for (int dz = -r; dz <= r; dz++)
    for (int dy = -r; dy <= r; dy++)
      for (int dx = -r; dx <= r; dx++) {
        int a = abs(dx) + abs(dy) + abs(dz);
        int d2 = dx * dx + dy * dy + dz * dz;
        int keep = stencil == 7 ? (a <= 1) : stencil == 19 ? (a <= 2) : stencil == 57 ? (d2 <= 5) : 1;
        if (keep) { off[m][0] = dx; off[m][1] = dy; off[m][2] = dz; m++; }
      }
  return m;
}

static csr64 *generate_stencil(int N, int stencil)
{
  int off[125][3];
  const int m = stencil_offsets(stencil, off);
  const int64_t n64 = (int64_t)N * N * N;
  if (n64 >= INT_MAX) { fprintf(stderr, "grid %d: too many rows\n", N); exit(1); }
  const int n = (int)n64;

  csr64 *A = malloc(sizeof(csr64));
  A->n = n;
  A->rp = xalloc(sizeof(int) * ((size_t)n + 1));
  A->rp[0] = 0;
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    int x = i % N, y = (i / N) % N, z = i / (N * N), c = 0;
    for (int k = 0; k < m; k++) {
      int xx = x + off[k][0], yy = y + off[k][1], zz = z + off[k][2];
      if (xx >= 0 && xx < N && yy >= 0 && yy < N && zz >= 0 && zz < N) c++;
    }
    A->rp[i + 1] = c;
  }
  int64_t acc = 0;
  for (int i = 0; i < n; i++) {
    acc += A->rp[i + 1];
    if (acc > INT_MAX) { fprintf(stderr, "nnz exceeds 2^31-1: int32 row pointers cannot hold it\n"); exit(1); }
    A->rp[i + 1] = (int)acc;
  }
  A->nnz = acc;
  A->ci  = xalloc(sizeof(int) * (size_t)acc);
  A->val = xalloc(sizeof(double) * (size_t)acc);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    int x = i % N, y = (i / N) % N, z = i / (N * N);
    int p = A->rp[i], dpos = -1;
    double dsum = 0.0;
    for (int k = 0; k < m; k++) {
      int xx = x + off[k][0], yy = y + off[k][1], zz = z + off[k][2];
      if (xx < 0 || xx >= N || yy < 0 || yy >= N || zz < 0 || zz >= N) continue;
      if (off[k][0] == 0 && off[k][1] == 0 && off[k][2] == 0) {
        dpos = p;  A->ci[p] = i;  A->val[p] = 0.0;
      } else {
        A->ci[p] = (zz * N + yy) * N + xx;  A->val[p] = -1.0;  dsum += 1.0;
      }
      p++;
    }
    A->val[dpos] = dsum + (i == 0 ? 1.0 : 0.0);
  }
  return A;
}

int main(int argc, char **argv)
{
  const char *mtx = NULL, *rhs = NULL, *x0 = "", *csv = NULL, *cname = "custom";
  double tol = -1, relTol = -1;
  char solvers[256] = "fp64,fp32,fp32_p16,u16rs,u16rs_p16";
  int fused_sel = 2, reps = 5, maxit = 20000, jacobi = 1, case_mode = 0;
  int fmt_sel = 0, sigma = 1;            /* 0 CSR, 1 SELL, 2 both */
  int stencil = 0, grid = 0, nrhs_opt = 0;
  char gname[64] = "";
#ifdef USE_SVE
  int sve_sel = 2;
#else
  int sve_sel = 0;
#endif
  double margin = -1.0;                   /* < 0: default of the mode */

  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "--case") && a + 1 < argc) {
      int c = atoi(argv[++a]);
      if (c == 1) {
        cname = "3DCavity";
        mtx = "/root/matrices_Toga/3DCavity/p/p_positive.mtx";
        rhs = "/root/matrices_Toga/3DCavity/p/p_rhs_positive.mtx";
        x0  = "/root/matrices_Toga/3DCavity/p/p_initial_guess.mtx";
        tol = 1e-6;  relTol = 0.05;  case_mode = 1;
      } else if (c == 2) {
        cname = "DrivAer";
        mtx = "/root/matrices_Toga/DrivAerB10/12M/p/p_positive.mtx";
        rhs = "/root/matrices_Toga/DrivAerB10/12M/p/p_rhs_positive.mtx";
        x0  = "/root/matrices_Toga/DrivAerB10/12M/p/p_initial_guess.mtx";
        tol = 1e-7;  relTol = 0.01;  case_mode = 1;
      } else usage();
    }
    else if (!strcmp(argv[a], "--mtx") && a + 1 < argc)     { mtx = argv[++a]; case_mode = 0; }
    else if (!strcmp(argv[a], "--stencil") && a + 1 < argc) stencil = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--grid") && a + 1 < argc)    grid = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--nrhs") && a + 1 < argc)    nrhs_opt = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--tol") && a + 1 < argc)     tol = atof(argv[++a]);
    else if (!strcmp(argv[a], "--solvers") && a + 1 < argc) { strncpy(solvers, argv[++a], 255); solvers[255] = 0; }
    else if (!strcmp(argv[a], "--fused") && a + 1 < argc)   fused_sel = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--sve") && a + 1 < argc)     sve_sel = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--reps") && a + 1 < argc)    reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--margin") && a + 1 < argc)  margin = atof(argv[++a]);
    else if (!strcmp(argv[a], "--maxit") && a + 1 < argc)   maxit = atoi(argv[++a]);
    else if (!strcmp(argv[a], "--csv") && a + 1 < argc)     csv = argv[++a];
    else if (!strcmp(argv[a], "--nojacobi"))                jacobi = 0;
    else if (!strcmp(argv[a], "--format") && a + 1 < argc) {
      a++;
      if      (!strcmp(argv[a], "csr"))  fmt_sel = 0;
      else if (!strcmp(argv[a], "sell")) fmt_sel = 1;
      else if (!strcmp(argv[a], "both")) fmt_sel = 2;
      else usage();
    }
    else if (!strcmp(argv[a], "--sigma") && a + 1 < argc)   sigma = atoi(argv[++a]);
    else usage();
  }
  if (stencil || grid) {                  /* generated matrix instead of a file */
    if (case_mode || !(stencil == 7 || stencil == 19 || stencil == 27 || stencil == 125) || grid < 2) usage();
    snprintf(gname, sizeof gname, "stencil%d_grid%d", stencil, grid);
    cname = gname;  mtx = gname;
  }
  if (!mtx) usage();
  if (!case_mode) {                       /* generic matrix: relative residual, x0 = 0 */
    if (tol < 0) tol = 1e-10;
    relTol = 0.0;
    rhs = NULL;  x0 = "";
    g_stop_l2 = 1;                        /* solvers stop on the 2-norm of the residual */
  }
  if (margin < 0) margin = case_mode ? 0.5 : 1.0;
  if (tol < 0 || relTol < 0) usage();
#ifndef USE_SVE
  if (sve_sel != 0) { fprintf(stderr, "built without SVE: running scalar kernels only\n"); sve_sel = 0; }
#endif
  if (reps < 1) reps = 1;

  int nt = nthreads();
  printf("==================================================\n");
  printf("Case %s, threads %d", cname, nt);
#ifdef USE_SVE
  printf(", SVE vector length %d bits", (int)svcntb() * 8);
#endif
  printf("\n");
  if (sigma < 1) sigma = 1;
  if (fmt_sel != 0) {
    printf("  SELL-C-sigma: C = %d (FP32 family), %d (FP64), sigma = %d, compiled for VLEN = %d bits\n",
           SELL_C32, SELL_C64, sigma, SELL_VLEN);
#ifdef USE_SVE
    if ((int)svcntb() * 8 != SELL_VLEN && sve_sel != 0)
      printf("  WARNING: the machine's vector length (%d bits) differs from VLEN = %d: the SVE2 SELL\n"
             "           kernels are skipped (rebuild with make VLEN=%d)\n",
             (int)svcntb() * 8, SELL_VLEN, (int)svcntb() * 8);
#endif
  }
  int sell_sve_ok = 1;
#ifdef USE_SVE
  sell_sve_ok = (int)svcntb() * 8 == SELL_VLEN;
#endif

  double t0 = wtime();
  csr64 *A = stencil ? generate_stencil(grid, stencil) : read_matrix(mtx);
  int n = A->n;
  FILE *f = NULL;
  if (csv) f = fopen(csv, "w");

  /* ---- problems: one per right-hand side (1 with --case) ---- */
  int nrhs = case_mode ? 1 : (n < 10000 ? 5 : 3);
  if (!case_mode && nrhs_opt > 0) nrhs = nrhs_opt > MAXRHS ? MAXRHS : nrhs_opt;
  problem Ps[MAXRHS];
  double  thr_run[MAXRHS];                /* threshold handed to the solvers */

  if (case_mode) {
    setup_problem(A, rhs, x0, tol, relTol, &Ps[0]);
    thr_run[0] = Ps[0].thr;
    printf("  rows = %d, nnz = %lld (%.2f per row), read+setup %.2f s\n", n, (long long)A->nnz,
           (double)A->nnz / n, wtime() - t0);
  } else {
    printf("  rows = %d, nnz = %lld (%.2f per row), %s %.2f s\n", n, (long long)A->nnz,
           (double)A->nnz / n, stencil ? "generated" : "read", wtime() - t0);
    t0 = wtime();
    problem Pm;
    setup_matrix(A, &Pm);                 /* classification and D^{-1/2}: once per matrix */
    printf("  matrix setup (classification, scaling) %.2f s\n", wtime() - t0);
    double *xs = malloc(sizeof(double) * (size_t)n);
    double *bv = malloc(sizeof(double) * (size_t)n);
    rng_state = seed_from_name(mtx);
    for (int kr = 0; kr < nrhs; kr++) {
      make_xstar(n, kr, xs);
      spmv_csr64(A, xs, bv);              /* b = A x* in FP64 */
      setup_problem_rhs(A, &Pm, bv, tol, relTol, &Ps[kr]);   /* x0 = 0 */
      double b2 = 0.0;
      for (int i = 0; i < n; i++) b2 += bv[i] * bv[i];
      thr_run[kr] = tol * sqrt(b2);       /* ||r||_2 <= tol ||b||_2 (r0 = b) */
    }
    free(xs); free(bv);
  }

  for (int kr = 0; kr < nrhs; kr++) {
    const problem *P = &Ps[kr];
    if (case_mode)
      printf("  s = %9.3e, R0 = %9.3e, threshold R < %9.3e (branch %s: tol = %g, relTol = %g), "
             "||r0||_2/||b||_2 = %9.3e\n", P->s, P->R0, P->thr / P->s, P->branch, tol, relTol,
             P->relres0);
    else
      printf("  rhs %d (%s): ||b||_2 = %9.3e, threshold ||r||_2 < %9.3e (||r||_2/||b||_2 < %g)\n",
             kr, kr == 0 ? "x* = 1/sqrt(n)" : "x* random, unit norm", thr_run[kr] / tol,
             thr_run[kr], tol);
    if (case_mode && P->R0 < tol) printf("  R0 < tol: OpenFOAM would not iterate\n");
  }
  printf("  M-matrix: %s (%s for the 16-bit operator); FP64 r0, s, R0 (OpenFOAM's own work): %.3f ms\n",
         Ps[0].is_mmatrix ? "yes" : "NO", Ps[0].is_mmatrix ? "row-sum-preserving compensation"
                                                           : "diagonal correction", 1e3 * Ps[0].t_r0);
  printf("  solvers stop at %.2f x threshold%s; Jacobi step: %s; %d timed repetitions\n",
         margin, case_mode ? "" : " (2-norm of the recursive residual)", jacobi ? "yes" : "no", reps);
  if (case_mode)
    printf("  %-15s %-5s %-7s %-6s %6s %10s %10s %4s %9s %9s %8s %8s %7s\n", "solver", "fmt", "kernels",
           "fused", "iter", "R", "R/R0", "ok", "tmin(s)", "tmed(s)", "ms/iter", "MB/iter", "GB/s");
  else
    printf("  %-3s %-15s %-5s %-7s %-6s %6s %10s %4s %9s %9s %8s %8s %7s\n", "rhs", "solver",
           "fmt", "kernels", "fused", "iter", "relres", "ok", "tmin(s)", "tmed(s)", "ms/iter",
           "MB/iter", "GB/s");

  result res[MAXRHS][MAXRES];
  int nres[MAXRHS];
  for (int kr = 0; kr < MAXRHS; kr++) nres[kr] = 0;
  double *ch = malloc(sizeof(double) * (size_t)n);

  const char *names[5] = {"fp64", "fp32", "fp32_p16", "u16rs", "u16rs_p16"};
  for (int sidx = 0; sidx < 5; sidx++) {
    if (!strstr(solvers, names[sidx])) continue;
    /* exact token match ("fp32" must not select "fp32_p16") */
    {
      char tmp[256]; strcpy(tmp, solvers);
      int found = 0;
      for (char *tok = strtok(tmp, ","); tok; tok = strtok(NULL, ",")) if (!strcmp(tok, names[sidx])) found = 1;
      if (!found) continue;
    }
    char label[32];
    int is64 = sidx == 0, f16v = sidx >= 3, p16 = sidx == 2 || sidx == 4;
    if (is64)          strcpy(label, "PCG_FP64");
    else if (sidx == 1) strcpy(label, "PCG_FP32");
    else if (sidx == 2) strcpy(label, "PCG_FP32_p16");
    else snprintf(label, sizeof label, "PCG_%s%s", Ps[0].is_mmatrix ? "U16RS" : "U16C", p16 ? "_p16" : "");

    for (int fm = 0; fm <= 1; fm++) {
    if ((fmt_sel == 0 && fm == 1) || (fmt_sel == 1 && fm == 0)) continue;
    const char *fmtname = fm ? "sell" : "csr";
    /* The stored operator depends on the matrix only (dh, is_mmatrix), so it is built ONCE per
     * solver and format and reused for every right-hand side; only W.bh changes from one to the
     * next. With SELL and sigma > 1 the operator is P A P^T: perm[i] is the original row of row
     * i, and bh, w and the solution are permuted accordingly (outside the timed solves). */
    const problem *P0 = &Ps[0];
    const int *perm = NULL;
    op64 O64; op32 O32;
    work64 W64; work32 W32;
    double ts = wtime(), eps = 0.0;
    if (is64) {
      build_op64(A, P0, &O64);
      if (fm) { op64_to_sell(&O64, sigma);  perm = O64.perm; }
      W64.n = n;
      double **v[7] = {&W64.c, &W64.r, &W64.z, &W64.p, &W64.q, &W64.w, &W64.bh};
      for (int k = 0; k < 7; k++) *v[k] = xalloc(sizeof(double) * (size_t)n);
#pragma omp parallel
      {
        int lo, hi; prange(n, &lo, &hi);
        for (int i = lo; i < hi; i++) {
          W64.c[i] = W64.r[i] = W64.z[i] = W64.p[i] = W64.q[i] = 0.0;
          /* w = D^{1/2} 1 (L1 stop) or a_ii = D (L2 stop: nu = sum w r^2) */
          const int pi = perm ? perm[i] : i;
          W64.w[i] = g_stop_l2 ? 1.0 / (P0->dh[pi] * P0->dh[pi]) : 1.0 / P0->dh[pi];
          W64.bh[i] = P0->bh[pi];
        }
      }
    } else {
      build_op32(A, P0, f16v, &O32, &eps);
      if (fm) { op32_to_sell(&O32, sigma);  perm = O32.perm; }
      W32.n = n;
      float **v[7] = {&W32.c, &W32.r, &W32.z, &W32.p, &W32.q, &W32.w, &W32.bh};
      for (int k = 0; k < 7; k++) *v[k] = xalloc(sizeof(float) * (size_t)n);
      W32.h = xalloc(sizeof(f16) * (size_t)n);
#pragma omp parallel
      {
        int lo, hi; prange(n, &lo, &hi);
        for (int i = lo; i < hi; i++) {
          W32.c[i] = W32.r[i] = W32.z[i] = W32.p[i] = W32.q[i] = 0.0f;  W32.h[i] = (f16)0.0f;
          const int pi = perm ? perm[i] : i;
          W32.w[i] = g_stop_l2 ? (float)(1.0 / (P0->dh[pi] * P0->dh[pi])) : (float)(1.0 / P0->dh[pi]);
          W32.bh[i] = (float)P0->bh[pi];
        }
      }
    }
    ts = wtime() - ts;
    printf("  %s [%s]: setup (scaling, conversion%s%s, first touch) %.3f s", label, fmtname,
           f16v ? ", compensation" : "", fm ? ", SELL" : "", ts);
    if (!is64) printf(", ||A~ - Ah||_inf = %.2e", eps);
    if (fm) {
      const int64_t nnz = is64 ? O64.nnz : O32.nnz, ns = is64 ? O64.nstored : O32.nstored;
      printf(", C = %d, sigma = %d, padding %.2f %% (%lld stored / %lld)", is64 ? O64.C : O32.C,
             sigma, 100.0 * (double)(ns - nnz) / (double)(nnz > 0 ? nnz : 1), (long long)ns,
             (long long)nnz);
    }
    printf("\n");

    for (int kr = 0; kr < nrhs; kr++) {
      const problem *P = &Ps[kr];
      if (kr > 0) {                       /* refresh the right-hand side of the correction system */
        if (is64) {
#pragma omp parallel
          {
            int lo, hi; prange(n, &lo, &hi);
            for (int i = lo; i < hi; i++) W64.bh[i] = P->bh[perm ? perm[i] : i];
          }
        } else {
#pragma omp parallel
          {
            int lo, hi; prange(n, &lo, &hi);
            for (int i = lo; i < hi; i++) W32.bh[i] = (float)P->bh[perm ? perm[i] : i];
          }
        }
      }

      for (int kv = 0; kv <= 1; kv++) {
        if ((sve_sel == 0 && kv == 1) || (sve_sel == 1 && kv == 0)) continue;
        if (kv == 1 && fm == 1 && !sell_sve_ok) continue;    /* SELL chunk != vector length */
        for (int fu = 0; fu <= 1; fu++) {
          if ((fused_sel == 0 && fu == 1) || (fused_sel == 1 && fu == 0)) continue;
          solver_opts o = { fu, p16, jacobi, margin, maxit };
          solver_stats st;
          double *times = malloc(sizeof(double) * (size_t)reps);
          for (int rep = -1; rep < reps; rep++) {           /* rep -1: warm-up */
            if (is64) {
              const kern64 *K = &kern64_scalar;
#ifdef USE_SVE
              if (kv) K = &kern64_sve;
#endif
              pcg64(&O64, K, &W64, thr_run[kr], &o, &st);
            } else {
              const kern32 *K = &kern32_scalar;
#ifdef USE_SVE
              if (kv) K = &kern32_sve;
#endif
              pcg32(&O32, K, &W32, thr_run[kr], &o, &st);
            }
            if (rep >= 0) times[rep] = st.t;
          }
          for (int i = 0; i < n; i++) ch[perm ? perm[i] : i] = is64 ? W64.c[i] : (double)W32.c[i];
          result *R = &res[kr][nres[kr]++];
          strcpy(R->solver, label);
          R->fused = fu;  R->sve = kv;  R->fmt = fm;  R->iter = st.iter;  R->brk = st.breakdown;
          final_check(A, P, ch, &R->R, &R->relres);
          R->red = R->R / P->R0;
          if (case_mode) R->ok = R->R < fmax(tol, relTol * P->R0);   /* OpenFOAM criterion */
          else           R->ok = R->relres <= tol;                   /* true relative residual */
          qsort(times, (size_t)reps, sizeof(double), cmpd);
          R->tmin = times[0];  R->tmed = times[reps / 2];
          R->bytes = st.bytes;
          free(times);
          double per = st.iter > 0 ? st.iter : 1;
          if (case_mode)
            printf("  %-15s %-5s %-7s %-6s %6d %10.3e %10.3e %4s %9.4f %9.4f %8.3f %8.1f %7.1f%s\n",
                   label, fmtname, kv ? "sve2" : "scalar", fu ? "fused" : "-", st.iter, R->R, R->red,
                   R->ok ? "yes" : "NO", R->tmin, R->tmed, 1e3 * R->tmin / per, 1e-6 * st.bytes / per,
                   1e-9 * st.bytes / R->tmin, st.breakdown ? "  (breakdown)" : "");
          else
            printf("  %-3d %-15s %-5s %-7s %-6s %6d %10.3e %4s %9.4f %9.4f %8.3f %8.1f %7.1f%s\n",
                   kr, label, fmtname, kv ? "sve2" : "scalar", fu ? "fused" : "-", st.iter, R->relres,
                   R->ok ? "yes" : "NO", R->tmin, R->tmed, 1e3 * R->tmin / per, 1e-6 * st.bytes / per,
                   1e-9 * st.bytes / R->tmin, st.breakdown ? "  (breakdown)" : "");
          if (csv) {
            if (f) {
              fprintf(f, "%s,%d,%s,%s,%d,%s,%d,%.6e,%.6e,%.6e,%d,%.6e,%.6e,%.6e,%d,%d,%.6e,%s,%d\n", cname, n, label,
                      kv ? "sve2" : "scalar", fu, jacobi ? "jacobi" : "nojacobi", st.iter, R->R, R->red,
                      R->relres, R->ok, R->tmin, R->tmed, st.bytes, nt, kr, 1e3 * R->tmin / per,
                      fmtname, fm ? sigma : 0);
            }
          }
        }
      }
    }
    if (is64) {
      free_op64(&O64);
      free(W64.c); free(W64.r); free(W64.z); free(W64.p); free(W64.q); free(W64.w); free(W64.bh);
    } else {
      free_op32(&O32);
      free(W32.c); free(W32.r); free(W32.z); free(W32.p); free(W32.q); free(W32.w); free(W32.bh); free(W32.h);
    }
    }   /* formats */
  }

  /* summary (per right-hand side): time relative to PCG_FP64 and PCG_FP32 with the same kernels
   * and fusion, and to unfused scalar PCG_FP64 */
  for (int kr = 0; kr < nrhs; kr++) {
    result *rs = res[kr];
    int m = nres[kr];
    if (case_mode)
      printf("  --- time (tmin) relative to PCG_FP64 / PCG_FP32 with the same format, kernels and fusion,"
             " and to unfused scalar PCG_FP64 ---\n");
    else
      printf("  --- rhs %d: time (tmin) relative to PCG_FP64 / PCG_FP32 with the same format, kernels and"
             " fusion, and to unfused scalar PCG_FP64 ---\n", kr);
    for (int i = 0; i < m; i++) {
      double r64 = NAN, r32 = NAN, rbase = NAN;
      for (int j = 0; j < m; j++) {
        if (rs[j].sve != rs[i].sve || rs[j].fused != rs[i].fused || rs[j].fmt != rs[i].fmt) continue;
        if (!strcmp(rs[j].solver, "PCG_FP64")) r64 = rs[i].tmin / rs[j].tmin;
        if (!strcmp(rs[j].solver, "PCG_FP32")) r32 = rs[i].tmin / rs[j].tmin;
      }
      for (int j = 0; j < m; j++)
        if (!strcmp(rs[j].solver, "PCG_FP64") && !rs[j].sve && !rs[j].fused && !rs[j].fmt) rbase = rs[i].tmin / rs[j].tmin;
      printf("  %-15s %-5s %-7s %-6s  vs FP64 %6.3f   vs FP32 %6.3f   vs FP64 CSR unfused scalar %6.3f\n",
             rs[i].solver, rs[i].fmt ? "sell" : "csr", rs[i].sve ? "sve2" : "scalar",
             rs[i].fused ? "fused" : "-", r64, r32, rbase);
    }
  }
  
  if (f) fclose(f);

  free(ch);
  return 0;
}
