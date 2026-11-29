/*
 * cg.c -- Preconditioned CG, line by line as in cg.m.
 *
 *   cg       : FP64 matrix, vectors and arithmetic
 *   cg_fp32  : FP32 matrix, vectors and arithmetic (the inner solver of
 *              cg_mpir; in Octave, the same cg.m called with single data)
 *
 * The comment at the end of each line is the Octave statement it implements.
 * Work vectors r, u, p, s are allocated here, as Octave does implicitly.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg(int m, const int *rows, const int *cols, const double *values,
        const double *M, const double *b, const double *xi,
        int max_iter, double tol_res, const char *conv_criterion,
        double *x, cg_stats_t *stats)
{
  double *r = xmalloc((size_t) m * sizeof(double));
  double *u = xmalloc((size_t) m * sizeof(double));
  double *p = xmalloc((size_t) m * sizeof(double));
  double *s = xmalloc((size_t) m * sizeof(double));
  double rho, rho_prev, pAp, alpha, beta, res0, rnrm;

  /* start of CG */
  copy(m, xi, x);                                   /* x  = xi;                                */
  spmv(m, rows, cols, values, x, s);                /* s0 = spmv(m, rows, cols, values, x);    */
  copy(m, b, r);  axpy(m, -1.0, s, r);              /* r  = b - s0;                            */
  vmul(m, M, r, u);                                 /* u  = M.*r;    (preconditioner)          */
  copy(m, u, p);                                    /* p  = u;                                 */
  rho  = dot(m, r, u);                              /* rho  = r'*u;                            */
  res0 = sqrt(dot(m, r, r));                        /* res0 = sqrt(r'*r);                      */
  rnrm = res0;                                      /* rnrm = res0;                            */
  stats->breakdown = false;

  stats->iter        = 0;
  stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv(m, rows, cols, values, p, s);              /* s = spmv(m, rows, cols, values, p);     */
    pAp = dot(m, p, s);                             /* pAp = p'*s;                             */
    if (pAp <= 0) { stats->breakdown = true; break; }
    alpha = rho_prev / pAp;                         /* alpha = rho_prev/pAp;                   */
    axpy(m,  alpha, p, x);                          /* x = x+alpha*p;                          */
    axpy(m, -alpha, s, r);                          /* r = r-alpha*s;                          */
    stats->iter = stats->iter + 1;

    rnrm = nrm2(m, r);                              /* rnrm = norm(r);                         */
    stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats->convergence) break;

    vmul(m, M, r, u);                               /* u = M.*r;     (preconditioner)          */
    rho  = dot(m, r, u);                            /* rho = r'*u;                             */
    beta = rho / rho_prev;                          /* beta = rho/rho_prev;                    */
    aypx(m, beta, u, p);                            /* p = u+beta*p;                           */
  }

  /* Statistics: stats.residual = norm(b - spmv(m, rows, cols, values, x)); */
  spmv(m, rows, cols, values, x, s);
  copy(m, b, r);  axpy(m, -1.0, s, r);
  stats->residual = nrm2(m, r);

  free(r);  free(u);  free(p);  free(s);
}

void cg_fp32(int m, const int *rows, const int *cols, const float *values,
             const float *M, const float *b, const float *xi,
             int max_iter, double tol_res, const char *conv_criterion,
             float *x, cg_stats_t *stats)
{
  float *r = xmalloc((size_t) m * sizeof(float));
  float *u = xmalloc((size_t) m * sizeof(float));
  float *p = xmalloc((size_t) m * sizeof(float));
  float *s = xmalloc((size_t) m * sizeof(float));
  float rho, rho_prev, pAp, alpha, beta, res0, rnrm;

  /* start of CG */
  copy_fp32(m, xi, x);                              /* x  = xi;                                */
  spmv_fp32(m, rows, cols, values, x, s);           /* s0 = spmv(m, rows, cols, values, x);    */
  copy_fp32(m, b, r);  axpy_fp32(m, -1.0f, s, r);   /* r  = b - s0;                            */
  vmul_fp32(m, M, r, u);                            /* u  = M.*r;    (preconditioner)          */
  copy_fp32(m, u, p);                               /* p  = u;                                 */
  rho  = dot_fp32(m, r, u);                         /* rho  = r'*u;                            */
  res0 = sqrtf(dot_fp32(m, r, r));                  /* res0 = sqrt(r'*r);                      */
  rnrm = res0;                                      /* rnrm = res0;                            */
  stats->breakdown = false;

  stats->iter        = 0;
  stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv_fp32(m, rows, cols, values, p, s);         /* s = spmv(m, rows, cols, values, p);     */
    pAp = dot_fp32(m, p, s);                        /* pAp = p'*s;                             */
    if (pAp <= 0) { stats->breakdown = true; break; }
    alpha = rho_prev / pAp;                         /* alpha = rho_prev/pAp;                   */
    axpy_fp32(m,  alpha, p, x);                     /* x = x+alpha*p;                          */
    axpy_fp32(m, -alpha, s, r);                     /* r = r-alpha*s;                          */
    stats->iter = stats->iter + 1;

    rnrm = nrm2_fp32(m, r);                         /* rnrm = norm(r);                         */
    stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats->convergence) break;

    vmul_fp32(m, M, r, u);                          /* u = M.*r;     (preconditioner)          */
    rho  = dot_fp32(m, r, u);                       /* rho = r'*u;                             */
    beta = rho / rho_prev;                          /* beta = rho/rho_prev;                    */
    aypx_fp32(m, beta, u, p);                       /* p = u+beta*p;                           */
  }

  /* Statistics: stats.residual = norm(b - spmv(m, rows, cols, values, x)); */
  spmv_fp32(m, rows, cols, values, x, s);
  copy_fp32(m, b, r);  axpy_fp32(m, -1.0f, s, r);
  stats->residual = nrm2_fp32(m, r);

  free(r);  free(u);  free(p);  free(s);
}
