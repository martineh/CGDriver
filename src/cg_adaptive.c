/*
 * cg_adaptive.c -- [x, stats] = cg_adaptive(m, S, M, b, xi, max_iter,
 *                                           tol_res, conv_criterion)
 *
 * Preconditioned CG (cg_adaptive.m) in FP64, with the matrix split by
 * magnitude into FP64, FP32 and BF16 parts (adaptive_split): every product
 * with A is spmv_adaptive(S, x) = A1*x + A2*x + A3*x.  The rest is cg.c.
 */
#include <math.h>
#include <stdlib.h>

#include "cg_tests.h"

void cg_adaptive(int m, const adaptive_t *S,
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
  copy(m, xi, x);                                   /* x = xi;                                 */
  spmv_adaptive(S, x, s);                           /* r = b - spmv_adaptive(S, x);            */
  copy(m, b, r);  axpy(m, -1.0, s, r);
  vmul(m, M, r, u);                                 /* u = M.*r;     (preconditioner)          */
  copy(m, u, p);                                    /* p = u;                                  */
  rho  = dot(m, r, u);                              /* rho  = r'*u;                            */
  res0 = sqrt(dot(m, r, r));                        /* res0 = sqrt(r'*r);                      */
  rnrm = res0;                                      /* rnrm = res0;                            */
  stats->breakdown = false;

  stats->iter        = 0;
  stats->convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while ((stats->iter < max_iter) && (stats->convergence == 0)) {

    rho_prev = rho;                                 /* rho_prev = rho;                         */
    spmv_adaptive(S, p, s);                         /* s = spmv_adaptive(S, p);                */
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

  /* Statistics: stats.residual = norm(b - spmv_adaptive(S, x)); */
  spmv_adaptive(S, x, s);
  copy(m, b, r);  axpy(m, -1.0, s, r);
  stats->residual = nrm2(m, r);

  free(r);  free(u);  free(p);  free(s);
}
