/*
 * solvers.c -- PCG on the stored Jacobi-scaled operator, unfused or fused, with or without an
 *              FP16 copy of the search vector (FP32 family), and the FP64 reference.
 *
 * All solvers start from c = 0 on the correction system A~ c = bh (bh = D^{-1/2} r0, r0
 * computed in FP64 in setup.c) and stop when the recursive residual satisfies
 *   nu = sum_i w_i |r_i| <= margin * thr,   w = D_A^{1/2} ones,
 * i.e., the L1 norm of the residual of the original system, thr = max(tol, relTol*R0)*s
 * (OpenFOAM's criterion).
 * With g_stop_l2 = 1 (generic matrices) the test is instead nu = sum w_i r_i^2 <= (margin*thr)^2,
 * with w_i = a_ii (so nu = ||b - Ax||_2^2 of the original system) and thr = tol*||b||_2.
 *
 * Unfused (one pass per operation, 18 vector accesses per row and iteration with Jacobi):
 *   q = A p;  gamma = p'q;  c += alpha p;  r -= alpha q;  nu = ||w.*r||_1;
 *   z = invd.*r;  rho = r'z;  p = z + beta p
 * Fused (12 accesses with Jacobi, 10 without):
 *   K1: q = A p with gamma = p'q;   K2: c, r updates with rho and nu;   K3: p = invd.*r + beta p
 * FP16 copy of p (Algorithm 2 of the paper, consistent formulation): the SpMV gathers from
 *   h = fl16(p/s), s a power of two; c and r are updated along h; alpha = sigma/gamma with
 *   sigma = r'h, gamma = h'(A h) (the factor s cancels). Unfused: s = 2^ceil(log2 ||p||_inf)
 *   (one more pass); fused: s from the bound ||p_new||_inf <= max|invd.*r| + |beta| ||p_old||_inf,
 *   whose terms come from K2 and from the previous K3, so no extra pass is needed.
 *
 * The bytes moved are accumulated with a simple model: every vector element read or written
 * once per pass; SpMV = values + column indices + row pointers + diagonal + operand (read once)
 * + result. This is the compulsory traffic; the actual traffic of the gather may be larger.
 */
#include "pcg_lp.h"
#include <math.h>

static float pow2ceil(float x)
{
  if (!(x > 0.0f) || !isfinite(x)) return 1.0f;
  int e;
  frexpf(x, &e);                    /* x = m 2^e, m in [0.5, 1) */
  return ldexpf(1.0f, e);           /* >= x */
}

/* SpMV bytes: values and column indices of the stored entries (SELL: including padding), row
 * pointers (CSR: 4 B per row) or chunk offsets (SELL: 8 B per chunk), diagonal, operand read
 * once and result */
static double spmv_bytes32(const op32 *A, int xbytes)
{
  double n = A->n, ns = (double)A->nstored;
  int vb = A->vtype == VAL_F16 ? 2 : 4;
  double ptrs = A->fmt == FMT_SELL ? 8.0 * (A->nchunks + 1) : 4.0 * (n + 1);
  return ns * (vb + 4) + ptrs + 4.0 * n /* diag */ + xbytes * n + 4.0 * n /* y */;
}

static double spmv_bytes64(const op64 *A)
{
  double n = A->n, ns = (double)A->nstored;
  double ptrs = A->fmt == FMT_SELL ? 8.0 * (A->nchunks + 1) : 4.0 * (n + 1);
  return ns * 12.0 + ptrs + 8.0 * n + 8.0 * n + 8.0 * n;
}

/* ============================================================== FP32 family */

void pcg32(const op32 *A, const kern32 *K, work32 *W, double thr, const solver_opts *o,
           solver_stats *st)
{
  const int n = A->n;
  const float *invd = o->jacobi ? A->invd : NULL;
  const int J = o->jacobi ? 1 : 0;
  const double lim0 = o->margin * thr, N = n;
  const double lim = g_stop_l2 ? lim0 * lim0 : lim0;   /* L2 mode: nu is a squared norm */
  float *c = W->c, *r = W->r, *z = W->z, *p = W->p, *q = W->q;
  const float *w = W->w, *bh = W->bh;
  f16 *h = W->h;
  double rho = 0.0, rho_new, nu, gamma, sigma = 0.0, bytes = 0.0;
  int it = 0, brk = 0;
  const double bsp = spmv_bytes32(A, o->p16 ? 2 : 4);

  double t0 = wtime();

  if (!o->fused && !o->p16) {
    /* ---------------------------------------------------- unfused, FP32 p */
    K->copy_zero(n, bh, r, c);                            bytes += 12 * N;
    float *zz = r;
    if (J) { K->mul(n, invd, r, z); zz = z;               bytes += 12 * N; }
    rho = K->dot(n, r, zz);                               bytes += (J ? 8 : 4) * N;
    nu  = K->norm1w(n, w, r);                             bytes += 8 * N;
    K->xpby(n, zz, 0.0f, p);                              bytes += 8 * N;     /* p = z */
    while (!(nu <= lim) && it < o->maxit) {
      K->spmv(A, p, NULL, q, NULL);                       bytes += bsp;
      gamma = K->dot(n, p, q);                            bytes += 8 * N;
      if (!(gamma > 0.0)) { brk = 1; break; }
      float alpha = (float)(rho / gamma);
      K->axpy(n, alpha, p, c);                            bytes += 12 * N;
      K->axpy(n, -alpha, q, r);                           bytes += 12 * N;
      nu = K->norm1w(n, w, r);                            bytes += 8 * N;
      it++;
      if (nu <= lim) break;
      if (J) { K->mul(n, invd, r, z);                     bytes += 12 * N; }
      rho_new = K->dot(n, r, zz);                         bytes += (J ? 8 : 4) * N;
      float beta = (float)(rho_new / rho);
      rho = rho_new;
      K->xpby(n, zz, beta, p);                            bytes += 12 * N;
    }
  } else if (o->fused && !o->p16) {
    /* ---------------------------------------------------- fused, FP32 p */
    K->k0(n, bh, invd, w, c, r, p, &rho, &nu, NULL);      bytes += (5 + J) * 4 * N;
    while (!(nu <= lim) && it < o->maxit) {
      K->spmv(A, p, NULL, q, &gamma);                     bytes += bsp;           /* K1 */
      if (!(gamma > 0.0)) { brk = 1; break; }
      float alpha = (float)(rho / gamma);
      K->k2(n, alpha, c, p, NULL, r, q, invd, w, &rho_new, &nu, NULL);           /* K2 */
                                                          bytes += (7 + J) * 4 * N;
      it++;
      if (nu <= lim) break;
      float beta = (float)(rho_new / rho);
      rho = rho_new;
      K->k3(n, beta, r, invd, p, NULL, 1.0f, NULL, NULL); bytes += (3 + J) * 4 * N; /* K3 */
    }
  } else if (!o->fused && o->p16) {
    /* ---------------------------------------------------- unfused, FP16 copy of p */
    K->copy_zero(n, bh, r, c);                            bytes += 12 * N;
    nu = K->norm1w(n, w, r);                              bytes += 8 * N;
    float *zz = J ? z : r;
    double rho_prev = 1.0;
    while (!(nu <= lim) && it < o->maxit) {
      if (J) { K->mul(n, invd, r, z);                     bytes += 12 * N; }
      rho = K->dot(n, r, zz);                             bytes += (J ? 8 : 4) * N;
      float beta = it == 0 ? 0.0f : (float)(rho / rho_prev);
      K->xpby(n, zz, beta, p);                            bytes += (it == 0 ? 8 : 12) * N;
      float s = pow2ceil(K->maxabs(n, p));                bytes += 4 * N;
      K->cvt_h(n, p, 1.0f / s, h);                        bytes += 6 * N;
      sigma = K->dot_h(n, r, h);                          bytes += 6 * N;
      K->spmv(A, NULL, h, q, NULL);                       bytes += bsp;
      gamma = K->dot_h(n, q, h);                          bytes += 6 * N;
      if (!(gamma > 0.0)) { brk = 1; break; }
      float alpha = (float)(sigma / gamma);
      K->axpy_h(n, alpha, h, c);                          bytes += 10 * N;
      K->axpy(n, -alpha, q, r);                           bytes += 12 * N;
      nu = K->norm1w(n, w, r);                            bytes += 8 * N;
      rho_prev = rho;
      it++;
    }
  } else {
    /* ---------------------------------------------------- fused, FP16 copy of p */
    float pmax, tmax;
    K->k0(n, bh, invd, w, c, r, p, &rho, &nu, &pmax);     bytes += (5 + J) * 4 * N;
    float s = pow2ceil(pmax);
    K->cvt_h(n, p, 1.0f / s, h);                          bytes += 6 * N;     /* once */
    sigma = K->dot_h(n, r, h);                            bytes += 6 * N;     /* once */
    while (!(nu <= lim) && it < o->maxit) {
      K->spmv(A, NULL, h, q, &gamma);                     bytes += bsp;           /* K1 */
      if (!(gamma > 0.0)) { brk = 1; break; }
      float alpha = (float)(sigma / gamma);
      K->k2(n, alpha, c, NULL, h, r, q, invd, w, &rho_new, &nu, &tmax);          /* K2 */
                                                          bytes += (6 + J) * 4 * N + 2 * N;
      it++;
      if (nu <= lim) break;
      float beta = (float)(rho_new / rho);
      rho = rho_new;
      s = pow2ceil(tmax + fabsf(beta) * pmax);
      K->k3(n, beta, r, invd, p, h, 1.0f / s, &sigma, &pmax);                    /* K3 */
                                                          bytes += (3 + J) * 4 * N + 2 * N;
    }
  }

  st->t = wtime() - t0;
  st->iter = it;
  st->breakdown = brk;
  st->nu = nu;
  st->converged = nu <= lim;
  st->bytes = bytes;
}

/* ============================================================== FP64 */

void pcg64(const op64 *A, const kern64 *K, work64 *W, double thr, const solver_opts *o,
           solver_stats *st)
{
  const int n = A->n;
  const double *invd = o->jacobi ? A->invd : NULL;
  const int J = o->jacobi ? 1 : 0;
  const double lim0 = o->margin * thr, N = n;
  const double lim = g_stop_l2 ? lim0 * lim0 : lim0;   /* L2 mode: nu is a squared norm */
  double *c = W->c, *r = W->r, *z = W->z, *p = W->p, *q = W->q;
  const double *w = W->w, *bh = W->bh;
  double rho, rho_new, nu, gamma, bytes = 0.0;
  int it = 0, brk = 0;
  const double bsp = spmv_bytes64(A);

  double t0 = wtime();
  if (!o->fused) {
    K->copy_zero(n, bh, r, c);                            bytes += 24 * N;
    double *zz = r;
    if (J) { K->mul(n, invd, r, z); zz = z;               bytes += 24 * N; }
    rho = K->dot(n, r, zz);                               bytes += (J ? 16 : 8) * N;
    nu  = K->norm1w(n, w, r);                             bytes += 16 * N;
    K->xpby(n, zz, 0.0, p);                               bytes += 16 * N;
    while (!(nu <= lim) && it < o->maxit) {
      K->spmv(A, p, q, NULL);                             bytes += bsp;
      gamma = K->dot(n, p, q);                            bytes += 16 * N;
      if (!(gamma > 0.0)) { brk = 1; break; }
      double alpha = rho / gamma;
      K->axpy(n, alpha, p, c);                            bytes += 24 * N;
      K->axpy(n, -alpha, q, r);                           bytes += 24 * N;
      nu = K->norm1w(n, w, r);                            bytes += 16 * N;
      it++;
      if (nu <= lim) break;
      if (J) { K->mul(n, invd, r, z);                     bytes += 24 * N; }
      rho_new = K->dot(n, r, zz);                         bytes += (J ? 16 : 8) * N;
      double beta = rho_new / rho;
      rho = rho_new;
      K->xpby(n, zz, beta, p);                            bytes += 24 * N;
    }
  } else {
    K->k0(n, bh, invd, w, c, r, p, &rho, &nu);            bytes += (5 + J) * 8 * N;
    while (!(nu <= lim) && it < o->maxit) {
      K->spmv(A, p, q, &gamma);                           bytes += bsp;
      if (!(gamma > 0.0)) { brk = 1; break; }
      double alpha = rho / gamma;
      K->k2(n, alpha, c, p, r, q, invd, w, &rho_new, &nu);
                                                          bytes += (7 + J) * 8 * N;
      it++;
      if (nu <= lim) break;
      double beta = rho_new / rho;
      rho = rho_new;
      K->k3(n, beta, r, invd, p);                         bytes += (3 + J) * 8 * N;
    }
  }
  st->t = wtime() - t0;
  st->iter = it;
  st->breakdown = brk;
  st->nu = nu;
  st->converged = nu <= lim;
  st->bytes = bytes;
}
