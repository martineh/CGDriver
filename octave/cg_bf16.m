function  [x, stats] = cg_bf16(m, rows, cols, values, M, b, xi, max_iter, tol_res, conv_criterion)
%
% Preconditioned CG with the matrix and every vector stored in BF16,
% arithmetic in FP32 (the inner solver of cg_mpir_bf16).
%
% values, M, b and xi are BF16 bit patterns (uint16, as single_to_bf16.m);
% x is returned the same way.  Each operation is done in single and its
% vector result is rounded to BF16 when it is stored (bf below).  The
% scalars rho, pAp, alpha, beta and the norms are single.
%

  bf = @(v) bf16_to_single(single_to_bf16(v));   % round a single vector to BF16

  A  = bf16_to_single(values);                   % BF16 values, as single
  Ms = bf16_to_single(M);
  bs = bf16_to_single(b);

  x    = bf16_to_single(xi);
  s    = bf(spmv(m, rows, cols, A, x));          % BF16 matrix and x, FP32 arithmetic
  r    = bf(bs - s);
  u    = bf(Ms.*r);                              % preconditioner applied in FP32
  p    = u;
  rho  = r'*u;
  res0 = sqrt(r'*r);
  rnrm = res0;

  stats.breakdown   = false;
  stats.iter        = 0;
  stats.convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while (stats.iter < max_iter) && (stats.convergence == 0)

    rho_prev = rho;
    s   = bf(spmv(m, rows, cols, A, p));         % BF16 matrix and p, FP32 arithmetic
    pAp = p'*s;
    if pAp <= 0, stats.breakdown = true; break; end
    alpha = rho_prev/pAp;
    x     = bf(x + alpha*p);
    r     = bf(r - alpha*s);
    stats.iter = stats.iter + 1;

    rnrm = norm(r);
    stats.convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats.convergence) break; end

    u    = bf(Ms.*r);
    rho  = r'*u;
    beta = rho/rho_prev;
    p    = bf(u + beta*p);                       % computed in FP32, stored in BF16
  end

  stats.residual = norm(bf(bs - bf(spmv(m, rows, cols, A, x))));
  x = single_to_bf16(x);                         % BF16 bit patterns

end
