function  [x, stats] = cg_fp64_p16(m, rows, cols, values, M, b, xi, max_iter, tol_res, conv_criterion)
%
% Preconditioned CG
% A stored in FP64, p stored in BF16, arithmetic in FP64
% (cg_p32 with BF16 instead of FP32 for p)
%

  bf = @(v) double(bf16_to_single(double_to_bf16(v)));   % store a double vector in BF16

  x    = xi;
  r    = b - spmv(m, rows, cols, values, x);   % FP64
  u    = M.*r;                                 % preconditioner applied in FP64
  rho  = r'*u;
  p    = bf(u);                                % p is stored in BF16
  res0 = sqrt(r'*r);
  rnrm = res0;

  stats.breakdown   = false;
  stats.iter        = 0;
  stats.convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while (stats.iter < max_iter) && (stats.convergence == 0)

    rho_prev = rho;
    s   = spmv(m, rows, cols, values, p);      % FP64 matrix, BF16-valued p, FP64 arithmetic
    pAp = p'*s;
    if pAp <= 0, stats.breakdown = true; break; end
    alpha = rho_prev/pAp;
    x     = x + alpha*p;
    r     = r - alpha*s;
    stats.iter = stats.iter + 1;

    rnrm = norm(r);
    stats.convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats.convergence) break; end

    u    = M.*r;
    rho  = r'*u;
    beta = rho/rho_prev;
    p    = bf(u + beta*p);                     % computed in FP64, stored in BF16
  end

  stats.residual = norm(b - spmv(m, rows, cols, values, x));

end
