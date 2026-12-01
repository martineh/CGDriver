function  [x, stats] = cg_s32(m, rows, cols, values, M, b, xi, max_iter, tol_res, conv_criterion)
%
% Preconditioned CG
% A, vectors and scalars stored in FP32, arithmetic in FP64
% (inputs values, M, b, xi are single; x is returned as single)
%
% Every operation reads FP32 data, computes in FP64 (the sums of spmv, r'*u
% and norm included) and rounds its result, vector or scalar, to FP32 when it
% is stored.  fp32(v) = double(single(v)) emulates that store: the value is
% FP32, but it is kept as a double so that the next operation is done in FP64.
%

  fp32   = @(v) double(single(v));      % store in FP32

  values = double(values);              % exact: the data are FP32 already
  M      = double(M);
  b      = double(b);

  x    = double(xi);
  s0   = fp32(spmv(m, rows, cols, values, x));   % FP32 matrix, FP64 arithmetic
  r    = fp32(b - s0);
  u    = fp32(M.*r);                             % preconditioner
  p    = u;
  rho  = fp32(r'*u);
  res0 = fp32(sqrt(fp32(r'*r)));
  rnrm = res0;

  stats.breakdown   = false;
  stats.iter        = 0;
  stats.convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);

  while (stats.iter < max_iter) && (stats.convergence == 0)

    rho_prev = rho;
    s   = fp32(spmv(m, rows, cols, values, p));
    pAp = fp32(p'*s);
    if pAp <= 0, stats.breakdown = true; break; end
    alpha = fp32(rho_prev/pAp);
    x     = fp32(x + alpha*p);
    r     = fp32(r - alpha*s);
    stats.iter = stats.iter + 1;

    rnrm = fp32(norm(r));
    stats.convergence = check_convergence(rnrm, res0, tol_res, conv_criterion);
    if (stats.convergence) break; end

    u    = fp32(M.*r);
    rho  = fp32(r'*u);
    beta = fp32(rho/rho_prev);
    p    = fp32(u + beta*p);
  end

  stats.residual = fp32(norm(fp32(b - fp32(spmv(m, rows, cols, values, x)))));
  x = single(x);

end
