function [x, stats] = cg_mpir64_bf16(m, rows, cols, values, M, b, x, max_outer, tol_outer, ...
                                     max_inner, tol_inner, conv_criterion)
%
% Mixed-precision iterative refinement with BF16 PCG
% (cg_mpir with cg_bf16 as the inner solver).
%
% A, b, x0: FP64
% Outer residual and solution update: FP64
% Inner PCG solve: matrix and vectors stored in BF16, FP32 arithmetic (cg_bf16)
%

% Initial residual in FP64
  r    = b - spmv(m, rows, cols, values, x);
  res0 = norm(r);
  rnrm = res0;

  stats.outer_iter = 0;
  stats.inner_iter = [];
  stats.residual   = rnrm;
  stats.converged  = false;
  stats.breakdown  = false;

% Nothing to do if the initial guess is already exact
  if res0 == 0
    stats.converged = true;
    return;
  end

% Convert the matrix once for the inner solver (FP64 -> BF16, one rounding)
  values16 = double_to_bf16(values);
  M16      = double_to_bf16(M);

  inner_iter = zeros(max_outer, 1);
  r = r / rnrm;                     % normalized residual (rnrm > 0 here)

  for k = 1:max_outer

    % Convert the normalized FP64 residual to BF16
    r16  = double_to_bf16(r);
    y016 = zeros(size(r16), 'uint16');           % BF16 zeros

    % Solve A16*y16 = r16 using the BF16 PCG
    [y16, inner_stats] = cg_bf16(m, rows, cols, values16, M16, r16, y016, ...
                                 max_inner, tol_inner, conv_criterion);
    inner_iter(k) = inner_stats.iter;

    % Record a breakdown in the inner solve (reported by the display routine)
    if inner_stats.breakdown
      stats.breakdown = true;
    end

    % Update solution in FP64 (undo the normalization).
    % After a breakdown, y16 is still the last valid iterate of the inner solve.
    x = x + rnrm * double(bf16_to_single(y16));

    % Recompute true residual in FP64
    rnrm_prev = rnrm;
    r         = b - spmv(m, rows, cols, values, x);
    rnrm      = norm(r);

    stats.outer_iter = k;
    stats.residual   = rnrm;

    % Relative residual criterion, the same one used by check_convergence
    if rnrm <= tol_outer * res0
      stats.converged = true;
      break;
    end

    % Stop on NaN/Inf or an exactly zero residual before normalizing
    if ~isfinite(rnrm) || rnrm == 0
      break;
    end

    % Stop if the inner solve broke down and the outer residual did not improve
    if inner_stats.breakdown && rnrm >= rnrm_prev
      break;
    end

    r = r / rnrm;

  end

  stats.inner_iter = inner_iter(1:stats.outer_iter);

end
