function [] = run_test_cg_mpir64_bf16(mat_id, A, M, max_iter_outer, tol_res_outer, max_iter_inner, tol_res_inner, cost_ref, xpn)
%
% Linear system
%
  m    = size(A, 1);
  xact = ones(m, 1) / sqrt(m);    % Actual solution
  b    = A * xact;                % Right-hand side for that solution
  x0   = zeros(m, 1);             % Initial solution
%
% MPIR: refinement in FP64, inner PCG with matrix and vectors in BF16
%
  [rows, cols, values] = find(A);  % Sparse matrix
  [x, stats] = cg_mpir64_bf16(m, rows, cols, values, M, b, x0, max_iter_outer, tol_res_outer, ...
                              max_iter_inner, tol_res_inner, '');
  relerr   = norm(x-xact) / norm(xact);
  relresid = norm(A*x-b)  / norm(b);
  nnzA = numel(values);
  n_inner_spmv = sum(stats.inner_iter) + numel(stats.inner_iter);   % iterations + initial SpMV of each inner call
  cost = ( (stats.outer_iter + 1) * spmv_bytes(m, nnzA, 8, 8, 8, xpn) ...
         +  n_inner_spmv          * spmv_bytes(m, nnzA, 2, 2, 2, xpn) ) / cost_ref;
  disp_results_cg_mpir(' CG-MP-FP64+16:', mat_id, stats.outer_iter, stats.inner_iter, ...
                       relerr, relresid, stats.breakdown, cost);
%
end
