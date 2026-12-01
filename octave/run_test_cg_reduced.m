function [] = run_test_cg_reduced(mat_id, A, M, max_iter, tol_res, cost_ref, xpn)
%
% Linear system
%
  m    = size(A, 1);
  xact = ones(m, 1) / sqrt(m);    % Actual solution
  b    = A * xact;                % Right-hand side for that solution
  x0   = zeros(m, 1);             % Initial solution
%
% CG method
%
  [rows, cols, values] = find(A);  % Sparse matrix
  nnzA = numel(values);

  % CG-FP64-p32:  matrix FP64, p FP32 as operand, y FP64
  [x, stats]           = cg_p32(m, rows, cols, values, M, b, x0, max_iter, tol_res, '');
  relerr               = norm(x-xact) / norm(xact); 
  relresid             = norm(A*x-b)  / norm(b);
  cost = (stats.iter+1) * spmv_bytes(m, nnzA, 8, 4, 8, xpn) / cost_ref;
  disp_results_cg(' CG-FP64-p32:  ', mat_id, stats.iter, relerr, relresid, stats.breakdown, cost);

  % CG-FP64-p16:  matrix FP64, p BF16 as operand, y FP64
  [x, stats]           = cg_fp64_p16(m, rows, cols, values, M, b, x0, max_iter, tol_res, '');
  relerr               = norm(x-xact) / norm(xact); 
  relresid             = norm(A*x-b)  / norm(b);
  cost = (stats.iter+1) * spmv_bytes(m, nnzA, 8, 2, 8, xpn) / cost_ref;
  disp_results_cg(' CG-FP64-p16:  ', mat_id, stats.iter, relerr, relresid, stats.breakdown, cost);

  % CG-FP32:      matrix FP32, x FP32, y FP32
  values32 = single(values);
  M32 = single(M);
  b32 = single(b);
  x032 = single(x0);
  [x, stats]           = cg(m, rows, cols, values32, M32, b32, x032, max_iter, tol_res, '');
  x                    = double(x);
  relerr               = norm(x-xact) / norm(xact); 
  relresid             = norm(A*x-b)  / norm(b);
  cost = (stats.iter+1) * spmv_bytes(m, nnzA, 4, 4, 4, xpn) / cost_ref;
  disp_results_cg(' CG-FP32:      ', mat_id, stats.iter, relerr, relresid, stats.breakdown, cost);

  % CG-S32-A64:   matrix, vectors and scalars stored in FP32, arithmetic in FP64
  [x, stats]           = cg_s32(m, rows, cols, values32, M32, b32, x032, max_iter, tol_res, '');
  x                    = double(x);
  relerr               = norm(x-xact) / norm(xact); 
  relresid             = norm(A*x-b)  / norm(b);
  cost = (stats.iter+1) * spmv_bytes(m, nnzA, 4, 4, 4, xpn) / cost_ref;
  disp_results_cg(' CG-S32-A64:   ', mat_id, stats.iter, relerr, relresid, stats.breakdown, cost);

  % CG-FP32-p16:  matrix FP32, p BF16 as operand, y FP32
  [x, stats]           = cg_p16(m, rows, cols, values32, M32, b32, x032, max_iter, tol_res, '');
  x                    = double(x);
  relerr               = norm(x-xact) / norm(xact); 
  relresid             = norm(A*x-b)  / norm(b);
  nnzA = numel(values);
  xpn  = false;
  cost = (stats.iter+1) * spmv_bytes(m, nnzA, 4, 2, 4, xpn) / cost_ref;
  disp_results_cg(' CG-FP32-p16:  ', mat_id, stats.iter, relerr, relresid, stats.breakdown, cost);
%
end
