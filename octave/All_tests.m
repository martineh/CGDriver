%
% SPD problems in University of Florida Matrix Collection (UFMC)
%
SPMC_collection = [   1    2    3    4   23   24   25   26  27  28,...
                     29   30   31   32   33   34   35   36  37  38,...
                     41   42   43   44   45   46   48   49  50  57,...
                     60   61   62   63   64   66   67   69  70  71,...
                     72   73   74   76  206  207  217  218 219 220,...
                    221  222  223  228  229  315  339  353 357 358,...
                    359  360  407  408  411  427  430  436 440 757,...
                    758  759  760  872  873  874  875  876 877 878,...
                   1207 1214 1401 1438 1440 1623 1625 1911             ];
some_cases = [   1440	1623	1625    1911    ];

% UFget
addpath('/Users/enrique/matlab/UFget');

%
% Test cases
%

%
% Parameters
%
max_iter           = 500;
tol_res            = 1.0e-4;

max_iter_outer     = 10; 
tol_res_outer      = 1.0e-4;

max_iter_inner     = 500;
tol_res_inner      = 1.0e-2;

%
% Run tests
%
% disp('==================================================');
test_cases = SPMC_collection;
% test_cases = some_cases;
tot_cases = size(test_cases, 2);
for i=1:tot_cases
  disp('==================================================');
  mat_id      = test_cases(i);
  Problem     = UFget(mat_id);
  m           = size(Problem.A, 1);
  nnzA        = nnz(Problem.A);
  % kA          = condest(Problem.A);
  % disp('==================================================');
  % fprintf('Case %d\n', mat_id) ;
  % fprintf('     %s\n', Problem.title) ;
  % fprintf('     rows = cols = %8d, nnz = %8d [%6.4g], condest = %9.2e\n', m, nnzA,...
                % 100.0*nnzA/(m^2), kA);
  % disp('--------------------------------------------------');

  % M = ones(m, 1);              % No preconditioner
  M = 1./full(diag(Problem.A));  % Preconditioner
  % disp('                     | #iter.        | RelErr. | RelRes. |');
  % The setting changes which solvers show a saving:

      % xpn = false: the operand traffic is only m*bx bytes, which is small compared 
      %  with the nnz*(bval+4) bytes of the matrix. Lowering the precision of p 
      %  (CG-FP64-p32, CG-FP32-p16) then saves almost nothing, and the matrix precision dominates.
      %
      % xpn = true: every nonzero gathers its own x(j), so the operand costs nnz*bx. 
      %  The reduced-p solvers now show a real saving. That is the pessimistic bound, valid when x 
      %  does not fit in cache or access is irregular (large matrices with wide bandwidth).

      % Reality lies between the two and depends on the matrix structure and cache size. 
      % For banded or well-ordered matrices, false is close. For large, irregular ones, true is closer.

  xpn = false;     
  [cost_ref] = run_test_cg_ref(mat_id, Problem.A, M, max_iter, tol_res, xpn);
               run_test_cg_reduced(mat_id, Problem.A, M, max_iter, tol_res, cost_ref, xpn);
               run_test_cg_adaptive(mat_id, Problem.A, M, max_iter, tol_res, cost_ref, xpn);
               run_test_cg_mpir(mat_id, Problem.A, M, ...
                                max_iter_outer, tol_res_outer, max_iter_inner, tol_res_inner, ...
                                cost_ref, xpn);
               run_test_cg_mpir_bf16(mat_id, Problem.A, M, ...
                                     max_iter_outer, tol_res_outer, max_iter_inner, tol_res_inner, ...
                                     cost_ref, xpn);
               run_test_cg_mpir64_bf16(mat_id, Problem.A, M, ...
                                       max_iter_outer, tol_res_outer, max_iter_inner, tol_res_inner, ...
                                       cost_ref, xpn);
end
disp('==================================================');
