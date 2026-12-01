function All_tests_list(list, matrix_dir)
% All_tests_list  All_tests.m for a list of matrices.
%
%   All_tests_list('all')                  the 88 SPD problems of All_tests.m
%   All_tests_list('some')                 the problems in some_cases
%   All_tests_list([35 1440])              collection ids
%   All_tests_list('lista.txt')            the matrices of a list file
%   All_tests_list('lista.txt', '~/SpMV/matrix')
%   All_tests_list                         $MATRIX_LIST (default matrices.txt);
%                                          names looked up in $MATRIX_DIR (default matrix)
%
% The list file is the same as for the C version (make bench MATRICES=@lista.txt):
% entries separated by spaces, commas or lines, with # comments and ~ expanded.
%   name       MATRIX_DIR/name/name.mtx or MATRIX_DIR/name.mtx    (UFread)
%   file.mtx   an entry with '/' or ending in .mtx                  (UFread)
%   id         a collection id, from the cache of the C version     (UFget_mtx)
%   all, some  the collections of All_tests.m
%
% Ids use the Matrix Market cache of the C version ($UFGET_DIR, default
% ~/UFget_mm) and download what is missing, like make bench.
% Parameters and solvers are those of All_tests.m.  Before the result lines
% of each matrix, a line shows its name, id and size.  A matrix that cannot
% be read is skipped, as in the C version.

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
  some_cases = [   1440    1623    1625    1911    ];

  more off
  if nargin < 1 || isempty(list)
    list = getenv('MATRIX_LIST');
    if isempty(list), list = 'matrices.txt'; end
  end
  if nargin < 2 || isempty(matrix_dir)
    matrix_dir = getenv('MATRIX_DIR');
    if isempty(matrix_dir), matrix_dir = 'matrix'; end
  end
  matrix_dir = tilde_expand(matrix_dir);

  %
  % Test cases: the entries of the list
  %
  if isnumeric(list)
    entries = arrayfun(@num2str, list(:)', 'UniformOutput', false);
  elseif iscell(list)
    entries = list(:)';
  elseif any(strcmp(list, {'all', 'some'}))
    entries = {list};
  else
    list = tilde_expand(list);
    if ~exist(list, 'file')
      error('All_tests_list: cannot read the list %s', list);
    end
    text = fileread(list);
    text = regexprep(text, '#[^\n]*', '');
    entries = regexp(text, '[^\s,]+', 'match');
    if isempty(entries)
      error('All_tests_list: the list %s has no matrices', list);
    end
  end

  files = {};                             % '' for an id
  ids   = [];
  for i = 1:numel(entries)
    e = tilde_expand(entries{i});
    if strcmp(e, 'all') || strcmp(e, 'some')
      if strcmp(e, 'all'), c = SPMC_collection; else, c = some_cases; end
      files = [files, repmat({''}, 1, numel(c))];
      ids   = [ids, c];
    elseif any(e == '/') || (numel(e) > 4 && strcmp(e(end-3:end), '.mtx'))
      files{end+1} = e;
      ids(end+1)   = 0;
    elseif all(isdigit(e))
      files{end+1} = '';
      ids(end+1)   = str2double(e);
    else
      f1 = fullfile(matrix_dir, e, [e '.mtx']);
      f2 = fullfile(matrix_dir, [e '.mtx']);
      if exist(f1, 'file'),     files{end+1} = f1;
      elseif exist(f2, 'file'), files{end+1} = f2;
      else
        error('All_tests_list: no matrix ''%s'' (looked for %s and %s)', e, f1, f2);
      end
      ids(end+1) = 0;
    end
  end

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
  tot_cases = numel(files);
  for i = 1:tot_cases
    disp('==================================================');
    try
      if isempty(files{i})
        mat_id  = ids(i);
        Problem = UFget_mtx(mat_id);
        where   = '';
      else
        Problem = UFread(files{i});
        mat_id  = Problem.id;
        if ~(mat_id > 0), mat_id = i; end   % no id in the header: its position
        where   = [', ' files{i}];
      end
    catch err
      if isempty(files{i})
        fprintf('     Case %7d | *** UFget failed, case skipped\n', ids(i));
      else
        fprintf('     %s | *** could not read, case skipped\n', files{i});
      end
      fprintf(stderr, '%s\n', err.message);
      fflush(stdout);
      continue
    end
    m    = size(Problem.A, 1);
    nnzA = nnz(Problem.A);
    fprintf('     %s  (id %d%s)  m = %d, nnz = %d\n', Problem.name, mat_id, where, m, nnzA);
    fflush(stdout);

    % M = ones(m, 1);              % No preconditioner
    M = 1./full(diag(Problem.A));  % Preconditioner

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
    fflush(stdout);
    clear Problem M
  end
  disp('==================================================');
end
