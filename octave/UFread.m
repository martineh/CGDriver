function Problem = UFread(filename)
% UFread  Read a local Matrix Market file into a UFget-like Problem struct.
%
%   Problem = UFread('~/SpMV/matrix/ship_003/ship_003.mtx')
%
% Problem.A is the sparse matrix (symmetric files are expanded to both
% triangles; duplicates summed and explicit zeros dropped by sparse(), as
% UFget does).  Problem.name, .id, .title and .kind come from the SuiteSparse
% header comments if the file has them; otherwise name is the file name
% without .mtx and id is 0.  A leading ~ is expanded.  Same reader as the C
% UFread, so both read the same matrix.

  filename = tilde_expand(filename);
  fid = fopen(filename, 'r');
  if fid < 0
    error('UFread: cannot open %s', filename);
  end
  tok = strsplit(lower(strtrim(fgetl(fid))));
  if numel(tok) < 5 || ~strcmp(tok{1}, '%%matrixmarket') || ~strcmp(tok{3}, 'coordinate')
    fclose(fid);
    error('UFread: %s is not a sparse Matrix Market file', filename);
  end
  field = tok{4};
  sym   = tok{5};
  if strcmp(field, 'complex')
    fclose(fid);
    error('UFread: %s is complex', filename);
  end

  Problem.title = '';  Problem.name = '';  Problem.id = 0;  Problem.kind = '';
  dashes = 0;
  line = fgetl(fid);
  while ischar(line) && (isempty(line) || line(1) == '%')
    if strncmp(line, '%---', 4)
      dashes++;
    elseif dashes < 2 && ~isempty(line)
      s = strtrim(line(2:end));
      if strncmp(s, 'name:', 5),     Problem.name = strtrim(s(6:end));
      elseif strncmp(s, 'kind:', 5), Problem.kind = strtrim(s(6:end));
      elseif strncmp(s, 'id:', 3),   Problem.id   = str2double(s(4:end));
      elseif ~isempty(s) && s(1) == '[' && isempty(Problem.title)
        t = strtrim(s(2:end));
        if ~isempty(t) && t(end) == ']', t = t(1:end-1); end
        Problem.title = t;
      end
    end
    line = fgetl(fid);
  end
  sz = sscanf(line, '%d %d %d');
  m = sz(1);  n = sz(2);  nz = sz(3);
  if strcmp(field, 'pattern')
    d = fscanf(fid, '%f', [2 nz]);  v = ones(nz, 1);
  else
    d = fscanf(fid, '%f', [3 nz]);  v = d(3, :)';
  end
  fclose(fid);
  if size(d, 2) ~= nz
    error('UFread: %s: expected %d entries, read %d', filename, nz, size(d, 2));
  end

  A = sparse(d(1, :)', d(2, :)', v, m, n);
  clear d v
  if strcmp(sym, 'symmetric')
    A = A + tril(A, -1).';
  elseif strcmp(sym, 'skew-symmetric')
    A = A - tril(A, -1).';
  end
  Problem.A = A;

  if isempty(Problem.name)
    [~, Problem.name] = fileparts(filename);
  end
end
