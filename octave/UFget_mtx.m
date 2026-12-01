function Problem = UFget_mtx(mat_id)
% UFget_mtx  Problem = UFget(mat_id) from Matrix Market files, as the C UFget.
%
%   Problem = UFget_mtx(35)
%
% Uses the same cache as the C version (make bench), so matrices already
% downloaded there are not downloaded again:
%   $UFGET_DIR/files/ssstats.csv          collection index (line id+2 = id)
%   $UFGET_DIR/MM/Group/Name/Name.mtx     the matrix
% UFGET_DIR defaults to ~/UFget_mm (the default of make bench).
%
% A missing file is downloaded with curl and tar, trying the same sources as
% the C UFget (sparse.tamu.edu has refused downloads since October 2026):
%   index:  $UFGET_URL/files/ssstats.csv, then the SuiteSparse repository
%   matrix: $UFGET_URL/MM/Group/Name.tar.gz, then the University of Florida
%           mirror
% UFGET_URL defaults to https://sparse.tamu.edu.  The file is read with
% UFread, so Problem has the fields A, name, id, title and kind.

  topdir = getenv('UFGET_DIR');
  if isempty(topdir), topdir = '~/UFget_mm'; end
  topdir = tilde_expand(topdir);
  url = getenv('UFGET_URL');
  if isempty(url), url = 'https://sparse.tamu.edu'; end
  index_fallback  = 'https://raw.githubusercontent.com/DrTimothyAldenDavis/SuiteSparse/dev/ssget/files/ssstats.csv';
  mirror_fallback = 'https://www.cise.ufl.edu/research/sparse';

  % Collection index
  index_file = fullfile(topdir, 'files', 'ssstats.csv');
  if ~exist(index_file, 'file')
    mkdir_p(fullfile(topdir, 'files'));
    if ~download([url '/files/ssstats.csv'], index_file)
      fprintf(stderr, 'UFget: trying the index in the SuiteSparse repository\n');
      if ~download(index_fallback, index_file)
        error('UFget_mtx: cannot get the collection index');
      end
    end
  end
  fid = fopen(index_file, 'r');
  nmat = sscanf(fgetl(fid), '%d');
  fgetl(fid);
  if mat_id < 1 || mat_id > nmat
    fclose(fid);
    error('UFget_mtx: id %d is out of range 1..%d of %s', mat_id, nmat, index_file);
  end
  for k = 1:mat_id
    line = fgetl(fid);
  end
  fclose(fid);
  parts = strsplit(line, ',');
  Group = parts{1};  Name = parts{2};
  if isempty(regexp(Group, '^[A-Za-z0-9_+-][A-Za-z0-9_.+-]*$', 'once')) || ...
     isempty(regexp(Name,  '^[A-Za-z0-9_+-][A-Za-z0-9_.+-]*$', 'once'))
    error('UFget_mtx: bad index line for id %d: %s', mat_id, line);
  end

  % Matrix Market file
  gdir = fullfile(topdir, 'MM', Group);
  mtx  = fullfile(gdir, Name, [Name '.mtx']);
  if ~exist(mtx, 'file')
    mkdir_p(gdir);
    tarball = fullfile(gdir, [Name '.tar.gz']);
    ok = download(sprintf('%s/MM/%s/%s.tar.gz', url, Group, Name), tarball);
    if ~ok && ~strcmp(url, mirror_fallback)
      fprintf(stderr, 'UFget: trying the University of Florida mirror\n');
      ok = download(sprintf('%s/MM/%s/%s.tar.gz', mirror_fallback, Group, Name), tarball);
    end
    if ~ok
      error('UFget_mtx: cannot download %s/%s', Group, Name);
    end
    status = system(sprintf('tar -xzf %s -C %s %s', quote(tarball), quote(gdir), ...
                            quote([Name '/' Name '.mtx'])));
    if status ~= 0 || ~exist(mtx, 'file')
      error('UFget_mtx: could not extract %s/%s.mtx from %s', Name, Name, tarball);
    end
    delete(tarball);
  end

  Problem = UFread(mtx);
  if ~(Problem.id > 0), Problem.id = mat_id; end
end

% curl url -> dest, through dest.part so an interrupted download leaves no
% truncated file behind.  Returns true on success.
function ok = download(url, dest)
  fflush(stdout);
  fprintf(stderr, 'UFget: downloading %s\n', url);
  tmp = [dest '.part'];
  status = system(sprintf('curl -fsSL --retry 3 -o %s %s', quote(tmp), quote(url)));
  ok = (status == 0) && movefile(tmp, dest);
  if ~ok
    if exist(tmp, 'file'), delete(tmp); end
    fprintf(stderr, 'UFget: download failed: %s\n', url);
  end
end

function mkdir_p(d)
  if ~exist(d, 'dir') && system(['mkdir -p ' quote(d)]) ~= 0
    error('UFget_mtx: cannot create %s', d);
  end
end

% Single-quoted for the shell
function s = quote(s)
  s = ['''' strrep(s, '''', '''\''''') ''''];
end
