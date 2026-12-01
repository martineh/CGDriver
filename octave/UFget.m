function Problem = UFget(mat_id)
% UFget  Stand-in for SuiteSparse's UFget, so that All_tests.m runs unchanged.
%
% SuiteSparse's UFget downloads .mat files from sparse.tamu.edu, which has
% refused downloads (HTTP 403) since October 2026.  This one reads the
% Matrix Market cache of the C version with UFget_mtx ($UFGET_DIR, default
% ~/UFget_mm) and downloads what is missing from the same sources.
% Put it in the folder of All_tests.m (the current folder comes first in
% Octave's path); delete it to use SuiteSparse's UFget again.

  Problem = UFget_mtx(mat_id);
end
