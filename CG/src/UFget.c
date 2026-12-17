/*
 * UFget.c -- C equivalent of Octave's  Problem = UFget(mat_id).
 *
 * 1. Look up Group/Name of matrix mat_id in the collection index
 *    files/ssstats.csv (line mat_id+2 lists matrix mat_id).
 * 2. Read MM/Group/Name/Name.mtx from the local cache with mmread.
 * 3. If a file is missing, download it with curl and unpack it with tar
 *    (both ship with Linux and macOS), trying each source in turn:
 *      index:   <UFGET_URL>/files/ssstats.csv
 *               then the copy in the SuiteSparse GitHub repository
 *      matrix:  <UFGET_URL>/MM/Group/Name.tar.gz   -> MM/Group/Name/Name.mtx
 *               then the University of Florida mirror (frozen copy of the
 *               collection, same files; newer matrices are missing there)
 *    The fallbacks exist because sparse.tamu.edu has refused downloads
 *    (HTTP 403) since October 2026.
 *
 * Environment variables:
 *   UFGET_DIR  local cache directory      (default: ./UFget)
 *   UFGET_URL  collection URL             (default: https://sparse.tamu.edu)
 *
 * The cache has the same layout as SuiteSparse's ssget, so UFGET_DIR may
 * point to an existing ssget directory that holds Matrix Market files.
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "cg_tests.h"

#define UF_PATHLEN 4096

static const char *UFget_dir(void)
{
  const char *d = getenv("UFGET_DIR");
  return (d != NULL && *d != '\0') ? d : "UFget";
}

static const char *UFget_url(void)
{
  const char *u = getenv("UFGET_URL");
  return (u != NULL && *u != '\0') ? u : "https://sparse.tamu.edu";
}

/* Fallback sources, tried after UFGET_URL */
static const char *UF_INDEX_FALLBACK =
  "https://raw.githubusercontent.com/DrTimothyAldenDavis/SuiteSparse/dev/ssget/files/ssstats.csv";
static const char *UF_MIRROR_FALLBACK = "https://www.cise.ufl.edu/research/sparse";

/* snprintf into a UF_PATHLEN buffer; truncation is an error */
static int path_fmt(char *buf, const char *format, ...)
{
  va_list ap;
  int     len;

  va_start(ap, format);
  len = vsnprintf(buf, UF_PATHLEN, format, ap);
  va_end(ap);
  if (len < 0 || len >= UF_PATHLEN) {
    fprintf(stderr, "UFget: path too long: %s...\n", buf);
    return -1;
  }
  return 0;
}

static int file_exists(const char *path)
{
  struct stat st;
  return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

/* mkdir -p path */
static int mkdir_p(const char *path)
{
  char   buf[UF_PATHLEN];
  size_t k, len = strlen(path);

  if (len == 0 || len >= sizeof(buf)) return -1;
  memcpy(buf, path, len + 1);
  for (k = 1; k <= len; k++) {
    if (buf[k] == '/' || buf[k] == '\0') {
      char c = buf[k];
      buf[k] = '\0';
      if (mkdir(buf, 0777) != 0 && errno != EEXIST) {
        fprintf(stderr, "UFget: cannot create directory %s\n", buf);
        return -1;
      }
      buf[k] = c;
    }
  }
  return 0;
}

/* Append s to cmd as it is */
static int append_raw(char *cmd, size_t size, const char *s)
{
  size_t len = strlen(cmd), ls = strlen(s);

  if (len + ls + 1 > size) return -1;
  memcpy(cmd + len, s, ls + 1);
  return 0;
}

/* Append s to cmd in single quotes, escaping embedded quotes for the shell */
static int append_quoted(char *cmd, size_t size, const char *s)
{
  size_t len = strlen(cmd);

  if (len + 1 >= size) return -1;
  cmd[len++] = '\'';
  for (; *s; s++) {
    if (*s == '\'') {
      if (len + 4 >= size) return -1;
      memcpy(cmd + len, "'\\''", 4);
      len += 4;
    } else {
      if (len + 1 >= size) return -1;
      cmd[len++] = *s;
    }
  }
  if (len + 2 >= size) return -1;
  cmd[len++] = '\'';
  cmd[len++] = ' ';
  cmd[len]   = '\0';
  return 0;
}

static int run(const char *cmd)
{
  fflush(stdout);
  return system(cmd) == 0 ? 0 : -1;
}

/* curl url -> dest, through dest.part so an interrupted download leaves
 * no truncated file behind */
static int download(const char *url, const char *dest)
{
  char tmp[UF_PATHLEN], cmd[3 * UF_PATHLEN];

  if (path_fmt(tmp, "%s.part", dest) != 0) return -1;
  fflush(stdout);
  fprintf(stderr, "UFget: downloading %s\n", url);

  /* curl -fsSL --retry 3 -o 'dest.part' 'url' */
  cmd[0] = '\0';
  if (append_raw   (cmd, sizeof(cmd), "curl -fsSL --retry 3 -o ") ||
      append_quoted(cmd, sizeof(cmd), tmp) ||
      append_quoted(cmd, sizeof(cmd), url))
    return -1;
  if (run(cmd) != 0 || rename(tmp, dest) != 0) {
    remove(tmp);
    fprintf(stderr, "UFget: download failed: %s\n", url);
    return -1;
  }
  return 0;
}

/* Group and Name are used in paths and shell commands: allow only the
 * characters that appear in the collection's names. */
static int valid_name(const char *s)
{
  if (*s == '\0' || *s == '.') return 0;
  for (; *s; s++) {
    if (!((*s >= 'A' && *s <= 'Z') || (*s >= 'a' && *s <= 'z') ||
          (*s >= '0' && *s <= '9') || *s == '_' || *s == '-' ||
          *s == '.' || *s == '+')) return 0;
  }
  return 1;
}

/* Group/Name of mat_id from ssstats.csv:
 *   line 1          number of matrices
 *   line 2          date of the index
 *   line mat_id+2   Group,Name,nrows,ncols,nnz,isReal,isBinary,isND,posdef,... */
static int UFget_lookup(int mat_id, const char *index_file,
                        char *Group, char *Name)
{
  char  line[1024];
  int   nmat, id;
  FILE *f = fopen(index_file, "r");

  if (f == NULL) {
    fprintf(stderr, "UFget: cannot open %s\n", index_file);
    return -1;
  }
  if (fgets(line, sizeof(line), f) == NULL || sscanf(line, "%d", &nmat) != 1 ||
      fgets(line, sizeof(line), f) == NULL) {
    fprintf(stderr, "UFget: %s is not a valid index\n", index_file);
    fclose(f);
    return -1;
  }
  if (mat_id < 1 || mat_id > nmat) {
    fprintf(stderr, "UFget: id %d is out of range 1..%d of %s "
                    "(delete it to fetch a newer index)\n", mat_id, nmat, index_file);
    fclose(f);
    return -1;
  }
  for (id = 1; id <= mat_id; id++) {
    if (fgets(line, sizeof(line), f) == NULL) {
      fprintf(stderr, "UFget: %s ends before id %d\n", index_file, mat_id);
      fclose(f);
      return -1;
    }
  }
  fclose(f);

  if (sscanf(line, "%127[^,],%127[^,]", Group, Name) != 2 ||
      !valid_name(Group) || !valid_name(Name)) {
    fprintf(stderr, "UFget: bad index line for id %d: %s", mat_id, line);
    return -1;
  }
  return 0;
}

Problem_t *UFget(int mat_id)
{
  const char *topdir = UFget_dir();
  const char *url    = UFget_url();
  char Group[128], Name[128];
  char dir[UF_PATHLEN], index_file[UF_PATHLEN], mtx[UF_PATHLEN];
  char tarball[UF_PATHLEN], link[UF_PATHLEN], member[UF_PATHLEN];
  char cmd[4 * UF_PATHLEN];
  Problem_t *Problem;

  fflush(stdout);   /* keep printed results and messages on stderr in order */

  /* Collection index */
  if (path_fmt(dir,        "%s/files", topdir) ||
      path_fmt(index_file, "%s/files/ssstats.csv", topdir)) return NULL;
  if (!file_exists(index_file)) {
    if (path_fmt(link, "%s/files/ssstats.csv", url) || mkdir_p(dir) != 0) return NULL;
    if (download(link, index_file) != 0) {
      fprintf(stderr, "UFget: trying the index in the SuiteSparse repository\n");
      if (download(UF_INDEX_FALLBACK, index_file) != 0) return NULL;
    }
  }
  if (UFget_lookup(mat_id, index_file, Group, Name) != 0) return NULL;

  /* Matrix Market file */
  if (path_fmt(dir, "%s/MM/%s", topdir, Group) ||
      path_fmt(mtx, "%s/%s/%s.mtx", dir, Name, Name)) return NULL;
  if (!file_exists(mtx)) {
    if (path_fmt(tarball, "%s/%s.tar.gz", dir, Name) ||
        path_fmt(link,    "%s/MM/%s/%s.tar.gz", url, Group, Name) ||
        path_fmt(member,  "%s/%s.mtx", Name, Name)) return NULL;
    if (mkdir_p(dir) != 0) return NULL;
    if (download(link, tarball) != 0) {
      if (strcmp(url, UF_MIRROR_FALLBACK) == 0 ||
          path_fmt(link, "%s/MM/%s/%s.tar.gz", UF_MIRROR_FALLBACK, Group, Name)) return NULL;
      fprintf(stderr, "UFget: trying the University of Florida mirror\n");
      if (download(link, tarball) != 0) return NULL;
    }

    /* tar -xzf 'tarball' -C 'dir' 'Name/Name.mtx'   (only the matrix we need) */
    cmd[0] = '\0';
    if (append_raw   (cmd, sizeof(cmd), "tar -xzf ") ||
        append_quoted(cmd, sizeof(cmd), tarball) ||
        append_raw   (cmd, sizeof(cmd), "-C ") ||
        append_quoted(cmd, sizeof(cmd), dir) ||
        append_quoted(cmd, sizeof(cmd), member)) {
      fprintf(stderr, "UFget: path too long\n");
      return NULL;
    }
    if (run(cmd) != 0 || !file_exists(mtx)) {
      fprintf(stderr, "UFget: could not extract %s from %s\n", member, tarball);
      return NULL;
    }
    remove(tarball);
  }

  /* Problem.A and metadata */
  Problem = xmalloc(sizeof(Problem_t));
  if (mmread(mtx, Problem) != 0) {
    UFfree(Problem);
    return NULL;
  }
  if (Problem->id == 0) {
    Problem->id = mat_id;
  } else if (Problem->id != mat_id) {
    fprintf(stderr, "UFget: warning: %s says id %d, index says %d\n",
            mtx, Problem->id, mat_id);
  }
  if (Problem->name[0] == '\0')
    snprintf(Problem->name, UF_STRLEN, "%s/%s", Group, Name);

  return Problem;
}

void UFfree(Problem_t *Problem)
{
  if (Problem == NULL) return;
  sparse_free(&Problem->A);
  free(Problem);
}


/*
 * Problem = UFread(filename): a local Matrix Market file, without the index
 * and without downloading.  Name and id come from the SuiteSparse header
 * comments if the file has them; otherwise the name is the file name
 * without ".mtx" and the id is 0.
 */
Problem_t *UFread(const char *filename)
{
  Problem_t *Problem = xmalloc(sizeof(Problem_t));

  fflush(stdout);
  if (mmread(filename, Problem) != 0) {
    UFfree(Problem);
    return NULL;
  }
  if (Problem->name[0] == '\0') {
    const char *base = strrchr(filename, '/');
    size_t      len;
    base = (base != NULL) ? base + 1 : filename;
    len  = strlen(base);
    if (len > 4 && strcmp(base + len - 4, ".mtx") == 0) len -= 4;
    if (len > UF_STRLEN - 1) len = UF_STRLEN - 1;
    memcpy(Problem->name, base, len);
    Problem->name[len] = '\0';
  }
  return Problem;
}
