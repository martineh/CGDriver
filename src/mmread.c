/*
 * mmread.c -- Read a Matrix Market (.mtx) file into Problem->A (CSR).
 *
 * Supported:   matrix coordinate {real | integer | pattern}
 *                                {general | symmetric | skew-symmetric}
 * Not supported: complex/hermitian matrices and the dense "array" format
 *              (none of them appear in the SPD test set).
 *
 * The result matches Octave's Problem.A from UFget:
 *   - symmetric storage (lower triangle) is expanded to the full matrix,
 *   - duplicates are summed and explicit zeros are dropped (in the MATLAB
 *     format of the collection, explicit zeros live in Problem.Zeros, not
 *     in Problem.A).
 *
 * The SuiteSparse header comments are parsed into Problem->name, title, id,
 * date, author, ed and kind, for example:
 *   % name: HB/1138_bus
 *   % [S ADMITTANCE MATRIX 1138 BUS POWER SYSTEM, D.J.TYLAVSKY, JULY 1985.]
 *   % id: 1
 */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cg_tests.h"

#define MM_LINE 4096

/* Read one line; if it is longer than the buffer, discard the rest of it. */
static int read_line(FILE *f, char *buf, int size)
{
  if (fgets(buf, size, f) == NULL) return 0;
  if (strchr(buf, '\n') == NULL && !feof(f)) {
    int c;
    while ((c = fgetc(f)) != EOF && c != '\n') ;
  }
  return 1;
}

static int is_blank(const char *s)
{
  while (*s && isspace((unsigned char) *s)) s++;
  return *s == '\0';
}

static void lowercase(char *s)
{
  for (; *s; s++) *s = (char) tolower((unsigned char) *s);
}

/* Copy src into a UF_STRLEN field, trimming spaces and the newline. */
static void copy_field(char *dst, const char *src)
{
  size_t len;
  while (*src && isspace((unsigned char) *src)) src++;
  len = strlen(src);
  while (len > 0 && isspace((unsigned char) src[len - 1])) len--;
  if (len > UF_STRLEN - 1) len = UF_STRLEN - 1;
  memcpy(dst, src, len);
  dst[len] = '\0';
}

/* Parse one SuiteSparse header comment line (without the leading '%'). */
static void parse_metadata(const char *s, Problem_t *Problem)
{
  while (*s && isspace((unsigned char) *s)) s++;

  if      (strncmp(s, "name:",   5) == 0) copy_field(Problem->name,   s + 5);
  else if (strncmp(s, "date:",   5) == 0) copy_field(Problem->date,   s + 5);
  else if (strncmp(s, "author:", 7) == 0) copy_field(Problem->author, s + 7);
  else if (strncmp(s, "ed:",     3) == 0) copy_field(Problem->ed,     s + 3);
  else if (strncmp(s, "kind:",   5) == 0) copy_field(Problem->kind,   s + 5);
  else if (strncmp(s, "id:",     3) == 0) Problem->id = atoi(s + 3);
  else if (s[0] == '[' && Problem->title[0] == '\0') {
    size_t len;
    copy_field(Problem->title, s + 1);
    len = strlen(Problem->title);
    if (len > 0 && Problem->title[len - 1] == ']') Problem->title[len - 1] = '\0';
  }
}

int mmread(const char *filename, Problem_t *Problem)
{
  char      line[MM_LINE];
  char      banner[64], object[64], format[64], field[64], symmetry[64];
  int       m, n, i, j;
  long long nz, k, cnt, cap;
  int       pattern, symmetric, skew, dashes = 0;
  FILE     *f;

  /* Empty metadata */
  memset(Problem, 0, sizeof(*Problem));

  f = fopen(filename, "r");
  if (f == NULL) {
    fprintf(stderr, "mmread: cannot open %s\n", filename);
    return -1;
  }

  /* Banner: %%MatrixMarket matrix coordinate real symmetric */
  if (!read_line(f, line, MM_LINE) ||
      sscanf(line, "%63s %63s %63s %63s %63s",
             banner, object, format, field, symmetry) != 5 ||
      strcmp(banner, "%%MatrixMarket") != 0) {
    fprintf(stderr, "mmread: %s is not a Matrix Market file\n", filename);
    fclose(f);
    return -1;
  }
  lowercase(object);  lowercase(format);  lowercase(field);  lowercase(symmetry);

  if (strcmp(object, "matrix") != 0 || strcmp(format, "coordinate") != 0) {
    fprintf(stderr, "mmread: %s: only 'matrix coordinate' is supported (found '%s %s')\n",
            filename, object, format);
    fclose(f);
    return -1;
  }
  if (strcmp(field, "real") != 0 && strcmp(field, "integer") != 0 &&
      strcmp(field, "pattern") != 0) {
    fprintf(stderr, "mmread: %s: field '%s' not supported\n", filename, field);
    fclose(f);
    return -1;
  }
  if (strcmp(symmetry, "general") != 0 && strcmp(symmetry, "symmetric") != 0 &&
      strcmp(symmetry, "skew-symmetric") != 0) {
    fprintf(stderr, "mmread: %s: symmetry '%s' not supported\n", filename, symmetry);
    fclose(f);
    return -1;
  }
  pattern   = (strcmp(field, "pattern") == 0);
  skew      = (strcmp(symmetry, "skew-symmetric") == 0);
  symmetric = (strcmp(symmetry, "symmetric") == 0) || skew;

  /* Comments (metadata only in the first block, before the 2nd dashed line)
   * followed by the size line: m n nz                                      */
  for (;;) {
    if (!read_line(f, line, MM_LINE)) {
      fprintf(stderr, "mmread: %s: missing size line\n", filename);
      fclose(f);
      return -1;
    }
    if (line[0] == '%') {
      if (strncmp(line, "%---", 4) == 0) dashes++;
      else if (dashes < 2) parse_metadata(line + 1, Problem);
      continue;
    }
    if (is_blank(line)) continue;
    break;
  }
  if (sscanf(line, "%d %d %lld", &m, &n, &nz) != 3 || m < 0 || n < 0 || nz < 0) {
    fprintf(stderr, "mmread: %s: bad size line: %s", filename, line);
    fclose(f);
    return -1;
  }

  /* Entries, 1-based in the file; mirror the strict triangle if symmetric */
  cap = symmetric ? 2 * nz : nz;
  int    *I = xmalloc((size_t) cap * sizeof(int));
  int    *J = xmalloc((size_t) cap * sizeof(int));
  double *V = xmalloc((size_t) cap * sizeof(double));

  cnt = 0;
  for (k = 0; k < nz; k++) {
    char  *p, *e;
    double v = 1.0;

    do {
      if (!read_line(f, line, MM_LINE)) {
        fprintf(stderr, "mmread: %s: file ends after %lld of %lld entries\n",
                filename, k, nz);
        free(I);  free(J);  free(V);  fclose(f);
        return -1;
      }
    } while (is_blank(line) || line[0] == '%');

    p = line;
    i = (int) strtol(p, &e, 10);  if (e == p) goto bad_entry;  p = e;
    j = (int) strtol(p, &e, 10);  if (e == p) goto bad_entry;  p = e;
    if (!pattern) {
      v = strtod(p, &e);          if (e == p) goto bad_entry;
    }
    if (i < 1 || i > m || j < 1 || j > n) goto bad_entry;

    I[cnt] = i - 1;  J[cnt] = j - 1;  V[cnt] = v;  cnt++;
    if (symmetric && i != j) {
      I[cnt] = j - 1;  J[cnt] = i - 1;  V[cnt] = skew ? -v : v;  cnt++;
    }
    continue;

  bad_entry:
    fprintf(stderr, "mmread: %s: bad entry %lld: %s", filename, k + 1, line);
    free(I);  free(J);  free(V);  fclose(f);
    return -1;
  }
  fclose(f);

  /* Problem.A = sparse(I, J, V, m, n) */
  if (coo2csr(m, n, cnt, I, J, V, &Problem->A) != 0) {
    free(I);  free(J);  free(V);
    return -1;
  }
  free(I);  free(J);  free(V);
  return 0;
}
