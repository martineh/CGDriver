/*
 * disp_results_cg.c -- Print one result line, same format as disp_results_cg.m:
 *
 *   fprintf('     Case %7d | %s |%15d|%9.2e|%9.2e|%15.2f|\n', mat_id, name, iter,
 *           rel_error, rel_residual, spmv_transfers);
 *
 * Also defines octave_fmt, used by both display routines so that NaN and
 * Inf print as in Octave ("NaN", "Inf", "-Inf") rather than as C's
 * "nan"/"-nan"/"inf".  The output of the C and Octave runs can then be
 * compared with diff.
 */
#include <math.h>
#include <stdio.h>

#include "cg_tests.h"

const char *octave_fmt(char *buf, size_t size, const char *format, double v)
{
  if (isnan(v))      snprintf(buf, size, "NaN");
  else if (isinf(v)) snprintf(buf, size, v > 0 ? "Inf" : "-Inf");
  else               snprintf(buf, size, format, v);
  return buf;
}

void disp_results_cg(const char *name, int mat_id, int iter,
                     double rel_error, double rel_residual,
                     bool breakdown, double spmv_transfers)
{
  char e[32], r[32], c[32];

  if (breakdown) {
    printf("      *** Breakdown during solve\n");
  }
  printf("     Case %7d | %s |%15d|%9s|%9s|%15s|\n",
         mat_id, name, iter,
         octave_fmt(e, sizeof(e), "%.2e", rel_error),
         octave_fmt(r, sizeof(r), "%.2e", rel_residual),
         octave_fmt(c, sizeof(c), "%.2f", spmv_transfers));
}
