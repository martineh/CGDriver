/*
 * disp_results_cg_mpir.c -- Print one MPIR result line, same format as
 *                           disp_results_cg_mpir.m:
 *
 *   fprintf('     Case %7d | %s |%7d %7d|%9.2e|%9.2e|%15.2f|\n', mat_id, name,
 *           outer_iter, sum(inner_iter), rel_error, rel_residual, spmv_transfers);
 *
 * inner_iter has outer_iter entries (Octave: stats.inner_iter).
 * NaN/Inf are printed as in Octave (see octave_fmt in disp_results_cg.c).
 */
#include <stdio.h>

#include "cg_tests.h"

void disp_results_cg_mpir(const char *name, int mat_id, int outer_iter,
                          const int *inner_iter,
                          double rel_error, double rel_residual,
                          bool breakdown, double spmv_transfers)
{
  char e[32], r[32], c[32];
  int  k, sum_inner = 0;

  for (k = 0; k < outer_iter; k++) sum_inner += inner_iter[k];  /* sum(inner_iter) */

  if (breakdown) {
    printf("          *** Breakdown during solve\n");
  }
  printf("     Case %7d | %s |%7d %7d|%9s|%9s|%15s|\n",
         mat_id, name, outer_iter, sum_inner,
         octave_fmt(e, sizeof(e), "%.2e", rel_error),
         octave_fmt(r, sizeof(r), "%.2e", rel_residual),
         octave_fmt(c, sizeof(c), "%.2f", spmv_transfers));

  /* Per-step inner iterations (commented out in the Octave version):
   * printf("                     | ");
   * for (k = 0; k < outer_iter - 1; k++) printf("%5d, ", inner_iter[k]);
   * printf("%7d | %7d\n", inner_iter[outer_iter - 1], sum_inner);
   */
}
