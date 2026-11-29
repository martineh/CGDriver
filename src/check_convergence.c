/*
 * check_convergence.c
 *
 * Octave:  convergence = (res_norm <= tolres*res0);
 *
 * conv_criterion is kept for compatibility with the Octave interface; it is
 * not used yet.  The FP32 solver passes its float norms, which convert to
 * double exactly.
 */
#include "cg_tests.h"

int check_convergence(double res_norm, double res0, double tolres,
                      const char *conv_criterion)
{
  (void) conv_criterion;
  return res_norm <= tolres * res0;
}
