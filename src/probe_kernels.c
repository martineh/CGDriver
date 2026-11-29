
#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "cg_tests.h"

#define N 1003
static double xd[N], yd[N], zd[N];
static float  xf[N], yf[N], zf[N];
static int    rows[N + 1], cols[3 * N + 200];
static double vd[3 * N + 200];
static float  vf[3 * N + 200];

static const char *names[] = { "selftest",
  "copy", "axpy", "aypx", "dot", "nrm2", "vmul",
  "copy_fp32", "axpy_fp32", "aypx_fp32", "dot_fp32", "nrm2_fp32", "vmul_fp32",
  "axpy_p32", "aypx_p32", "dot_p32",
  "axpy_s32", "aypx_s32", "dot_s32", "nrm2_s32", "vmul_s32",
  "to_single", "to_double", "spmv", "spmv_fp32", "spmv_p32", "spmv_s32" };

static void run(int k)
{
  int n = N;
  switch (k) {
  case 0:  __asm__ volatile (".word 0"); break;
  case 1:  copy(n, xd, yd); break;
  case 2:  axpy(n, 0.5, xd, yd); break;
  case 3:  aypx(n, 0.5, xd, yd); break;
  case 4:  zd[0] = dot(n, xd, yd); break;
  case 5:  zd[0] = nrm2(n, xd); break;
  case 6:  vmul(n, xd, yd, zd); break;
  case 7:  copy_fp32(n, xf, yf); break;
  case 8:  axpy_fp32(n, 0.5f, xf, yf); break;
  case 9:  aypx_fp32(n, 0.5f, xf, yf); break;
  case 10: zf[0] = dot_fp32(n, xf, yf); break;
  case 11: zf[0] = nrm2_fp32(n, xf); break;
  case 12: vmul_fp32(n, xf, yf, zf); break;
  case 13: axpy_p32(n, 0.5, xf, yd); break;
  case 14: aypx_p32(n, 0.5, xd, yf); break;
  case 15: zd[0] = dot_p32(n, xf, yd); break;
  case 16: axpy_s32(n, 0.5f, xf, yf); break;
  case 17: aypx_s32(n, 0.5f, xf, yf); break;
  case 18: zf[0] = dot_s32(n, xf, yf); break;
  case 19: zf[0] = nrm2_s32(n, xf); break;
  case 20: vmul_s32(n, xf, yf, zf); break;
  case 21: to_single(n, xd, zf); break;
  case 22: to_double(n, xf, zd); break;
  case 23: spmv(n, rows, cols, vd, xd, zd); break;
  case 24: spmv_fp32(n, rows, cols, vf, xf, zf); break;
  case 25: spmv_p32(n, rows, cols, vd, xf, zd); break;
  case 26: spmv_s32(n, rows, cols, vf, xf, zf); break;
  }
}

static void on_signal(int sig, siginfo_t *si, void *ctx)
{
  char msg[128]; unsigned word = 0; int len;
  (void) ctx;
  if (si->si_addr != NULL) memcpy(&word, si->si_addr, 4);
  len = snprintf(msg, sizeof(msg), "%s at %p, word 0x%08x  ",
                 sig == SIGILL ? "SIGILL" : sig == SIGSEGV ? "SIGSEGV" :
                 sig == SIGBUS ? "SIGBUS" : "SIGFPE", si->si_addr, word);
  if (write(1, msg, (size_t) len) < 0) _exit(99);
  _exit(100 + sig);
}

int main(void)
{
  const char *backends[] = { "rvv", "hwy" };
  int b, k, i, nz = 0, bad = 0;
  for (i = 0; i < N; i++) {
    xd[i] = 1.0 + 0.25 * (i % 7);  yd[i] = 2.0 - 0.125 * (i % 5);
    xf[i] = (float) xd[i];         yf[i] = (float) yd[i];
  }
  for (i = 0; i < N; i++) {
    rows[i] = nz;
    if (i == 1) { int j; for (j = 0; j < 200; j++) { cols[nz] = j; vd[nz++] = 1.0 + j; } }
    else if (i > 1) { int j; for (j = i - 1; j <= i + 1 && j < N; j++) { cols[nz] = j; vd[nz++] = (j == i) ? 4.0 : -1.0; } }
  }
  rows[N] = nz;
  for (i = 0; i < nz; i++) vf[i] = (float) vd[i];
  for (b = 0; b < 2; b++) {
    if (backend_select(backends[b]) != 0) { printf("%s: not compiled in\n", backends[b]); continue; }
    for (k = (b == 0 ? 0 : 1); k < (int) (sizeof(names) / sizeof(names[0])); k++) {
      int status; pid_t pid;
      printf("%-4s %-10s ", backends[b], names[k]);
      fflush(stdout);
      pid = fork();
      if (pid == 0) {
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_sigaction = on_signal;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGILL, &sa, NULL);  sigaction(SIGSEGV, &sa, NULL);
        sigaction(SIGBUS, &sa, NULL);  sigaction(SIGFPE, &sa, NULL);
        run(k);
        _exit(0);
      }
      waitpid(pid, &status, 0);
      if (WIFEXITED(status) && WEXITSTATUS(status) == 0) printf("ok\n");
      else { printf("FAILED\n"); if (k > 0) bad++; }
    }
  }
  printf("%d kernel(s) failed (the selftest must say SIGILL ... FAILED)\n", bad);
  return bad ? 1 : 0;
}
