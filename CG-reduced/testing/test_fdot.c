// test_fdot.c
// gcc -O2 -march=armv9.2-a+sve2p1 test_fdot.c -o test_fdot -lm
#include <arm_sve.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <sys/auxv.h>

#ifndef HWCAP2_SVE2P1
#define HWCAP2_SVE2P1 (1UL << 36)   // comprueba en <asm/hwcap.h> de tu kernel
#endif

// dot FP16 x FP16 -> FP32 con FDOT: cada lane de 32 bits acumula 2 productos half
static float dot_fdot(const float16_t *a, const float16_t *b, long n)
{
  svfloat32_t acc = svdup_f32(0.0f);
  const int vl = (int)svcnth();               // halves por vector
  for (long i = 0; i < n; i += vl) {
    svbool_t pg = svwhilelt_b16_s64(i, n);    // svld1 pone a 0 las lanes inactivas
    svfloat16_t x = svld1_f16(pg, a + i);
    svfloat16_t y = svld1_f16(pg, b + i);
    acc = svdot_f32_f16(acc, x, y);           // sin predicado: 0*0 = 0 en la cola
  }
  return svaddv_f32(svptrue_b32(), acc);
}

// referencia con FMLALB/FMLALT (SVE2) para comparar rendimiento
static float dot_fmlal(const float16_t *a, const float16_t *b, long n)
{
  svfloat32_t a0 = svdup_f32(0.0f), a1 = a0;
  const int vl = (int)svcnth();
  for (long i = 0; i < n; i += vl) {
    svbool_t pg = svwhilelt_b16_s64(i, n);
    svfloat16_t x = svld1_f16(pg, a + i);
    svfloat16_t y = svld1_f16(pg, b + i);
    a0 = svmlalb_f32(a0, x, y);
    a1 = svmlalt_f32(a1, x, y);
  }
  return svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), a0, a1));
}

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }

int main(void)
{
  if (!(getauxval(AT_HWCAP2) & HWCAP2_SVE2P1)) {
    printf("Aviso: el kernel no reporta SVE2.1; si sigue, probablemente SIGILL.\n");
  }
  const long n = 1000003;                    // no múltiplo de vl, para probar la cola
  float16_t *a = aligned_alloc(256, ((n*2+255)/256)*256);
  float16_t *b = aligned_alloc(256, ((n*2+255)/256)*256);
  double ref = 0.0;
  srand(1);
  for (long i = 0; i < n; i++) {
    a[i] = (float16_t)((rand() / (float)RAND_MAX) - 0.5f);
    b[i] = (float16_t)((rand() / (float)RAND_MAX) - 0.5f);
    ref += (double)a[i] * (double)b[i];
  }

  float r1 = dot_fdot(a, b, n), r2 = dot_fmlal(a, b, n);
  printf("VL = %d bits\n", (int)svcntb() * 8);
  printf("ref (double) = %.6f\n", ref);
  printf("FDOT         = %.6f  (err rel %.2e)\n", r1, fabs(r1 - ref) / fabs(ref));
  printf("FMLALB/T     = %.6f  (err rel %.2e)\n", r2, fabs(r2 - ref) / fabs(ref));

  const int reps = 2000;
  volatile float sink = 0;
  double t0 = now(); for (int r = 0; r < reps; r++) sink += dot_fdot(a, b, n);  double t1 = now();
  for (int r = 0; r < reps; r++) sink += dot_fmlal(a, b, n);                     double t2 = now();
  printf("FDOT     : %.3f ms/iter\n", 1e3 * (t1 - t0) / reps);
  printf("FMLALB/T : %.3f ms/iter\n", 1e3 * (t2 - t1) / reps);
  return 0;
}
