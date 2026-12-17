# Makefile -- low-precision PCG solvers (scalar and Arm SVE2 kernels)
#
#   make            native build with SVE2 kernels (on the Arm target: Kunpeng 920B/920F)
#   make scalar     scalar kernels only (any platform)
#   make CC=aarch64-linux-gnu-gcc            cross build for testing under QEMU
#
# The scalar kernels are compiled with -fno-tree-vectorize so that the "scalar" results are
# really scalar; the SVE2 kernels use ACLE intrinsics (vector-length agnostic).

CC      ?= gcc
OPT     ?= -O3
ARCH    ?= -march=armv8.2-a+sve2
CFLAGS  = $(OPT) -std=gnu11 -fopenmp -Wall -Wno-unused-function -fno-tree-vectorize
LDLIBS  = -lm

OBJ_COMMON = main.o setup.o solvers.o util.o kernels_scalar.o

all: CFLAGS += -DUSE_SVE $(ARCH)
all: pcg_lp

pcg_lp: $(OBJ_COMMON) kernels_sve.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

scalar: pcg_lp_scalar

pcg_lp_scalar: $(OBJ_COMMON:.o=.s.o)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

kernels_scalar.o: kernels_scalar.c pcg_lp.h
	$(CC) $(CFLAGS) -fno-tree-vectorize -c -o $@ $<

kernels_scalar.s.o: kernels_scalar.c pcg_lp.h
	$(CC) $(CFLAGS) -fno-tree-vectorize -c -o $@ $<

%.s.o: %.c pcg_lp.h
	$(CC) $(CFLAGS) -c -o $@ $<

%.o: %.c pcg_lp.h
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f *.o pcg_lp pcg_lp_scalar

.PHONY: all scalar clean
