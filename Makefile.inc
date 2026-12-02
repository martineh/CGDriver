# Makefile.inc -- settings of the CG test suite (included by Makefile)

# Target: AVX2 | NEON | RVV1_M2_256 | SVE_128 | SVE_256
SIMD = AVX2

# ON: the reference kernels stay scalar (-fno-tree-vectorize)
NO_AUTOVEC = ON

# Highway checkout, built in $(GO_HIGHWAY_HOME)/build (libhwy).
# Empty: no hwy backend.  Can also come from the environment.
GO_HIGHWAY_HOME ?= $(HOME)/highway/

# ---- make bench --------------------------------------------------------
# Backends to run (hwy needs GO_HIGHWAY_HOME, rvv needs SIMD = RVV1_M2_256)
BACKENDS  = ref avx2 hwy

# all | some | ids | names (in MATRIX_DIR) | .mtx files (globs allowed)
MATRICES  = @matrices.txt

# Directory of the matrices given by name: NAME/NAME.mtx or NAME.mtx
MATRIX_DIR = /matrices/MM/

#SOLVERS  = fp64 fp64-p32 fp32 s32-a64 mpir
SOLVERS   = fp64 fp64-p16 fp64-p32 adaptive mpir mpir-bf16

REPS      = 5

THREADS   = 1

CSV       = output/results_nuevos_cmts.csv

UFGET_DIR = 

UFGET_URL =

# Command prefix for the programs (e.g. qemu-riscv64 ... when cross testing)
RUN       =
