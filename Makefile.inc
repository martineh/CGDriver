# Makefile.inc -- settings of the CG test suite (included by Makefile)

# Target: AVX2 | NEON | RVV1_M2_256 | SVE_128 | SVE_256
SIMD = SVE_256

# ON: the reference kernels stay scalar (-fno-tree-vectorize)
NO_AUTOVEC = ON

# Highway checkout, built in $(GO_HIGHWAY_HOME)/build (libhwy).
# Empty: no hwy backend.  Can also come from the environment.
GO_HIGHWAY_HOME ?= /root/martineh/software/highway/

# ---- make bench --------------------------------------------------------
# Backends to run (hwy needs GO_HIGHWAY_HOME, rvv needs SIMD = RVV1_M2_256)
BACKENDS  = ref hwy sve2

# all | some | ids | names (in MATRIX_DIR) | .mtx files (globs allowed)
MATRICES  = @matrices_toga.txt

# Directory of the matrices given by name: NAME/NAME.mtx or NAME.mtx
MATRIX_DIR = /home/hmartinez/SpMV/matrix/

SOLVERS  = fp64 fp64-p32 fp32 s32-a64 mpir
#SOLVERS   = s32-a64

REPS      = 1

THREADS   = 1

CSV       = output/results.csv

UFGET_DIR = 

UFGET_URL =

# Command prefix for the programs (e.g. qemu-riscv64 ... when cross testing)
RUN       =
