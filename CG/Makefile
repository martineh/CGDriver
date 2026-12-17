
# Makefile -- CG test suite. Settings in Makefile.inc.
#
#   make          build/All_tests, build/check_kernels, build/probe_kernels
#   make check    every kernel of every backend against the reference
#   make probe    every SIMD kernel in its own process
#   make bench    the batch of Makefile.inc
#   make clean

include Makefile.inc

CC = g++

.DEFAULT_GOAL := all

# ----------------------------------------------------------------------
# Architecture flags
# ----------------------------------------------------------------------

ifeq ($(strip $(SIMD)), AVX2)
CFLAGS = -mavx2 -mfma -march=haswell -maes
else ifeq ($(strip $(SIMD)), NEON)
CFLAGS = -march=armv8-a
else ifeq ($(strip $(SIMD)), RVV1_M2_256)
CFLAGS = -march=rv64gcv_zfh
else ifeq ($(strip $(SIMD)), SVE_128)
CFLAGS = -march=armv8-a+sve
else ifeq ($(strip $(SIMD)), SVE_256)
CFLAGS = -march=armv8-a+sve2
else
$(error ERROR: Type of arch='$(SIMD)' unsupported)
endif

ifeq ($(strip $(NO_AUTOVEC)), ON)
CFLAGS += -fno-tree-vectorize
endif

SRC_DIR = src
OBJ_DIR = build

CFLAGS += -Wall -O3 -fopenmp -ffp-contract=off \
          -D$(strip $(SIMD)) -I$(SRC_DIR)

LDFLAGS = -lm -fopenmp

# ----------------------------------------------------------------------
# Drivers
# ----------------------------------------------------------------------

DRIVERS = All_tests check_kernels probe_kernels
TARGETS = $(DRIVERS:%=$(OBJ_DIR)/%)

# ----------------------------------------------------------------------
# Backend-specific source files
# ----------------------------------------------------------------------

RVV_SRCS = $(SRC_DIR)/kernels_rvv.c \
           $(SRC_DIR)/spmv_rvv.c

SVE2_SRCS = $(SRC_DIR)/kernels_sve2.c \
            $(SRC_DIR)/spmv_sve2.c

# Common sources and reference backend.
# Exclude drivers and architecture-specific sources.

SRCS := $(filter-out \
          $(DRIVERS:%=$(SRC_DIR)/%.c) \
          $(RVV_SRCS) \
          $(SVE2_SRCS), \
          $(wildcard $(SRC_DIR)/*.c))

# ----------------------------------------------------------------------
# RVV backend
# ----------------------------------------------------------------------

ifeq ($(strip $(SIMD)), RVV1_M2_256)
SRCS += $(RVV_SRCS)
CFLAGS += -DHAVE_RVV
else
BACKENDS := $(filter-out rvv,$(BACKENDS))
endif

# ----------------------------------------------------------------------
# SVE2 backend
# ----------------------------------------------------------------------

ifeq ($(strip $(SIMD)), SVE_256)
SRCS += $(SVE2_SRCS)
CFLAGS += -DHAVE_SVE2
else
BACKENDS := $(filter-out sve2,$(BACKENDS))
endif

# ----------------------------------------------------------------------
# Highway backend
# ----------------------------------------------------------------------

ifneq ($(strip $(GO_HIGHWAY_HOME)),)
SRCS += $(wildcard $(SRC_DIR)/go_highway/*.c)
CFLAGS += -I$(GO_HIGHWAY_HOME) -DGO_HIGHWAY
LDFLAGS += -L$(GO_HIGHWAY_HOME)/build -lhwy
else
BACKENDS := $(filter-out hwy,$(BACKENDS))
endif

# ----------------------------------------------------------------------
# Object files
# ----------------------------------------------------------------------

OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(SRCS))

# ----------------------------------------------------------------------
# Build rules
# ----------------------------------------------------------------------

all: $(TARGETS)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(TARGETS): $(OBJ_DIR)/%: $(SRC_DIR)/%.c $(OBJS) $(SRC_DIR)/cg_tests.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) $< $(OBJS) -o $@ $(LDFLAGS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(SRC_DIR)/cg_tests.h Makefile.inc Makefile | $(OBJ_DIR)
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------

check: $(OBJ_DIR)/check_kernels
	OMP_NUM_THREADS=$(THREADS) $(RUN) ./$(OBJ_DIR)/check_kernels

probe: $(OBJ_DIR)/probe_kernels
	OMP_NUM_THREADS=$(THREADS) $(RUN) ./$(OBJ_DIR)/probe_kernels

bench: $(OBJ_DIR)/All_tests
	OMP_NUM_THREADS=$(THREADS) UFGET_DIR=$(UFGET_DIR) UFGET_URL=$(UFGET_URL) MATRIX_DIR=$(MATRIX_DIR) \
	$(RUN) ./$(OBJ_DIR)/All_tests --backends "$(BACKENDS)" --solvers "$(SOLVERS)" \
	  --reps $(REPS) --csv $(CSV) $(MATRICES)

clean:
	rm -rf $(OBJ_DIR)/*

.PHONY: all check probe bench clean

