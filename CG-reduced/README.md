# pcg_lp: low-precision PCG for the OpenFOAM pressure systems (scalar and Arm SVE2)

C/OpenMP implementation of the solvers of the experimental section:

| Solver | Matrix (scaled, stored) | Search vector read by the SpMV | Vectors and arithmetic |
|---|---|---|---|
| `PCG_FP64` | FP64 | FP64 | FP64 (reference) |
| `PCG_FP32` | FP32 | FP32 | FP32 (baseline) |
| `PCG_FP32_p16` | FP32 | FP16 copy of p (power-of-two scaling) | FP32 |
| `PCG_U16RS` | FP16 off-diagonal entries, FP32 diagonal with row-sum-preserving compensation | FP32 | FP32 |
| `PCG_U16RS_p16` | as `PCG_U16RS` | FP16 copy of p | FP32 |

Each solver runs:
- **unfused** (one pass per vector operation) or **fused** (three passes per iteration: SpMV + γ, updates + reductions, new p);
- with **scalar** kernels or **SVE2** kernels.

All variants use the same CSR layout: off-diagonal entries with int32 indices, plus a separate diagonal.

If the matrix is not an M-matrix, the 16-bit solvers fall back to the diagonal correction and are labelled `U16C`.

## Build

- **Kunpeng 920B/920F:** `make`. This builds `pcg_lp` with both kernel sets; it needs GCC ≥ 10 or clang ≥ 12 for the SVE ACLE. `ARCH=-mcpu=native` is an alternative to the default `-march=armv8.2-a+sve2`.
- **Any platform, scalar only:** `make scalar` builds `pcg_lp_scalar`.
- **Cross build for testing:** `make CC=aarch64-linux-gnu-gcc`, then run it under QEMU: `QEMU_LD_PREFIX=/usr/aarch64-linux-gnu qemu-aarch64 -cpu max,sve512=on ./pcg_lp ...`.

The scalar kernels are compiled with `-fno-tree-vectorize` in both builds, so the scalar results are really scalar.

The CSR SVE2 kernels are vector-length agnostic. The program prints the vector length it runs with, which should be 512 bits on the target.

**`VLEN` (SELL-C-σ).** The SELL chunk height is fixed at compile time from the vector length of the target: `make VLEN=512` (default) gives C = 16 rows per chunk for the FP32/FP16 family and C = 8 for FP64, so one chunk column is exactly one SVE vector. On a 256-bit machine, build with `make VLEN=256` (C = 8 and 4); on a 128-bit one, `VLEN=128`. Changing `VLEN` triggers a full rebuild. If the machine's vector length differs from `VLEN`, the program prints a warning and skips the SVE2 SELL runs (the scalar SELL kernels and all CSR kernels still run).

## Run

```
OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores ./pcg_lp --case 1      # 3DCavity
OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores ./pcg_lp --case 2      # DrivAerB10
```

- **Inputs.** `--case` uses the same files as `Toga_tests_lp.m` (`../Matrices/...`) and OpenFOAM's tolerances: 3DCavity tol = 1e-6, relTol = 0.05; DrivAer tol = 1e-7, relTol = 0.01. To use other files, give `--mtx A.mtx --rhs b.mtx [--x0 x0.mtx] --tol t --reltol r`.
- **Options:**
  - `--solvers fp64,fp32,fp32_p16,u16rs,u16rs_p16`: default all.
  - `--fused 0|1|2`: unfused, fused, or both (default both).
  - `--sve 0|1|2`: scalar, SVE2, or both (default both).
  - `--reps N`: timed repetitions after one warm-up run (default 5). The output gives the minimum and the median.
  - `--margin m`: stop at m × threshold (default 0.5).
  - `--maxit N`, `--zero-x0`.
  - `--format csr|sell|both`: storage of the off-diagonal part (default `csr`). With `sell`, the operator built for each solver is converted to SELL-C-σ before the solves.
  - `--sigma S`: SELL sorting window (default 1, no sorting). With S > 1 the rows are sorted by decreasing length inside each window of S rows; the operator becomes P A Pᵀ, and b, the stopping weights and the solution are permuted outside the timed region. For the 7-point stencils σ = 1 is enough (padding < 1 %); σ helps on matrices with irregular rows.
  - `--nojacobi`: skip the Jacobi step. After scaling, the diagonal is 1 for FP64/FP32 and 1 + O(u16) for the 16-bit operator.
  - `--csv file`: one line per configuration, with the columns `case, n, solver, kernels, fused, jacobi, iter, R, R/R0, relres2, ok, tmin, tmed, bytes, threads, rhs, ms/iter, format, sigma` (sigma = 0 for CSR).
- **Threads.** Use enough threads to saturate memory bandwidth, and pin them. All kernels and the first-touch initialization use the same static partition (`util.c`), so each thread works on memory it touched first. For runs on one NUMA node, bind with `numactl --cpunodebind=0 --membind=0`.

## What is computed and timed

1. **Read and check.** The matrix is read and expanded if it is stored as symmetric. The program checks for a positive diagonal and for the M-matrix property (off-diagonals ≤ 0, row sums ≥ 0).
2. **OpenFOAM's normalization, in FP64.** With x_ref = mean(x0)·1:
   - s = ‖A·x0 − A·x_ref‖₁ + ‖b − A·x_ref‖₁ + 1e-20;
   - R0 = ‖b − A·x0‖₁ / s;
   - threshold: ‖b − Ax‖₁ < max(tol, relTol·R0)·s.

   The time of this step is reported as "OpenFOAM's own work", because OpenFOAM computes it before iterating anyway.
3. **Correction system.** The solvers solve Ã c = D^{-1/2} r0 from c = 0, with x = x0 + D^{-1/2} c. Their stopping test is the L1 norm of the recursively updated residual of the original system, Σ w_i |r_i| with w = D^{1/2}·1, at margin × threshold.
4. **Setup per solver, reported separately, not in the solve time.** It covers the scaling ah_ij = a_ij·(dh_i·dh_j), which is exactly symmetric; the conversion to FP32 or FP16; the compensation or correction; and the first touch of the workspace.
5. **Timed:** only the solve. One warm-up run, then `--reps` runs.
6. **Check, not timed:** x = x0 + D^{-1/2} c in FP64, then R = ‖b − Ax‖₁/s, R/R0, and ok = R < max(tol, relTol·R0).

## Output

| Column | Meaning |
|---|---|
| `iter` | iterations |
| `R`, `R/R0` | true OpenFOAM residual and reduction, in FP64 |
| `ok` | target met by the true residual |
| `tmin`, `tmed` | minimum and median solve time over the repetitions |
| `ms/iter` | time per iteration |
| `MB/iter` | bytes moved per iteration, model (see below) |
| `GB/s` | effective bandwidth = model bytes / `tmin` |

The bytes model counts each vector element read or written once per pass. The SpMV counts:
- values and column indices;
- row pointers;
- the diagonal;
- the operand, **read once**;
- the result.

This is the compulsory traffic; the real traffic of the gather can be larger. For SELL, values and indices count every stored entry, padding included (`nstored`), and the row pointers are replaced by one 8-byte offset per chunk. The setup line reports C, σ and the padding.

Comparing `GB/s` with a STREAM triad measurement shows how close each solver is to the bandwidth limit.

The summary gives each time relative to:
- PCG_FP64 with the same format, kernels and fusion;
- PCG_FP32 with the same format, kernels and fusion;
- unfused scalar PCG_FP64 in CSR.

## Implementation notes

- **FP16 copy of p.**
  - The SpMV gathers from h = fl16(p/s), where s is a power of two. x and r are updated along h with α = σ/γ, σ = rᵀh, γ = hᵀ(Ãh); the factor s cancels. This is the consistent formulation (Algorithm 2 of the paper).
  - Unfused: s = 2^⌈log2 ‖p‖∞⌉, which takes one extra pass.
  - Fused: s comes from the bound ‖p_new‖∞ ≤ max|invd·r| + |β|·‖p_old‖∞. Both terms come from passes that already exist (K2 and the previous K3), so no pass is added.
- **Reductions.**
  - Scalar: accumulated in FP64.
  - SVE2: FP32 lanes over blocks of 1024 elements, then FP64.
  - In both, per-thread partials are combined in thread order, so the results are reproducible for a given number of threads.
- **SVE2 SpMV.** CSR, row by row:
  - a predicated vector per row (`whilelt`);
  - contiguous loads of values (`ld1w`, or `ld1uh` + `fcvt` for FP16) and column indices;
  - a gather of the operand (`ld1w` gather, or `ld1uh` gather + `fcvt`);
  - `fmla`, then `faddv`.

  Rows longer than the vector length loop. With about 7 nonzeros per row, half of the 16 FP32 lanes are idle, but the data moved is the same as in the scalar kernel.
- **Scalar FP16 on x86.** x86 has no scalar FP16 conversion instructions, so `pcg_lp_scalar` on x86 emulates them in software. Its FP16 timings are meaningless; use it for correctness only. On Arm, `fcvt` is native.

- **No run-time conditionals in the loops.** The variants of each kernel are fixed at compile time:
  - FP32 or FP16 matrix values, and FP32 or FP16 operand;
  - fused dot product or not;
  - Jacobi step or not;
  - FP16 copy of p or not;
  - L1 or L2 stopping norm (`g_stop_l2`).

  Each variant is a separate function, generated by a macro (`DEF_SPMV32`, `DEF_K2_32`, ...). The function stored in the `kern32`/`kern64` table only selects the variant, once per call and outside the parallel region.

  Passing 0/1 flags to a `static inline` worker is not enough. GCC outlines the OpenMP parallel region before inlining, so the flags reach the loops as run-time values. With `nm kernels_*.o | grep _omp_fn`, the 24 parallel bodies of the earlier version become 60, one per variant.

### SELL-C-σ

- **Layout** (`setup.c`, `sell_layout`, `op32_to_sell`, `op64_to_sell`). As in the attached `sellp.c`, rows are grouped in chunks of C consecutive rows, each chunk is padded to its longest row and stored column-major: entry j of row r = b·C + s is at `cp[b] + j·C + s`. Only the off-diagonal entries go to SELL; the diagonal stays in its own vector, as in CSR. Padding has value 0 and the row's own index as column, so the gather stays in bounds and touches a line already in cache. Chunk offsets are `int64_t`, so matrices with more than 2³¹ stored entries work.
- **Kernels.** The SVE2 kernels load one chunk column per instruction (`svld1` for values and indices, one gather for x) and accumulate the C rows in one vector, with no horizontal reductions; the last, partial chunk uses a `whilelt` predicate. The four FP32-family variants (FP32/FP16 values × FP32/FP16 operand) and FP64 mirror the CSR ones, including `svmlalb_f32` for FP16×FP16 and the γ = pᵀq fusion. The scalar kernels have the same structure with a C-wide accumulator array.
- **Partition.** The static partition (`prange`) is in blocks of max(C, 16) rows, so each thread owns whole chunks, and the conversion fills them by first touch with the same partition as the solves.

## Files

| File | Contents |
|---|---|
| `pcg_lp.h` | types, kernel tables, prototypes, `SELL_VLEN`/C |
| `main.c` | driver, timing, output |
| `setup.c` | MatrixMarket input, scaling, OpenFOAM threshold, stored operators, CSR → SELL-C-σ conversion, final check |
| `solvers.c` | `pcg32` (FP32 family: unfused/fused × p/p16) and `pcg64` |
| `kernels_scalar.c`, `kernels_sve.c` | kernels with identical interfaces |
| `util.c` | aligned allocation, static partition, timer |

## Tested

On a synthetic 216,000-cell pure-Neumann Laplacian with one reference cell (3DCavity tolerances):
- `x86 scalar` and `aarch64 SVE2 under QEMU (512 bits)` give 59 iterations and R = 2.32e-2 for every solver, unfused and fused, identical to the Octave bundle;
- the same holds with `--nojacobi`;
- a general SPD matrix triggers the fallback (`U16C`);
- SELL (scalar on x86, SVE2 at 512 bits under QEMU) gives the same iterations and residuals as CSR for every solver, unfused and fused, with σ = 1 and σ = 64 (padding 0.7 % on the 7-point case; 52 % → 10 % with σ = 64 on the irregular SPD matrix);
- a 256-bit run of a `VLEN=512` build skips the SVE2 SELL kernels with a warning.

These programs have not yet been timed on real hardware.
