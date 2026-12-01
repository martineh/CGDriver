# CG test suite in C: precision variants × kernel backends

This is a C port of the Octave test suite for solving symmetric positive definite (SPD) systems with CG. Every solver runs on several kernel backends: the plain-loop reference, hand-written intrinsics for each architecture (RVV 1.0, NEON, AVX2, AVX-512) and Google Highway. One command runs the whole batch and times every solve.

| Label | Matrix | Vectors | Scalars | Arithmetic | C routine | Called from |
|---|---|---|---|---|---|---|
| CG-FP64 | FP64 | FP64 | FP64 | FP64 | `cg` | `run_test_cg_ref` |
| CG-FP64-p32 | FP64 | FP64, **p in FP32** | FP64 | FP64 | `cg_p32` | `run_test_cg_reduced` |
| CG-FP64-p16 | FP64 | FP64, **p in BF16** | FP64 | FP64 | `cg_fp64_p16` | `run_test_cg_reduced` |
| CG-FP32 | FP32 | FP32 | FP32 | FP32 | `cg_fp32` | `run_test_cg_reduced` |
| CG-S32-A64 | FP32 | FP32 | FP32 | **FP64** | `cg_s32` | `run_test_cg_reduced` |
| CG-FP32-p16 | FP32 | FP32, **p in BF16** | FP32 | FP32 | `cg_p16` | `run_test_cg_reduced` |
| CG-adaptive | **FP64 / FP32 / BF16 / dropped**, by entry size | FP64 | FP64 | FP64 | `cg_adaptive` | `run_test_cg_adaptive` |
| CG-MP-FP64+32 | FP64 outer / FP32 inner | | | FP64 / FP32 | `cg_mpir` + `cg_fp32` | `run_test_cg_mpir` |
| CG-MP-FP32+16 | FP32 outer / **BF16 inner** | FP32 outer / **BF16 inner** | FP32 | FP32 | `cg_mpir_bf16` + `cg_bf16` | `run_test_cg_mpir_bf16` |
| CG-MP-FP64+16 | FP64 outer / **BF16 inner** | FP64 outer / **BF16 inner** | FP64 / FP32 | FP64 / FP32 | `cg_mpir64_bf16` + `cg_bf16` | `run_test_cg_mpir64_bf16` |

| Backend | Kernels | Threads |
|---|---|---|
| `ref` | plain loops (`src/kernels.c`, `src/spmv.c`), the baseline | 1 |
| `rvv` | RVV 1.0 intrinsics (`src/kernels_rvv.c`, `src/spmv_rvv.c`), only on RISC-V V | 1, like the Ginkgo RVV SpMV |
| `neon` | AArch64 NEON intrinsics (`src/kernels_neon.c`, `src/spmv_neon.c`), only on ARM 64-bit | 1, like rvv |
| `avx2` | AVX2 + FMA intrinsics (`src/kernels_avx2.c`, `src/spmv_avx2.c`), on x86-64 with AVX2 (Haswell, Zen and later); also built with `SIMD = AVX512*`, to compare with avx512 | 1, like rvv |
| `avx512` | AVX-512 intrinsics (`src/kernels_avx512.c`, `src/spmv_avx512.c`), only on x86-64 with AVX-512F/BW/DQ/VL; native BF16 conversion with `SIMD = AVX512_BF16` | 1, like rvv |
| `hwy` | Google Highway (`src/go_highway/kernels_hwy.c`, `spmv_hwy.c`, `bf16_hwy.h`) | OpenMP, `THREADS` in `Makefile.inc` |

The BF16 kernels, those of CG-FP32-p16, CG-FP64-p16, CG-adaptive, CG-MP-FP32+16 and CG-MP-FP64+16 (`to_bf16`, `axpy_p16`, `aypx_p16`, `dot_p16`, `spmv_p16`, `spmv_adaptive`, the seven `_bf16` kernels and the five `_p16d`/`to_bf16d` kernels), exist in every backend: `ref`, `rvv`, `neon`, `avx2`, `avx512` and `hwy` (`--list` shows it).

**CG-FP64-p16** is CG-FP64-p32 with `p` stored in BF16 instead of FP32: the matrix, the other vectors and the arithmetic are FP64, and `p = u + beta*p` is rounded once from FP64 to BF16 (`double_to_bf16.m`: `round_to_bf16`, the rounding already used for A3 in CG-adaptive, then an exact conversion to the BF16 pattern).

**CG-MP-FP64+16** is CG-MP-FP64+32 with the inner solver of CG-MP-FP32+16: the refinement is in FP64 with the FP64 matrix, and the inner PCG is `cg_bf16` (matrix, `M` and every vector in BF16, FP32 arithmetic). The matrix, `M` and the normalized residual go from FP64 to BF16 with one rounding (`double_to_bf16`), and the correction is widened exactly to FP64 for the update.

**CG-adaptive (AP with 4 buckets: FP64, FP32, BF16, dropped)** follows `run_test_cg_adaptive.m`: same thresholds, same buckets, and the reference SpMV is Octave's `S*x`, adding the entries of each row in increasing column order whatever their bucket, so `ref` gives the numbers of your original `.m` files bit for bit. For that, `ref` works on `S` as Octave stores it, the three parts merged into one FP64 matrix, built once outside the timing; the vector backends read the three parts in their own precision (A1 FP64, A2 FP32, A3 BF16) and add part by part, so their last bits differ, as for every other solver. Because of that, the `ref` time of CG-adaptive is now that of an FP64 SpMV (before it summed the three parts one after the other and was about twice as slow), and the speed-up of the vector backends over `ref` for CG-adaptive is smaller than before.

**CG-MP-FP32+16** is CG-MP-FP64+32 one precision lower: the refinement (residual `b - A*x`, its norm and the update of `x`) is done in FP32 with the FP32 matrix, and the inner PCG (`cg_bf16`) keeps the matrix, `M` and every vector (`x`, `r`, `u`, `p`, `s`) in BF16 and computes in FP32, rounding every vector result to BF16 once. No machine here has BF16 arithmetic, so all backends store in BF16 and compute in FP32; where there are BF16 instructions they are used: with `SIMD = AVX512_BF16` the avx512 backend converts with `VCVTNEPS2BF16` and computes `dot_bf16` (and `nrm2_bf16`) with `VDPBF16PS`. The parameters are those of CG-MP-FP64+32 (`max_iter_outer`, `tol_res_outer`, `max_iter_inner`, `tol_res_inner`). As in Octave, the FP32 convergence tests compare in single (`single(tol)*res0`).

Every `.m` file has a `.c` file with the same name, the same routine names and the same arguments, so each C file can be read next to its Octave counterpart.

---

## Quick start on the Banana Pi

```sh
export GO_HIGHWAY_HOME=$HOME/highway   # your Highway checkout, built in build/ (or set it in Makefile.inc)
make            # build/All_tests, build/check_kernels, build/probe_kernels
make probe      # every rvv, neon and hwy kernel in its own process: lists any that crash
make check      # every rvv, neon and hwy kernel against the reference
make bench      # the batch of Makefile.inc, on screen and into results.csv
```

Everything is compiled with `g++` (`CC = g++`), as in your other projects. The `.c` files are valid C and C++; the only C++-specific piece is a small proxy in `cg_tests.h` that lets `xmalloc` convert to any pointer type.

---

## Makefile.inc

The build follows the layout of your SpMV project: `Makefile.inc` with `SIMD`, `NO_AUTOVEC` and `GO_HIGHWAY_HOME`, sources in `src/`, Highway sources in `src/go_highway/`, output in `build/`. Any setting can also be given on the command line, e.g. `make bench MATRICES="35 1440" REPS=5`.

| Setting | Default | Meaning |
|---|---|---|
| `SIMD` | `RVV1_M2_256` | `AVX2`, `AVX512`, `AVX512_BF16`, `NEON`, `RVV1_M2_256`, `SVE_128` or `SVE_256`: selects `-march` (RVV: `-march=rv64gcv_zfh`; AVX512: `-march=skylake-avx512`; AVX512_BF16: the same plus `-mavx512bf16`, GCC 10 or later) and is passed as `-D$(SIMD)` |
| `NO_AUTOVEC` | `ON` | `ON`: `-fno-tree-vectorize`, so the reference kernels stay scalar |
| `GO_HIGHWAY_HOME` | empty (or from the environment) | Highway checkout built in `build/`: adds `src/go_highway/*.c`, `-I$(GO_HIGHWAY_HOME) -DGO_HIGHWAY` and `-L$(GO_HIGHWAY_HOME)/build -lhwy`; empty = no hwy backend |
| `BACKENDS` | `ref rvv neon avx2 avx512 hwy` | backends that `make bench` runs; hwy is dropped without `GO_HIGHWAY_HOME`, rvv without `SIMD = RVV1_M2_256`, neon without `SIMD = NEON` (or `SVE_128`/`SVE_256`), avx2 without `SIMD = AVX2`, `AVX512` or `AVX512_BF16`, avx512 without `SIMD = AVX512` or `AVX512_BF16` |
| `MATRICES` | `all` | `all` (the 88 SPD problems), `some`, ids, names of local matrices (`ship_003 ldoor ...`, looked up in `MATRIX_DIR`), `.mtx` files (globs allowed, e.g. `matrix/*/*.mtx`), or `@FILE`: the matrices listed in FILE (e.g. `@matrices.txt`) |
| `MATRIX_DIR` | `matrix` | where a name is looked up: `MATRIX_DIR/NAME/NAME.mtx` or `MATRIX_DIR/NAME.mtx` |
| `SOLVERS` | all ten | `fp64 fp64-p32 fp64-p16 fp32 s32-a64 fp32-p16 adaptive mpir mpir-bf16 mpir64-bf16` |
| `REPS` | `3` | repetitions of each solve; the mean is reported |
| `THREADS` | `1` | `OMP_NUM_THREADS` (only the hwy kernels are multithreaded) |
| `CORES` | empty | cores to pin `make bench`, `check` and `probe` to, with `taskset -c` (e.g. `2`, or `0-3` for 4 threads); empty = no pinning |
| `CSV` | `results.csv` | CSV output of `make bench` |
| `UFGET_DIR` | `$(HOME)/UFget_mm` | matrix cache |
| `UFGET_URL` | empty | collection server; empty = sparse.tamu.edu, then the fallbacks |
| `RUN` | empty | command prefix, e.g. QEMU when testing a cross build on x86 |

Keep `THREADS = 1` for a like-for-like comparison: the ref, rvv, neon, avx2 and avx512 kernels are single-threaded. With more threads, only hwy speeds up.

---

## Output of make bench

```
Backends (kernels used by each; ref = reference fallback):
  ref    all 44 kernels
  rvv    all 44 kernels
  hwy    all 44 kernels
Repetitions per solve: 3 (mean time shown)   OMP_NUM_THREADS = 1
==================================================
     HB/bcsstk13  (id 35, matrix/bcsstk13/bcsstk13.mtx)  m = 2003, nnz = 83883
     bcsstk13       |  CG-FP64:       | ref |             79| 8.09e-01| 9.12e-05|    1.00|    141.864 ms|   1.7958 ms/it|
     bcsstk13       |  CG-FP64:       | rvv |             79| 8.09e-01| 9.92e-05|    1.00|   ...
     bcsstk13       |  CG-FP64:       | hwy |             80| 8.08e-01| 9.44e-05|    1.00|   ...
     bcsstk13       |  CG-FP64-p32:   | ref |             77| ...
...
==================================================

Summary: minimum time of each solve in ms (in parentheses: speed-up over ref)
  * iterations differ from ref (column iter)    ! breakdown

matrix           m        nnz  solver              iter                   ref                   rvv                   hwy
bcsstk13      2003      83883  CG-FP64               79             141.864        ...  ( 2.10x)        ...  ( 1.80x)
                               CG-FP64-p32           77                 ...        ...* ( ....x)        ...  ( ....x)
...
Geometric mean of the speed-ups over ref:
solver               rvv       hwy
CG-FP64            ....x     ....x
...
```

The columns are: iterations (for MPIR: outer and total inner), relative error, relative residual, the `spmv_bytes` cost model, the mean time of one solve over the repetitions, and that time per CG iteration. Under each line, a second one gives the share of the solve spent in each operation (spmv, dot, axpy, aypx, nrm2, vmul, copy, conv = to_single/to_double, other): every kernel call is timed in the dispatch of `backend.c`. The CSV has `t_total_s`, `t_iter_s` and one `t_<op>_s` column per operation, all means over the repetitions, in seconds per solve. The backends of one solver are on adjacent lines.

At the end, the summary lists every matrix by name, one line per solver, with the minimum time of each backend and its speed-up over `ref`; the `iter` column is the first backend's count, and `*` marks a backend that needed a different number of iterations. The geometric mean of the speed-ups over all matrices closes the table.

`results.csv` has one row per solve:

```
id,matrix,m,nnz,solver,backend,threads,iter,inner_iter,breakdown,relerr,relres,cost_model,t_min_s,t_median_s,reps
```

**What is timed:** only the call to the solver (`cg`, `cg_p32`, `cg_fp32`, `cg_s32`, `cg_p16`, `cg_adaptive`, `cg_mpir`, `cg_mpir_bf16`), including the work vectors it allocates and its final residual check. Reading the matrix, building `b`, converting to FP32 and computing the errors are outside. Because each solve is repeated and the minimum is kept, the first-touch cost of new memory does not count.

**Same system for every backend:** `b = A*xact`, the FP32 copies of the data and the error checks always use the reference kernels (`_ref`), so all backends solve exactly the same system and are measured the same way.

`./All_tests` without options behaves as before: reference backend only, and the result lines of the Octave version (so the output can still be compared with Octave using `diff`).

### All_tests options

```
./All_tests [--backends LIST] [--solvers LIST] [--reps N] [--csv FILE] [--list] [all | some | id ... | name ... | file.mtx ... | @list]
```

An argument that contains `/` or ends in `.mtx` is read as a local Matrix Market file (`UFread`), with no index and no download. Any other argument that is not a number is a matrix name, read from `MATRIX_DIR/NAME/NAME.mtx` or `MATRIX_DIR/NAME.mtx` (environment variable, default `matrix`). Id and name come from the SuiteSparse header comments if the file has them; otherwise the case number is its position and the name is the file name. Ids, names and files can be mixed.

`@FILE` is replaced by the matrices listed in FILE: names, ids or `.mtx` files, separated by spaces, commas or newlines, with `#` comments; a leading `~/` is replaced by `$HOME/`, as the shell does on the command line. `matrices.txt` is an example (the 20 local matrices, sorted by nnz): `make bench MATRICES=@matrices.txt`, or `MATRICES = @matrices.txt` in `Makefile.inc`. A list that cannot be read, or that has no matrices, stops the run before anything is solved.

`--backends ref,rvv,hwy` (or `all`) turns on timing; `--list` shows the backends compiled in and their kernels. `make bench` passes the `Makefile.inc` settings to these options.

---

## The kernels

The solvers call 44 kernels by name: `copy`, `axpy`, `dot`, `spmv`, and so on. `backend.c` sends each call to the active backend. `rvv`, `neon`, `avx2`, `avx512` and `hwy` implement all 44 (a backend may leave one out with `NO_ENTRY` in its table, and then the `ref` one is used):

| Kernel | Operation | Used by |
|---|---|---|
| `spmv` | y = A x, FP64 | CG-FP64, MPIR outer |
| `spmv_fp32` | FP32 | CG-FP32, MPIR inner |
| `spmv_p32` | FP64 matrix × FP32 p, FP64 sum | CG-FP64-p32 |
| `spmv_s32` | FP32 data, FP64 sum, FP32 result | CG-S32-A64 |
| `copy` `axpy` `aypx` `dot` `nrm2` `vmul` | FP64 vector ops | CG-FP64, CG-FP64-p32, MPIR outer |
| same with `_fp32` | FP32 | CG-FP32, MPIR inner |
| `axpy_p32` `aypx_p32` `dot_p32` | FP64 ops reading/writing p in FP32 | CG-FP64-p32 |
| `axpy_s32` `aypx_s32` `dot_s32` `nrm2_s32` `vmul_s32` | FP32 data, FP64 arithmetic | CG-S32-A64 |
| `to_single` `to_double` | FP64 ↔ FP32 | CG-FP64-p32, MPIR |
| `spmv_p16` | FP32 matrix × BF16 p, FP32 sum | CG-FP32-p16 |
| `to_bf16` `axpy_p16` `aypx_p16` `dot_p16` | FP32 ops reading/writing p in BF16 | CG-FP32-p16 |
| `spmv_adaptive` | A1 x + A2 x + A3 x, with A1 in FP64, A2 in FP32, A3 in BF16 (`ref`: Octave's `S*x`) | CG-adaptive |
| `spmv_p16d` | FP64 matrix × BF16 p, FP64 sum | CG-FP64-p16 |
| `to_bf16d` `axpy_p16d` `aypx_p16d` `dot_p16d` | FP64 ops reading/writing p in BF16; FP64 → BF16 rounded once | CG-FP64-p16, CG-MP-FP64+16 |
| `spmv_bf16` | BF16 matrix × BF16 x, FP32 sum, result rounded to BF16 | inner PCG of CG-MP-FP32+16 and CG-MP-FP64+16 |
| `copy_bf16` `axpy_bf16` `aypx_bf16` `dot_bf16` `nrm2_bf16` `vmul_bf16` | BF16 vectors, FP32 arithmetic, each vector result rounded to BF16 | inner PCG of CG-MP-FP32+16 and CG-MP-FP64+16 |

`axpy` (`y = y + alpha*x`) is one half of Ginkgo's `step_2`, and `aypx` (`y = x + alpha*y`) is Ginkgo's `step_1`. The solvers keep calling `axpy` twice instead of a fused `step_2`. Both move the same bytes (x, r, p, q read and x, r written), and the solver code still mirrors Octave.

**SpMV.** `spmv`, `spmv_fp32` and `spmv_s32` are the Ginkgo kernels. `spmv_s32` is the mixed one that was commented out in Ginkgo, where it had the same template types (float, float, float) as the FP32 kernel. `spmv_p32` is new, built from those two: FP64 values, with the FP32 `p` gathered and widened (`vfwcvt` / `PromoteTo`).

**Vector kernels** follow `step_1`, `step_2` and `compute_conj_dot`:
- `axpy` and `aypx` use one FMA per element (`vfmacc.vf` / `vfmadd.vf`, `MulAdd`).
- `dot` accumulates into a vector and reduces once at the end.
- `nrm2` is `sqrt(dot(x,x))`, as in Ginkgo. If the sum of squares overflows or underflows, it falls back to the scaled reference `nrm2`.
- The s32 kernels widen FP32 to FP64 (`vfwmacc`, `PromoteTo`), compute in FP64 and round once.

LMUL is 2 for FP64 data, as in your kernels. When FP32 and FP64 data are mixed, the FP32 side uses LMUL = 1 so that both get the same `vl`.

**BF16.** A BF16 number is the upper half of an FP32 number; it is stored as its bit pattern in a `uint16_t`, as `single_to_bf16.m` does, so `p` in CG-FP32-p16 and the A3 values in CG-adaptive take 2 bytes. BF16 → FP32 is a 16-bit shift (exact). FP32 → BF16 rounds to nearest, ties to even, as `single_to_bf16.m`; with `SIMD = AVX512_BF16` the avx512 backend uses `VCVTNEPS2BF16`, which rounds the same way but flushes FP32 subnormals (|x| < 2^-126) to zero.

**AVX2.** Same scheme with 256-bit vectors (4 doubles, 8 floats). The vector kernels finish with a short scalar loop (with `fma`, so it rounds like the vector part); the SpMV kernels use the AVX2 gathers and finish each row with masked loads (`vmaskmov`, `vpmaskmovd`) and a masked gather. AVX2 has no BF16 instructions: FP32 → BF16 is the integer rounding of `single_to_bf16.m`, and `spmv_p16` gathers 32-bit words as in avx512 (same padding).

**AVX-512.** The vector kernels finish each vector with masked loads and stores, so there are no scalar tail loops. The SpMV kernels load `x(cols)` with gather instructions (`vgatherdpd`, `vgatherdps`), also masked for the last strip of a row. AVX-512 has no 16-bit gather: `spmv_p16` and `spmv_bf16` gather the 32-bit word at each BF16 element and shift it, which reads 2 bytes past the element, so the BF16 operand needs one element of padding (`cg_p16` and `cg_bf16` allocate it). With `SIMD = AVX512_BF16`, `dot_bf16` uses `VDPBF16PS`: 32 BF16 pairs per instruction, products exact in FP32, summed into 16 FP32 lanes (subnormal inputs count as zero).

**Highway, BF16.** `hwy` has its own BF16 kernels (`go_highway/bf16_hwy.h` holds the helpers). Highway has a `bfloat16_t` lane type, but its `DemoteTo` from FP32 truncates in Highway 1.0.x (it rounds to nearest only in later versions), so the conversions are integer operations, as in the other backends: the BF16 values are those of `single_to_bf16.m` with every Highway version. The BF16 operand of the SpMV is gathered as the aligned 32-bit word that holds each element (`GatherIndex` on `uint32_t`), keeping the right half: no padding is needed and no 32-bit access is misaligned (some RISC-V cores trap on misaligned vector accesses). Highway 1.0.7 and 1.3.0 were tested.

**NEON and RVV, BF16.** Neither the Jetson Nano (ARMv8.0) nor the BPI-F3 with gcc 13 has BF16 instructions, so both convert with integer operations, exactly like `single_to_bf16.m`: NEON widens with `vshll_n_u16(h, 16)` and narrows with `vshrn_n_u32` after adding `0x7FFF` plus the lowest kept bit; RVV widens with `vzext.vf2` plus a 16-bit shift and narrows with `vnsrl.wx`, keeping BF16 data in `u16m1` with `vl` set for `e32m2` (same SEW/LMUL ratio). Both gather the BF16 operand 16 bits per element (NEON lane by lane, RVV `vluxei32` with SEW = 16), so they need no padding. The RVV kernels put `RVV_BARRIER()` before every change of element width (the gcc 13.2 bug below). `spmv_adaptive` adds the three parts of a row into one FP64 accumulator, as in avx2 and avx512.

**To add or replace a kernel:** write `name_rvv` / `name_hwy` / ... with the same arguments as `name_ref`. A new kernel also needs one line in `CG_KERNELS_BASE` or `CG_KERNELS_BF16` in `backend.c`. A backend can set a kernel to `NULL` there (`NO_ENTRY`) to use the reference one.

### Notes from porting and testing

* **The gcc 13.2 bug also hit the first BF16 RVV kernels.** After a 16-bit load, gcc 13.2 kept SEW = 16 for the widening and for the FP32 `vfmacc`/`vfmul` that followed. On the BPI-F3, whose cores have 16-bit vector FP (Zvfh), this gave wrong numbers instead of an illegal instruction (`axpy_p16`, `dot_p16`, `axpy_bf16`, `aypx_bf16`, `dot_bf16`, `vmul_bf16`, and a `Bus error` in `spmv_bf16`); QEMU with `x-zvfh=true` and Ubuntu's gcc 13.2 gives exactly the same numbers. `RVV_BARRIER()` around the BF16 ↔ FP32 conversions fixes it: with gcc 13.2, `check_kernels` and `probe_kernels` pass for rvv and hwy (Highway 1.0.7 and 1.3.0) with VLEN = 128, 256 and 512, with and without Zvfh, with 1 and 3 threads, and all ten solvers run.
* **gcc 13.2 (Bianbu's compiler) drops `vsetvli` switches in mixed-width loops.** In a loop whose vector length comes from `vsetvl_e64m2`, gcc 13.2 can omit the switch to `e32,m1` before FP32-width instructions. Those instructions (`vfwcvt`, `vfncvt`, `vsll` on 32-bit indices, an FP32 gather) then run with SEW = 64 and raise `Illegal instruction`. On the BPI-F3 this hit `to_single`, `aypx_p32` and `spmv_p32`. The same code built with Ubuntu's gcc 13.2 cross compiler fails identically under QEMU; gcc 13.3 and 14 emit the switch. `RVV_BARRIER()`, an empty `asm` that clobbers `vl` and `vtype`, placed where those kernels move from FP64 to FP32 work, makes gcc 13.2 set the vector type again (one extra `vsetvli` per strip). Mixed-width kernels in your Ginkgo code built with gcc 13.2 can hit the same bug. `make probe` runs each kernel in its own process and prints the word of any faulting instruction.
* **FP64→FP32 conversions use the tail-undisturbed form** (`__riscv_vfncvt_f_f_w_f32m1_tu` with a separate merge vector: `narrow_f64m2` in `kernels_rvv.c`, `DemoteNearest` in `kernels_hwy.c`). This puts the result in registers of its own, at one `vmv1r.v` per strip. It was added while chasing the crash above, which turned out to have another cause, and is kept because it is the form tested on the board.
* **Highway before 1.2 rounds FP64→FP32 to odd on RVV.** Its `DemoteTo(float, double)` uses `vfncvt.rod` (round to odd), not round-to-nearest like a C cast. Ubuntu 24.04 ships Highway 1.0.7, which has this; 1.2.0 fixed it. The hwy kernels therefore narrow with `vfncvt.f.f.w` on RVV (`DemoteNearest` in `kernels_hwy.c`). If your Ginkgo Highway code demotes FP64 to FP32 with Highway < 1.2, it is affected too.
* **gcc 13 crash.** gcc 13 crashes (internal compiler error) at `-O2`/`-O3` with `-fopenmp` when an RVV vector variable is shared into an OpenMP region. Your Ginkgo `step_2_hwy` creates `vtmp = hn::Set(d, tmp)` before `#pragma omp parallel for`. Compiled on its own, that loop crashes gcc 13 with both Highway versions; clang 18 compiles it. The kernels here create such constants inside the region, so gcc 13 builds them.
* **LoadU instead of Load.** On RVV both are the same instruction. On other targets `Load` needs aligned addresses, which row starts and vector chunks are not.
* **The hwy backend is portable.** `ScalableTag<T, 1>` exists only on RVV, so the code uses LMUL = 2 on RVV and LMUL = 1 elsewhere (`kLmul2`). The hwy backend also builds for x86 or Arm, e.g. to run the suite on a laptop.
* **Empty rows** in the Ginkgo RVV SpMV set `y[row] = 0` without calling the lambda. That is right for `y = A*x`. For the advanced SpMV (`y = alpha*A*x + beta*y`) it would drop `beta*y` on empty rows.

---

## Checking the kernels (make check)

`make probe` runs `probe_kernels`. It calls each rvv, neon, avx2, avx512 and hwy kernel in a separate process and reports `ok`, or the signal with the address and word of the faulting instruction. A crash in one kernel does not stop the others. Its first test executes an illegal instruction on purpose, to show that crashes are caught.

`make check` runs `check_kernels`:

`check_kernels` runs every kernel of every backend against the reference:
- vector lengths 0 to 4099, chosen to hit every tail case;
- values of mixed magnitude;
- `nrm2` on vectors whose squares overflow or underflow;
- SpMV on a synthetic matrix with empty, short and 300-entry rows.

`./check_kernels 35 1440` also checks the SpMVs on those SuiteSparse matrices.

Results are compared with a rounding-error bound, because the backends use FMA and sum in a different order. `copy`, `vmul` and the conversions must match exactly. "worst" is the largest error divided by its bound; ≤ 1 passes.

---

## File tree

The programs (one `main` each) are in the top directory; everything else is in `src/`, with the Highway sources in `src/go_highway/` (compiled only when `GO_HIGHWAY_HOME` is set). The groups inside `src/` are logical layers, not subfolders.

```
cg_c/
├── Makefile, Makefile.inc      build and batch settings (SIMD, NO_AUTOVEC, GO_HIGHWAY_HOME, ...)
├── README.md
├── All_tests.c                 All_tests.m  (+ --backends/--solvers/--reps/--csv)
├── matrices.txt                (new)        example list for MATRICES=@matrices.txt
├── octave/                     (new)        UFread.m, UFget_mtx.m, UFget.m, All_tests_list.m: Octave on the same matrices;
│                                            cg_bf16.m, cg_mpir_bf16.m, run_test_cg_mpir_bf16.m: CG-MP-FP32+16;
│                                            cg_mpir64_bf16.m, run_test_cg_mpir64_bf16.m: CG-MP-FP64+16;
│                                            cg_fp64_p16.m, double_to_bf16.m: CG-FP64-p16;
│                                            run_test_cg_reduced.m, cg_s32.m: with CG-S32-A64 and CG-FP64-p16;
│                                            All_tests.m: yours, with the calls to the two new MPIR
├── check_kernels.c             (new)        make check: kernels vs reference
├── probe_kernels.c             (new)        make probe: each kernel in its own process
├── build/                      objects and programs
└── src/
    ├── cg_tests.h              shared header: types, prototypes, conventions
    │
    │   ── matrix input ────────────────────────────────────────────────────
    ├── UFget.c                 UFget.m      id → Group/Name → Name.mtx, downloads if missing
    ├── mmread.c                (new)        Matrix Market reader → CSR + header metadata
    ├── sparse.c                (new)        coo2csr, diag, sparse_free, xmalloc
    │
    │   ── kernels and backends ────────────────────────────────────────────
    ├── backend.c               (new)        dispatch: name() → name_ref / _rvv / _neon / _avx2 / _avx512 / _hwy
    ├── kernels.c               (new)        ref vector kernels (copy, axpy, aypx, dot, nrm2, vmul, ...)
    ├── spmv.c                  spmv.m       ref SpMV (spmv, _fp32, _p32, _s32, _p16), spmv_adaptive.m
    ├── kernels_rvv.c, spmv_rvv.c   (new)    RVV 1.0 intrinsics (only built for RISC-V V)
    ├── kernels_neon.c, spmv_neon.c (new)    NEON intrinsics (only built for AArch64)
    ├── kernels_avx2.c, spmv_avx2.c (new)    AVX2 intrinsics (built with SIMD = AVX2 or AVX512*)
    ├── kernels_avx512.c, spmv_avx512.c (new) AVX-512 intrinsics (only built with SIMD = AVX512*)
    ├── go_highway/kernels_hwy.c, spmv_hwy.c  (new)   Google Highway + OpenMP
    ├── go_highway/bf16_hwy.h                 (new)   BF16 helpers of the Highway kernels
    │
    │   ── solvers ─────────────────────────────────────────────────────────
    ├── check_convergence.c     check_convergence.m
    ├── cg.c                    cg.m         cg (FP64) and cg_fp32 (FP32)
    ├── cg_p32.c                cg_p32.m     FP64, p stored in FP32
    ├── cg_s32.c                cg_s32.m     FP32 storage, FP64 arithmetic
    ├── cg_p16.c                cg_p16.m     FP32, p stored in BF16
    ├── cg_adaptive.c           cg_adaptive.m FP64 CG with the split matrix
    ├── adaptive_split.c        run_test_cg_adaptive.m (first part): A → A1 FP64, A2 FP32, A3 BF16, A4 dropped;
    │                                        adaptive_merge: S = A1 + A2 + A3 in FP64, as Octave (ref only)
    ├── cg_mpir.c               cg_mpir.m    FP64 refinement around cg_fp32
    ├── cg_fp64_p16.c           cg_fp64_p16.m (new) FP64, p stored in BF16
    ├── cg_bf16.c               cg_bf16.m    (new) matrix and vectors in BF16, FP32 arithmetic
    ├── cg_mpir_bf16.c          cg_mpir_bf16.m (new) FP32 refinement around cg_bf16
    ├── cg_mpir64_bf16.c        cg_mpir64_bf16.m (new) FP64 refinement around cg_bf16
    │
    │   ── test harness ────────────────────────────────────────────────────
    ├── bench.c                 (new)        timer, bench result line, CSV row, summary
    ├── run_test_cg_ref.c       run_test_cg_ref.m
    ├── run_test_cg_reduced.c   run_test_cg_reduced.m
    ├── run_test_cg_adaptive.c  run_test_cg_adaptive.m
    ├── run_test_cg_mpir.c      run_test_cg_mpir.m
    ├── run_test_cg_mpir_bf16.c run_test_cg_mpir_bf16.m (new)
    ├── run_test_cg_mpir64_bf16.c run_test_cg_mpir64_bf16.m (new)
    ├── spmv_bytes.c            spmv_bytes.m
    ├── disp_results_cg.c       disp_results_cg.m        (+ octave_fmt)
    └── disp_results_cg_mpir.c  disp_results_cg_mpir.m
```

## Call tree

```
All_tests  (main)
├── UFget(mat_id) ─ mmread ─ coo2csr ...... curl + tar if not cached
├── diag ................................... M = 1./full(diag(Problem.A))
└── for each solver, for each backend:  backend_select(ref | rvv | neon | hwy)
    ├── run_test_cg_ref  → cost_ref
    │   └── cg
    ├── run_test_cg_reduced
    │   ├── cg_p32
    │   ├── cg_fp32
    │   └── cg_s32
    ├── run_test_cg_mpir
    │   └── cg_mpir ─ cg_fp32
    ├── run_test_cg_mpir_bf16
    │   └── cg_mpir_bf16 ─ cg_bf16
    └── run_test_cg_mpir64_bf16
        └── cg_mpir64_bf16 ─ cg_bf16

    every solver ── spmv*, copy*, axpy*, aypx*, dot*, nrm2*, vmul*, to_single/double
                    └── backend.c ── name_ref | name_rvv | name_neon | name_hwy
    every run_test ─ timing (bench.c), errors with the _ref kernels,
                     spmv_bytes, disp_results_cg* or disp_bench
```

---

## Conventions: Octave → C

| Octave | C |
|---|---|
| `[x, stats] = f(in1, in2, ...)` | `f(in1, in2, ..., x, &stats)`: outputs are appended as pointers |
| `stats.iter`, `stats.breakdown`, ... | `cg_stats_t` / `cg_mpir_stats_t` structs with the same field names |
| `single` / `double` data passed to the same `.m` routine | separate C routines: no suffix = FP64, `_fp32` = FP32 |
| `p = double(single(...))` in `cg_p32.m` | `p` is a real `float` array, read and written by the `_p32` kernels |
| `fp32(v) = double(single(v))` in `cg_s32.m` | `float` arrays and scalars; the `_s32` kernels compute in FP64 and round once |
| `[rows, cols, values] = find(A)` (COO, 1-based) | CSR, 0-based: `rows` = row pointer (m+1), `cols`, `values` (nnz) |
| `x = x + alpha*p` | `axpy(m, alpha, p, x)` |
| `p = u + beta*p` | `aypx(m, beta, u, p)` |
| `u = M.*r` | `vmul(m, M, r, u)` |
| `r'*u`, `norm(r)` | `dot(m, r, u)`, `nrm2(m, r)` |
| `single(x)`, `double(x32)` | `to_single(m, x, x32)`, `to_double(m, x32, x)` |

Signatures that differ from a literal translation:

| Octave | C | Why |
|---|---|---|
| `Problem = UFget(mat_id)` | `Problem_t *UFget(int mat_id)`, `UFfree(Problem)` | C needs explicit free |
| `y = spmv(m, rows, cols, values, x)` | `spmv(m, rows, cols, values, x, y)` | output appended |
| `[x, stats] = cg_mpir(..., M, b, x, ...)` | `cg_mpir(..., M, b, x, ..., &stats)` | `x` is in/out (x0 on entry) |
| `c = spmv_bytes(m, n_k, bval_k, bx, by, x_per_nnz)` | `spmv_bytes(m, nb, n_k, bval_k, bx, by, x_per_nnz)` | `nb = numel(n_k)` |
| `disp_results_cg_mpir(..., outer_iter, inner_iter, ...)` | same | `inner_iter` has `outer_iter` entries |
| `A` (Octave sparse) | `const sparse_t *A` | CSR struct `{m, n, nnz, rows, cols, values}` |

---

## Matrix cache (UFget)

`UFget(mat_id)` looks up the id in the SuiteSparse index `ssstats.csv`, where line `id+2` gives `Group,Name,...`. It then reads the Matrix Market file.

```
$UFGET_DIR/                       (default ./UFget; make bench: $(HOME)/UFget_mm)
├── files/ssstats.csv             collection index
└── MM/<Group>/<Name>/<Name>.mtx  e.g. MM/HB/bcsstk13/bcsstk13.mtx
```

* **Downloads.** Missing files are downloaded with curl, trying each source in turn:
  - index: `UFGET_URL` (default sparse.tamu.edu), then the copy in the SuiteSparse GitHub repository;
  - matrices: `UFGET_URL`, then the University of Florida mirror. That mirror is a frozen copy of the collection with the same files, but the newest matrices are missing.

  The fallbacks exist because sparse.tamu.edu has refused downloads (HTTP 403) since October 2026.
* Only `Name/Name.mtx` is extracted from the `.tar.gz`, and the tarball is deleted afterwards.
* The layout is the same as SuiteSparse's `ssget`. The `.mat` files of the Octave `UFget` cannot be read by this code.
* `Problem->A` matches Octave's `Problem.A`: symmetric storage is expanded, duplicates are summed, and explicit zeros are dropped.

---

## Small, deliberate differences from the Octave code

* **Failed cases are skipped.** If `UFget` fails, `All_tests` prints `*** UFget failed, case skipped` and continues. Octave would stop with an error.
* **NaN and Inf print as in Octave** (`NaN`, `Inf`, `-Inf`), so both outputs can be compared with `diff`.
* **The FP32 convergence test is evaluated in double.** The float norms convert to double exactly. Octave may evaluate `tolres*res0` in single, which matters only within one float ulp of the threshold.
* **`-ffp-contract=off`** keeps the C code from fusing `a*b+c` into an FMA, so the reference kernels round as written (and as Octave does). The rvv, neon and hwy kernels use FMA instructions explicitly.
* **`p` in `cg_p32` and all data in `cg_s32` are real `float` arrays.** Octave stores FP32 values in double arrays; the results are the same.
* **The scalar steps of `cg_s32` are written in float.** One division or square root of FP32 values, computed in FP64 and rounded to FP32, gives exactly the FP32 result.
* **`p` in `cg_p16` is a real BF16 (`uint16_t`) array.** Octave stores it in a single array as `bf16_to_single(single_to_bf16(...))`; the numbers are the same.
* **CG-adaptive keeps the three parts of the matrix apart in the vector backends.** Octave adds them into one matrix `S` and computes `S*x`; the vector backends store A1 (FP64), A2 (FP32) and A3 (BF16) as three CSR matrices, so the BF16 and FP32 parts really take 2 and 4 bytes per value, and compute `A1*x + A2*x + A3*x`. The reference kernel computes Octave's `S*x` itself (on the merged FP64 `S`, or merging the parts on the fly when `S` was not built), so `ref` and your original `run_test_cg_adaptive.m`/`spmv_adaptive.m` agree bit for bit. (An earlier version summed part by part in `ref` too and needed modified `.m` files to agree; those files are no longer needed: use your originals.)
* **With `tol_res = 1e-4` the FP64 part of CG-adaptive is empty in practice.** An entry goes to FP64 only if it is larger than 2^24 · f, that is about 168 times the `share` of its row, and an entry cannot exceed `sqrt(n_i)` times `share`; so that needs rows with more than about 28 000 entries.

---

## Octave files

CG-S32-A64 has an Octave version, so every C solver keeps a `.m` counterpart:

* `cg_s32.m`: CG with all data stored in FP32 and arithmetic in FP64, in the style of `cg_p32.m`.
* `run_test_cg_reduced.m`: one new block after CG-FP32 that runs `cg_s32`.
* `octave/cg_bf16.m`, `octave/cg_mpir_bf16.m`, `octave/run_test_cg_mpir_bf16.m` (new): CG-MP-FP32+16. `cg_bf16.m` keeps BF16 data as `uint16` bit patterns (`single_to_bf16`), computes each operation in single and rounds every vector result with `bf16_to_single(single_to_bf16(...))`; `cg_mpir_bf16.m` is `cg_mpir.m` with single data and `cg_bf16` inside. `octave/All_tests.m` is your `All_tests.m` with one more call, `run_test_cg_mpir_bf16(...)`, after `run_test_cg_mpir`; `All_tests_list.m` has it too.
* `octave/cg_fp64_p16.m`, `octave/double_to_bf16.m` (new): CG-FP64-p16, `cg_p32.m` with `p = double(bf16_to_single(double_to_bf16(...)))`; `double_to_bf16(x) = single_to_bf16(single(round_to_bf16(x)))` rounds once. `octave/run_test_cg_reduced.m` runs it right after CG-FP64-p32 (it also has the CG-S32-A64 block; `cg_s32.m` is included).
* `octave/cg_mpir64_bf16.m`, `octave/run_test_cg_mpir64_bf16.m` (new): CG-MP-FP64+16, `cg_mpir.m` with `cg_bf16` as the inner solver; `All_tests.m` and `All_tests_list.m` call it after CG-MP-FP32+16.
* CG-adaptive needs nothing extra: the C reference now matches your original `run_test_cg_adaptive.m` and `spmv_adaptive.m`. If you copied the modified `spmv_adaptive.m` and `run_test_cg_adaptive.m` of an earlier version of this folder, put your originals back.

The `octave/` folder runs the Octave version on the same matrices as `make bench`, without SuiteSparse's UFget (whose downloads from sparse.tamu.edu fail with HTTP 403). Copy the files next to `All_tests.m`:

* `UFread.m`: reads a local `.mtx` file into a UFget-like `Problem` struct, using the same reader as the C `UFread`.
* `UFget_mtx.m`: `Problem = UFget(id)` from the Matrix Market cache of the C version (`$UFGET_DIR`, default `~/UFget_mm`), downloading what is missing from the same sources.
* `UFget.m`: stand-in for SuiteSparse's UFget that calls `UFget_mtx`, so the original `All_tests.m` runs unchanged (`UFGET_DIR=~/UFget_mm octave-cli --eval All_tests`). The current folder comes first in Octave's path, so it is used even if SuiteSparse's UFget is on the path; delete it to use SuiteSparse's again.
* `All_tests_list.m`: `All_tests.m` for a list of matrices: `all` (the 88 SPD problems), `some`, a vector of ids, or a list file with the same format as `MATRICES=@list` (names in `MATRIX_DIR`, `.mtx` files, ids, `all`/`some`, `#` comments, `~` expanded). Parameters and solvers are those of `All_tests.m`, including CG-FP32-p16, CG-adaptive and the new ones (CG-FP64-p16 through `run_test_cg_reduced.m`, CG-MP-FP32+16, CG-MP-FP64+16). Before the result lines of each matrix, a line gives its name, id and size; a matrix that cannot be read is skipped.

```sh
cd <folder of All_tests.m>
MATRIX_LIST=all UFGET_DIR=~/UFget_mm octave-cli --eval All_tests_list                        # the 88
MATRIX_LIST=~/cg_c/matrices.txt MATRIX_DIR=~/SpMV/matrix octave-cli --eval All_tests_list    # a list
# or, in Octave:  All_tests_list('all'),  All_tests_list([35 1440]),
#                 All_tests_list('~/cg_c/matrices.txt', '~/SpMV/matrix')
```

For the solvers they share, the result lines are the same as those of `./build/All_tests @matrices.txt` (Octave mode, without `--backends`).

`compare_octave.py` compares an Octave run with a `make bench` CSV, matrix by matrix and solver by solver: iterations and residual of Octave and of each backend, marked `=` (same as Octave), `~` (iterations within max(2, 5 %)) or `!!` (more different). The ref backend should give `=` everywhere; vectorized backends normally give `~`, because FMA and the order of the sums change the last bits.

```sh
octave-cli --eval All_tests > octave88.txt                  # in the folder of All_tests.m
make bench MATRICES=all BACKENDS="ref avx512" CSV=c88.csv   # in cg_c
python3 compare_octave.py octave88.txt c88.csv --csv comparison.csv
```

---

## Verification

* **Reference backend against Octave.** The reference backend was compared with the original `.m` files on Octave 8.4 (reference BLAS). The test matrices were `HB/bcsstk13` (35), `Oberwolfach/LFAT5` (1440) and synthetic matrices covering every Matrix Market variant and the breakdown paths. Matrices, printed results, iterates and iteration counts agree bit for bit for all seven solvers of that time (CG-adaptive now also with the original `spmv_adaptive.m`, see below). CG-FP32-p16 and CG-adaptive were also compared on two generated 3000×3000 SPD matrices with entries spread over nine orders of magnitude, which fill the FP32, BF16 and dropped parts. Bit-for-bit agreement needs a BLAS that sums dot products in index order, like the reference BLAS (`version -blas` in Octave).
* **NEON backend.** NEON has no gather, so the SpMV loads the `x(cols)` of each strip lane by lane (`vld1q_dup` + `vld1q_lane`); the vector kernels take 4 (FP64) or 8 (FP32) elements per iteration, and the reductions use 4 accumulators. Cross-compiled with `aarch64-linux-gnu-g++` 13.3 (`SIMD = NEON`, Highway 1.3.0) and run under QEMU: `check_kernels` and `probe_kernels` pass for all its kernels (39 since the BF16 ones were added), and `make bench` gives the reference's iteration counts within a few iterations. Highway 1.4.0 and later do not build with GCC versions older than SVE support (they emit `#pragma GCC target("+nosve")`); use 1.0.5 to 1.3.0 there.
* **AVX-512 backend.** Built with g++ 13.3 and run natively on a Sapphire Rapids Xeon (AVX-512 with BF16), both with `SIMD = AVX512_BF16` (native `VCVTNEPS2BF16`) and `SIMD = AVX512` (integer rounding). `check_kernels` and `probe_kernels` pass for all its kernels (44 now); `spmv_adaptive` is checked on splits that fill all four parts. In `make bench` it reaches the reference's iteration counts within a few iterations.
* **BF16 kernels and CG-MP-FP32+16.** `check_kernels` and `probe_kernels` pass for all the kernels of that time (39) with avx512 (`SIMD = AVX512_BF16`, with `VCVTNEPS2BF16` and `VDPBF16PS`, and `SIMD = AVX512`) and avx2, natively on a Sapphire Rapids Xeon; with neon (aarch64 g++ 13.3, QEMU 8.2); and with rvv (riscv64 g++ 13.3, QEMU 8.2 with VLEN = 128, 256 and 512). The reference CG-MP-FP32+16 was compared with `octave/cg_mpir_bf16.m` on Octave 8.4 (reference BLAS): on bcsstk13 (inner breakdown), two Laplacians, a variable-coefficient problem, two generated 3000×3000 matrices and two 27-point FEM-like matrices (64 000 and 125 000 rows), the result lines are identical, and the solution `x` is identical bit for bit (checked on five of them, up to 10 outer and 782 inner iterations). The other backends solve the same problems with iteration counts within a few of ref, except where the inner solve breaks down (bcsstk13, varcoef), where every backend stops at a different point.
* **CG-FP64-p16, CG-MP-FP64+16 and CG-adaptive as in Octave.** `check_kernels` and `probe_kernels` pass for all 44 kernels with avx512 (`SIMD = AVX512_BF16` and `SIMD = AVX512`) and avx2 natively, neon (QEMU) and rvv (QEMU, VLEN = 128, 256 and 512); `check_kernels` also checks that the ref kernel gives the same bits on the merged `S` and on the three parts. Against Octave 8.4 (reference BLAS) with the original `run_test_cg_adaptive.m` and `spmv_adaptive.m`, on bcsstk13, two Laplacians, a variable-coefficient problem, two generated 3000×3000 matrices and two 27-point FEM-like matrices: all result lines of the ten solvers are identical, and the solutions `x` of CG-FP64-p16, CG-adaptive and CG-MP-FP64+16 are identical bit for bit on five of them (the previous reference CG-adaptive differed from the original `.m` files in most entries of `x`, with the same iterations).
* **AVX2 backend.** Built with g++ 13.3 and `SIMD = AVX2` (the binary has no AVX-512 instruction) and with `SIMD = AVX512_BF16` (avx2 next to avx512), and run natively: `check_kernels` and `probe_kernels` pass for all 44 kernels, the Octave-mode output is unchanged, and `make bench` reaches the reference's iteration counts within a few iterations. Under QEMU 8.2 with `-cpu Haswell` (AVX2 only) the build runs without illegal instructions, where an `SIMD = AVX512` build stops with `Illegal instruction`; but QEMU 8.2 computes a wrong result for the sequence gcc emits in the FP32 SpMV (an unmasked `vgatherdps` followed by `vfmadd231ps` with a memory operand), which makes `spmv_fp32` fail there for both avx2 and hwy, so numerical checks of AVX2 code must run on real hardware.
* **Vectorized backends against the reference.** The rvv and hwy backends were cross-compiled and run under QEMU with RVV 1.0 at VLEN = 128, 256 and 512, with 1 and 3 threads, using Highway 1.0.7 and 1.2.0. Two compilers were used: gcc 13.3, and g++ 13.2 (the same version as Bianbu's, with this Makefile and `CC = g++`). `probe_kernels` and `check_kernels` pass everywhere. In `make bench` every backend reaches the reference's iteration counts within a few iterations, with comparable errors.
* **The gcc 13.2 crash reproduced.** Before `RVV_BARRIER()`, the gcc 13.2 build failed under QEMU in exactly the three kernels, and on exactly the instruction words, that `probe_kernels` reported on the BPI-F3.
* **Memory checks.** AddressSanitizer and UndefinedBehaviorSanitizer report nothing. That run used x86, with the hwy backend built for AVX2.
* **Timings** must come from the board: QEMU emulates vector instructions slowly.
