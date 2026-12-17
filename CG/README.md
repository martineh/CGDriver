# CG test suite in C: precision variants × kernel backends

This is a C port of the Octave test suite for solving symmetric positive definite (SPD) systems with CG. Every solver runs on three kernel backends: the plain-loop reference, RVV 1.0 intrinsics and Google Highway. One command runs the whole batch and times every solve.

| Label | Matrix | Vectors | Scalars | Arithmetic | C routine | Called from |
|---|---|---|---|---|---|---|
| CG-FP64 | FP64 | FP64 | FP64 | FP64 | `cg` | `run_test_cg_ref` |
| CG-FP64-p32 | FP64 | FP64, **p in FP32** | FP64 | FP64 | `cg_p32` | `run_test_cg_reduced` |
| CG-FP32 | FP32 | FP32 | FP32 | FP32 | `cg_fp32` | `run_test_cg_reduced` |
| CG-S32-A64 | FP32 | FP32 | FP32 | **FP64** | `cg_s32` | `run_test_cg_reduced` |
| CG-MP-FP64+32 | FP64 outer / FP32 inner | | | FP64 / FP32 | `cg_mpir` + `cg_fp32` | `run_test_cg_mpir` |

| Backend | Kernels | Threads |
|---|---|---|
| `ref` | plain loops (`kernels.c`, `spmv.c`), the baseline | 1 |
| `rvv` | RVV 1.0 intrinsics (`kernels_rvv.c`, `spmv_rvv.c`) | 1, like the Ginkgo RVV SpMV |
| `hwy` | Google Highway (`kernels_hwy.cc`, `spmv_hwy.cc`) | OpenMP, `THREADS` in `make.inc` |

Not ported yet: CG-FP32-p16 (`cg_p16`) and the adaptive-precision solver (`cg_adaptive`).

Every `.m` file has a `.c` file with the same name, the same routine names and the same arguments, so each C file can be read next to its Octave counterpart.

---

## Quick start on the Banana Pi

```sh
sudo apt install build-essential curl libhwy-dev    # libhwy-dev: Highway headers
make            # builds ./All_tests and ./check_kernels with ref, rvv and hwy
make check      # checks every rvv and hwy kernel against the reference
make bench      # runs the batch set in make.inc, on screen and into results.csv
```

If Highway is not installed system-wide, set `HWY_CFLAGS = -I/path/to/highway` in `make.inc`. The kernels use static dispatch (the target is fixed by `-march`) and do not need `libhwy`.

---

## make.inc

All settings live in `make.inc`. Any of them can also be given on the command line, e.g. `make bench MATRICES="35 1440" REPS=5`.

| Setting | Default | Meaning |
|---|---|---|
| `CC`, `CXX` | `gcc`, `g++` | compilers |
| `ARCH` | `-march=rv64gcv` | target; `_zvl256b` tells gcc that VLEN ≥ 256 |
| `OPT` | `-O3` | optimization |
| `REF_VECTORIZE` | `no` | `no`: reference kernels stay scalar (`-fno-tree-vectorize`); `yes`: let gcc auto-vectorize them |
| `HWY_CFLAGS`, `HWY_LIBS` | empty | Highway include path / libraries, if not in the default paths |
| `BACKENDS` | `ref rvv hwy` | backends compiled in (ref is always included) |
| `MATRICES` | `all` | `all` (the 88 SPD problems), `some`, or ids |
| `SOLVERS` | all five | `fp64 fp64-p32 fp32 s32-a64 mpir` |
| `REPS` | `3` | repetitions of each solve; the minimum and the median are kept |
| `THREADS` | `1` | `OMP_NUM_THREADS` (only the hwy kernels are multithreaded) |
| `CSV` | `results.csv` | CSV output of `make bench` |
| `UFGET_DIR` | `$(HOME)/UFget_mm` | matrix cache |
| `UFGET_URL` | empty | collection server; empty = sparse.tamu.edu, then the fallbacks |
| `RUN` | empty | command prefix, e.g. QEMU when testing a cross build on x86 |

Keep `THREADS = 1` for a like-for-like comparison: the ref and rvv kernels are single-threaded. With more threads, only hwy speeds up.

---

## Output of make bench

```
Backends (kernels used by each; ref = reference fallback):
  ref  all 26 kernels
  rvv  all 26 kernels
  hwy  all 26 kernels
Repetitions per solve: 3 (minimum time shown)   OMP_NUM_THREADS = 1
==================================================
     Case      35 | HB/bcsstk13  m = 2003, nnz = 83883
     Case      35 |  CG-FP64:       | ref |             79| 8.09e-01| 9.12e-05|    1.00|    141.864 ms|   1.7958 ms/it|
     Case      35 |  CG-FP64:       | rvv |             79| 8.09e-01| 9.92e-05|    1.00|   ...
     Case      35 |  CG-FP64:       | hwy |             80| 8.08e-01| 9.44e-05|    1.00|   ...
     Case      35 |  CG-FP64-p32:   | ref |             77| ...
```

The columns are: iterations (for MPIR: outer and total inner), relative error, relative residual, the `spmv_bytes` cost model, the minimum solve time, and that time per CG iteration. The backends of one solver are on adjacent lines.

`results.csv` has one row per solve:

```
id,matrix,m,nnz,solver,backend,threads,iter,inner_iter,breakdown,relerr,relres,cost_model,t_min_s,t_median_s,reps
```

**What is timed:** only the call to the solver (`cg`, `cg_p32`, `cg_fp32`, `cg_s32`, `cg_mpir`), including the work vectors it allocates and its final residual check. Reading the matrix, building `b`, converting to FP32 and computing the errors are outside. Because each solve is repeated and the minimum is kept, the first-touch cost of new memory does not count.

**Same system for every backend:** `b = A*xact`, the FP32 copies of the data and the error checks always use the reference kernels (`_ref`), so all backends solve exactly the same system and are measured the same way.

`./All_tests` without options behaves as before: reference backend only, and the result lines of the Octave version (so the output can still be compared with Octave using `diff`).

### All_tests options

```
./All_tests [--backends LIST] [--solvers LIST] [--reps N] [--csv FILE] [--list] [all | some | id ...]
```

`--backends ref,rvv,hwy` (or `all`) turns on timing; `--list` shows the backends compiled in and their kernels. `make bench` passes the `make.inc` settings to these options.

---

## The kernels

The solvers call 26 kernels by name: `copy`, `axpy`, `dot`, `spmv`, and so on. `backend.c` sends each call to the active backend. Both vectorized backends implement all 26:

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

`axpy` (`y = y + alpha*x`) is one half of Ginkgo's `step_2`, and `aypx` (`y = x + alpha*y`) is Ginkgo's `step_1`. The solvers keep calling `axpy` twice instead of a fused `step_2`. Both move the same bytes (x, r, p, q read and x, r written), and the solver code still mirrors Octave.

**SpMV.** `spmv`, `spmv_fp32` and `spmv_s32` are the Ginkgo kernels. `spmv_s32` is the mixed one that was commented out in Ginkgo, where it had the same template types (float, float, float) as the FP32 kernel. `spmv_p32` is new, built from those two: FP64 values, with the FP32 `p` gathered and widened (`vfwcvt` / `PromoteTo`).

**Vector kernels** follow `step_1`, `step_2` and `compute_conj_dot`:
- `axpy` and `aypx` use one FMA per element (`vfmacc.vf` / `vfmadd.vf`, `MulAdd`).
- `dot` accumulates into a vector and reduces once at the end.
- `nrm2` is `sqrt(dot(x,x))`, as in Ginkgo. If the sum of squares overflows or underflows, it falls back to the scaled reference `nrm2`.
- The s32 kernels widen FP32 to FP64 (`vfwmacc`, `PromoteTo`), compute in FP64 and round once.

LMUL is 2 for FP64 data, as in your kernels. When FP32 and FP64 data are mixed, the FP32 side uses LMUL = 1 so that both get the same `vl`.

**To add or replace a kernel:** write `name_rvv` / `name_hwy` with the same arguments as `name_ref`. A new kernel also needs one line in the `CG_KERNELS` list in `backend.c`. A backend can set a kernel to `NULL` there to use the reference one.

### Notes from porting and testing

* **Highway before 1.2 rounds FP64→FP32 to odd on RVV.** Its `DemoteTo(float, double)` uses `vfncvt.rod` (round to odd), not round-to-nearest like a C cast. Ubuntu 24.04 ships Highway 1.0.7, which has this; 1.2.0 fixed it. The hwy kernels therefore narrow with `vfncvt.f.f.w` on RVV (`DemoteNearest` in `kernels_hwy.cc`). If your Ginkgo Highway code demotes FP64 to FP32 with Highway < 1.2, it is affected too.
* **gcc 13 crash.** gcc 13 crashes (internal compiler error) at `-O2`/`-O3` with `-fopenmp` when an RVV vector variable is shared into an OpenMP region. Your Ginkgo `step_2_hwy` creates `vtmp = hn::Set(d, tmp)` before `#pragma omp parallel for`. Compiled on its own, that loop crashes gcc 13 with both Highway versions; clang 18 compiles it. The kernels here create such constants inside the region, so gcc 13 builds them.
* **LoadU instead of Load.** On RVV both are the same instruction. On other targets `Load` needs aligned addresses, which row starts and vector chunks are not.
* **The hwy backend is portable.** `ScalableTag<T, 1>` exists only on RVV, so the code uses LMUL = 2 on RVV and LMUL = 1 elsewhere (`kLmul2`). The hwy backend also builds for x86 or Arm, e.g. to run the suite on a laptop.
* **Empty rows** in the Ginkgo RVV SpMV set `y[row] = 0` without calling the lambda. That is right for `y = A*x`. For the advanced SpMV (`y = alpha*A*x + beta*y`) it would drop `beta*y` on empty rows.

---

## Checking the kernels (make check)

`check_kernels` runs every kernel of every backend against the reference:
- vector lengths 0 to 4099, chosen to hit every tail case;
- values of mixed magnitude;
- `nrm2` on vectors whose squares overflow or underflow;
- SpMV on a synthetic matrix with empty, short and 300-entry rows.

`./check_kernels 35 1440` also checks the SpMVs on those SuiteSparse matrices.

Results are compared with a rounding-error bound, because the backends use FMA and sum in a different order. `copy`, `vmul` and the conversions must match exactly. "worst" is the largest error divided by its bound; ≤ 1 passes.

---

## File tree

The directory is flat, like the Octave one. The groups below are logical layers, not subfolders.

```
cg_c/
├── Makefile, make.inc          build and batch settings
├── README.md
├── cg_tests.h                  shared header: types, prototypes, conventions
│
│   ── driver ──────────────────────────────────────────────────────────────
├── All_tests.c                 All_tests.m  (+ --backends/--solvers/--reps/--csv)
├── check_kernels.c             (new)        make check
│
│   ── matrix input ────────────────────────────────────────────────────────
├── UFget.c                     UFget.m      id → Group/Name → Name.mtx, downloads if missing
├── mmread.c                    (new)        Matrix Market reader → CSR + header metadata
├── sparse.c                    (new)        coo2csr, diag, sparse_free, xmalloc
│
│   ── kernels and backends ────────────────────────────────────────────────
├── backend.c                   (new)        dispatch: name() → name_ref / _rvv / _hwy
├── kernels.c                   (new)        ref vector kernels (copy, axpy, aypx, dot, nrm2, vmul, ...)
├── spmv.c                      spmv.m       ref SpMV (spmv, spmv_fp32, spmv_p32, spmv_s32)
├── kernels_rvv.c, spmv_rvv.c   (new)        RVV 1.0 intrinsics
├── kernels_hwy.cc, spmv_hwy.cc (new)        Google Highway + OpenMP
│
│   ── solvers ─────────────────────────────────────────────────────────────
├── check_convergence.c         check_convergence.m
├── cg.c                        cg.m         cg (FP64) and cg_fp32 (FP32)
├── cg_p32.c                    cg_p32.m     FP64, p stored in FP32
├── cg_s32.c                    cg_s32.m     FP32 storage, FP64 arithmetic
├── cg_mpir.c                   cg_mpir.m    FP64 refinement around cg_fp32
│
│   ── test harness ────────────────────────────────────────────────────────
├── bench.c                     (new)        timer, bench result line, CSV row
├── run_test_cg_ref.c           run_test_cg_ref.m
├── run_test_cg_reduced.c       run_test_cg_reduced.m    (p16 block not ported yet)
├── run_test_cg_mpir.c          run_test_cg_mpir.m
├── spmv_bytes.c                spmv_bytes.m
├── disp_results_cg.c           disp_results_cg.m        (+ octave_fmt)
└── disp_results_cg_mpir.c      disp_results_cg_mpir.m
```

## Call tree

```
All_tests  (main)
├── UFget(mat_id) ─ mmread ─ coo2csr ...... curl + tar if not cached
├── diag ................................... M = 1./full(diag(Problem.A))
└── for each solver, for each backend:  backend_select(ref | rvv | hwy)
    ├── run_test_cg_ref  → cost_ref
    │   └── cg
    ├── run_test_cg_reduced
    │   ├── cg_p32
    │   ├── cg_fp32
    │   └── cg_s32
    └── run_test_cg_mpir
        └── cg_mpir ─ cg_fp32

    every solver ── spmv*, copy*, axpy*, aypx*, dot*, nrm2*, vmul*, to_single/double
                    └── backend.c ── name_ref | name_rvv | name_hwy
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
* **`-ffp-contract=off`** keeps the C code from fusing `a*b+c` into an FMA, so the reference kernels round as written (and as Octave does). The rvv and hwy kernels use FMA instructions explicitly.
* **`p` in `cg_p32` and all data in `cg_s32` are real `float` arrays.** Octave stores FP32 values in double arrays; the results are the same.
* **The scalar steps of `cg_s32` are written in float.** One division or square root of FP32 values, computed in FP64 and rounded to FP32, gives exactly the FP32 result.

---

## Octave files

CG-S32-A64 has an Octave version, so every C solver keeps a `.m` counterpart:

* `cg_s32.m`: CG with all data stored in FP32 and arithmetic in FP64, in the style of `cg_p32.m`.
* `run_test_cg_reduced.m`: one new block after CG-FP32 that runs `cg_s32`.

---

## Verification

* **Reference backend against Octave.** The reference backend was compared with the original `.m` files on Octave 8.4 (reference BLAS). The test matrices were `HB/bcsstk13` (35), `Oberwolfach/LFAT5` (1440) and synthetic matrices covering every Matrix Market variant and the breakdown paths. Matrices, printed results, iterates and iteration counts agree bit for bit for all five solvers. Bit-for-bit agreement needs a BLAS that sums dot products in index order, like the reference BLAS (`version -blas` in Octave).
* **Vectorized backends against the reference.** The rvv and hwy backends were cross-compiled with gcc 13 and run under QEMU with RVV 1.0 at VLEN = 128, 256 and 512, with 1 and 3 threads, using Highway 1.0.7 and 1.2.0. `check_kernels` passes everywhere. In `make bench` every backend reaches the reference's iteration counts within a few iterations, with comparable errors.
* **Memory checks.** AddressSanitizer and UndefinedBehaviorSanitizer report nothing. That run used x86, with the hwy backend built for AVX2.
* **Timings** must come from the board: QEMU emulates vector instructions slowly.
