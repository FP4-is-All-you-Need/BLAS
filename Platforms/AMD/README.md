# AMD Instinct MI350X: FP64 GEMM on MXFP6 Matrix Cores

The MI350X runs MXFP6 at the same rate as MXFP4 ([9.2 PFLOP/s each](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)),
so this engine multiplies FP6 (E2M3) values instead of FP4 ones.

One engine: `HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/` computes C = A B in FP64 (8192³, and 16384³
from 8192³ calls; column-major, alpha = 1, beta = 0) from exact integer products on the MXFP6 (E2M3)
Matrix Cores of gfx950. Each input row of A and column of B is scaled to an integer grid of w bits.
Per call, the engine bounds max |C| from the row and column norms (Cauchy–Schwarz) and picks the
set of moduli with the fewest FP6 products whose product P satisfies P > 2 max |C|, from a table of
26 moduli and 49 FP6 products ([table](HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/table.h)). For each 8192³ product, all products of
the set run in one MXFP6 kernel launch that holds partial residues in registers and writes each modulus once. The
Chinese remainder theorem (CRT) and one rounding to binary64 give the output. The output equals the
correctly rounded dot product of the inputs on the grid.

## Build and run

Requires ROCm 7.2 (hipcc, the ROCm clang assembler, rocBLAS, hipBLASLt) and CMake 3.31.

```sh
cmake -S . -B Build-MI350X -DAWE_BACKEND=MI350X
cmake --build Build-MI350X --parallel 2
Build-MI350X/Bin/awe_mxfp6_host_test                           # CPU: table, sets, carry chain, small exact products
Build-MI350X/Bin/awe_mxfp6_check                               # GPU: every output against an exact reference
Build-MI350X/Bin/awe_mxfp6_bench --kind uniform --seed 20261021  # GPU: timings against rocBLAS and hipBLASLt
```

With CMake 3.21 to 3.30, configure the engine directory on its own instead of the first line:
`cmake -S Platforms/AMD/HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT -B Build-MI350X`. It gives the same
targets and output paths. `-DAWE_MXFP6_GEMMUL8=ON` with `-DAWE_GEMMUL8_INCLUDE_DIR` and
`-DAWE_GEMMUL8_LIBRARY` adds GEMMul8 to the benchmark and the check; `-DAWE_MXFP6_HIPBLASLT=OFF`
builds them without hipBLASLt.

The kernel code object `Build-MI350X/Lib/awe_mxfp6_modular.co` is written from `AITER/base/` by
`Tools/make_product_kernel.py` and assembled by the build
([origin and changes](HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/THIRD_PARTY.md)).
`-DAWE_ENABLE_GPU_TESTS=ON` registers the GPU checks with CTest. From C++, construct
`awe_mxfp6::Engine engine(stream, module_path)` and call `engine.run(a, b, c, lda, ldb, ldc, w)` for
8192³ or `engine.run16384(...)` for 16384³, with the grid width w from 24 to 71
([engine.h](HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/engine.h)). The interface of v1.1.2,
`awe_mxfp6::Dgemm8192` with `plan.run(a, b, c, lda, ldb, ldc)`, is kept in
[plan.h](HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/plan.h) and uses w = 53.

## Measured result

<a href="../../Figures/amd-mi350x-dgemm-times.png"><img src="../../Figures/amd-mi350x-dgemm-times.png" alt="MI350X DGEMM end-to-end times from device-resident FP64 inputs to synchronized FP64 output at 8192 cubed. AWE MXFP6 took 12.14 ms (shift 0.33, encode 1.49, MXFP6 products and residue updates 9.38, CRT and synchronization 0.94 ms). rocBLAS took 18.92 ms. GEMMul8 INT8 took 10.58 ms. ULP errors over all outputs (p95, maximum) were AWE MXFP6 (0, 0), rocBLAS (136, 138,510,644), GEMMul8 INT8 (0, 0)." width="700"></a>

The end-to-end time covers the call from device-resident FP64 inputs to synchronized FP64 output.
The figure shows the median of twelve 1 s windows per method for 8192³, with the methods called in
turn on the same MI350X and inputs. The inputs are uniform values on a 53-bit grid, so the
reference, the exact product of the inputs rounded once to binary64, equals the reference on the
grid; on these inputs AWE has no error.

<details><summary>All timings</summary>

| Method | Median [ms] | Range of the twelve window medians [ms] |
|:---|---:|---:|
| AWE MXFP6 | 12.14 | 12.01–12.20 |
| rocBLAS 5.2.0 DGEMM | 18.92 | 18.82–19.02 |
| hipBLASLt 1.2 DGEMM | 17.04 | 16.93–17.10 |
| GEMMul8 3.5.7 INT8 | 10.58 | 10.51–10.61 |

AWE used 19 moduli and 29 FP6 products on these inputs. hipBLASLt is the fastest of the first eight
algorithms of its heuristic for this shape. The four stages come from the timed call whose
total over the engine's own stream events is the median; CRT + sync is the CRT stage and the rest
of the end-to-end median up to the synchronized return.

16384³ is computed from 8192³ calls: C is split into four 8192 × 8192 blocks and K into two halves,
the two halves are summed on the residues, and the CRT runs once per block. Its outputs matched the
exact product on the grid.

</details>

<details><summary>Conditions and checks</summary>

One MI350X (gfx950), ROCm 7.2.0, rocBLAS 5.2.0, hipBLASLt 1.2 and GEMMul8 3.5.7 (INT8, 15 moduli,
fast mode, built separately). Uniform FP64 inputs k · 2^-52 in [−1, 1) from `awe_mxfp6_bench --kind uniform --seed
20261021`, M = N = K = 8192, α = 1, β = 0, w = 53. The benchmark synchronizes the stream after each
call and times it with stream events. The methods (1 AWE, 2 rocBLAS, 3 hipBLASLt, 4 GEMMul8)
run in the rotations (1 2 3 4), (2 3 4 1), (3 4 1 2), (4 1 2 3), three times, with three warm-up calls before each 1 s window.

The ULP errors of all four methods come from one run of
`awe_mxfp6_check --kinds uniform --seed 20261021 --cases 53 --libraries`: all
67,108,864 outputs of each method are compared with the same reference, computed without engine
code (below). On these inputs it equals the exact product of the inputs rounded once to binary64.
The error is |c − r| in units of the binary64 spacing in the binade of r, rounded up; p95 is its
95th percentile over all 67,108,864 outputs. `awe_mxfp6_check` compares every AWE output with an independent reference: a GPU quantizer
that shares no code with the engine, exact digit products in rocBLAS DGEMM, and a 256-bit sum
rounded once. It passed for these inputs and for normal, wide-exponent ((u − 1/2) e^(4z) and (u − 1/2) e^(6z), u uniform on [0, 1), z standard
normal), edge-case and
zero-padded inputs at w = 34, 53, 68 and 71. `Build-MI350X/Bin/awe_mxfp6_host_test` checks the
modulus table, the sets, the residue carry and small products end to end on the CPU.

</details>

## MXFP6 GEMM kernel

<a href="../../Figures/amd-mi350x-mxfp6-gemm.png"><img src="../../Figures/amd-mi350x-mxfp6-gemm.png" alt="MXFP6 GEMM throughput at 8192 cubed with FP32 accumulation: AITER 22c7cb4 with our epilogue 3.40 PFLOP/s (36.8% of the 9.23 PFLOP/s peak), our own kernel 2.53 (27.4%), Composable Kernel 1439bc4 1.13 (12.3%), hipBLASLt 1.2 1.05 (11.4%)." width="700"></a>

The engine's product kernel is AITER's MXFP6 kernel with our residue epilogue. Its value is the
product stage of the call in the [DGEMM figure](#measured-result): 29 FP6 products of 8192³ in one launch, 2 · 8192³
operations each. Composable Kernel and hipBLASLt multiply one 8192³ MXFP6 product with FP32 output
(the fastest of eight hipBLASLt algorithms); their outputs were checked at 1,024 points per call.
Our own kernel is an MXFP6 GEMM kernel written for this project; it is not in this repository, and
its value was measured on 2026-10-22.

## Limits

> [!WARNING]
> Only M = N = K = 8192 or 16384, FP64, column-major, no transpose, alpha = 1, beta = 0.
> For 8192³, lda, ldb, ldc ≥ 8192; for 16384³, lda, ldb, ldc ≥ 16384.
> The grid width w is 24 to 71 bits; a call with a wider grid throws an exception.

> [!NOTE]
> - The call throws an exception if an input contains NaN or infinity.
> - A value 2^-e times the largest of its row of A or column of B keeps about w - e significant bits.
>   The output is exact for the inputs on the grid, not for the original inputs. Against the exact
>   product of the original inputs rounded once, the ULP errors over all outputs at 8192³ were:
>   standard normal inputs at w = 53, p95 23 and maximum 9.4 · 10⁹; uniform [−1, 1] inputs with full
>   53-bit values at w = 50, p95 55; (u − 1/2) e^(4z) at w = 68, p95 7; (u − 1/2) e^(6z) at w = 71,
>   p95 311 and maximum 8.2 · 10¹⁰. At w = 53 the last two give p95 213,269 and 8.1 · 10⁷.
> - 16384³ is composed of 8192³ calls over the two halves of K.

<details><summary>Details</summary>

- The operand layout, the split of K into segments and the kernel grid are written for the 8192 shape:
  K is 8192 for an 8192³ call and 16384 for a 16384³ call; other shapes are not accepted.
- Each row of A and column of B shares one power-of-two scale.
- The MXFP6 kernel uses four wavefronts per 256 × 256 output tile, three stages in the local data
  share and a fixed E8M0 scale of 130.

</details>
