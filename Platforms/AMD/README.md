# AMD Instinct MI350X: FP64 GEMM on MXFP6 Matrix Cores

The MI350X runs MXFP6 at the same rate as MXFP4 ([9.2 PFLOP/s each](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html)),
so this engine multiplies FP6 (E2M3) values instead of FP4 ones.

One engine: `HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/` computes C = A B in FP64 (8192 x 8192 x
8192, column-major, alpha = 1, beta = 0) from exact integer products on the MXFP6 (E2M3) Matrix Cores
of gfx950. Each input row of A and column of B is scaled to a 53-bit integer grid, encoded as residues
modulo 19 moduli (30 FP6 product planes, [table](HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/table_d53_k8192.h)),
multiplied in one MXFP6 kernel launch that holds partial residues in registers and writes each modulus once,
and reconstructed with the Chinese remainder theorem (CRT) and one rounding to binary64. The output equals the correctly rounded
dot product of the quantized inputs.

<a href="../../Figures/amd-mi350x-fp6-moduli.svg"><img src="../../Figures/amd-mi350x-fp6-moduli.png" alt="The 19 moduli of the MI350X engine with their limb weights, planes and FP6 products" width="700"></a>

In the figure, v is an entry of a plane, written as the E2M3 value times 8.

<details><summary>Moduli as sets</summary>

- 1 product: {17, 19, 23, 25, 27, 29, 31, 32, 37, 41, 43, 47, 49}
- 2 products: {121}
- 3 products: {1223, 1231, 1249, 1279, 1283}

</details>

## Build and run

Requires ROCm 7.2 (hipcc, the ROCm clang assembler, rocBLAS; hipBLASLt for the benchmark) and
CMake 3.31.

```sh
cmake -S . -B Build-MI350X -DAWE_BACKEND=MI350X
cmake --build Build-MI350X --parallel 2
ctest --test-dir Build-MI350X --output-on-failure          # CPU test of table, residues, CRT, rounding
Build-MI350X/Bin/awe_mxfp6_check --full                    # GPU: exact samples, accuracy against rocBLAS, inputs not modified
Build-MI350X/Bin/awe_mxfp6_bench --hipblaslt               # GPU: timings against rocBLAS and hipBLASLt
```

With CMake 3.21 to 3.30, configure the engine directory on its own instead of the first line:
`cmake -S Platforms/AMD/HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT -B Build-MI350X`. It gives the same
targets and output paths.

The kernel code object `Build-MI350X/Lib/awe_mxfp6_modular.co` is assembled from
`AITER/modular.s` ([origin and changes](HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/THIRD_PARTY.md)).
`-DAWE_ENABLE_GPU_TESTS=ON` registers the GPU check with CTest. From C++, construct
`awe_mxfp6::Dgemm8192 plan(stream, module_path)` and call `plan.run(a, b, c, lda, ldb, ldc)`
([plan.h](HIP-Inline/GEMM/GFX950_K128/D53_MXFP6_CRT/plan.h)).

## Measured result

<a href="../../Figures/amd-mi350x-dgemm-times.png"><img src="../../Figures/amd-mi350x-dgemm-times.png" alt="MI350X DGEMM end-to-end times from device-resident FP64 inputs to synchronized FP64 output at 8192 cubed. AWE MXFP6 took 14.87 ms (shift 0.27, encode 1.57, MXFP6 products and residue updates 11.73, CRT and synchronization 1.30 ms). rocBLAS took 20.70 ms. GEMMul8 INT8 took 12.18 ms. Sampled ULP errors (p95, maximum) were AWE MXFP6 (0, 0), rocBLAS (151, 214,787), GEMMul8 INT8 (0, 0)." width="700"></a>

The end-to-end time covers the call from device-resident FP64 inputs to synchronized FP64 output.
The figure shows medians for 8192³ with a 2 s gap between timed calls. The same MI350X and inputs
were used for all methods. GEMMul8 was built separately and timed in the same runs as the other libraries.

<details><summary>All timings</summary>

| Gap between timed calls [s] | Libraries in the same run | AWE [ms] | rocBLAS [ms] | GEMMul8 INT8 [ms] |
|:---|:---|---:|---:|---:|
| 2 | AWE, rocBLAS | 14.89 | 20.73 | — |
| 0 | AWE, rocBLAS | 12.69 | 18.92 | — |
| 2 | AWE, rocBLAS, GEMMul8, hipBLASLt | 14.87 | 20.70 | 12.18 |
| 0 | AWE, rocBLAS, GEMMul8, hipBLASLt | 12.85 | 18.90 | 10.47 |

The runs with all four libraries included hipBLASLt FP64 DGEMM. With the 2 s gap it took 19.04 ms. Its sampled p95 was 159 ULP against 151 for rocBLAS, so it is not shown in the figure.

</details>

<details><summary>Conditions and checks</summary>

One MI350X (gfx950), ROCm 7.2.0, rocBLAS 5.2.0, hipBLASLt 1.2 and GEMMul8 commit 5f3fae8
(INT8, 15 moduli, fast mode). Uniform FP64 inputs on a 53-bit grid in [−1, 1), seed 20261021,
M = N = K = 8192, α = 1, β = 0. The measurement driver extends `awe_mxfp6_bench` with a separately
built GEMMul8, an optional gap between calls and the reversed method order. It synchronizes the stream before
and after each call. Each run calls the methods in turn: three warm-up rounds, then eleven timed rounds.
The figure and table use 22 calls per method, 11 from each of the two method orders. The four AWE stages
come from the two middle calls when the AWE end-to-end times are sorted. The last stage includes reconstruction and
host synchronization.

Using the correctly rounded dot products of the original inputs as the reference for 1,024 sampled outputs,
a method passes if both it and rocBLAS have finite maximum errors and its 95th-percentile and maximum
errors in units of the last place (ULP) are each no greater than the corresponding rocBLAS value. The exactness check
compared all 67,108,864 AWE outputs to the correctly rounded dot of the quantized inputs for each of
the uniform, normal and wide-exponent distributions. `awe_mxfp6_check --full` also checks every
uniform output against the quantization and rounding bound.

</details>

## Limits

> [!WARNING]
> Only M = N = K = 8192, FP64, column-major, no transpose, alpha = 1, beta = 0.

> [!NOTE]
> - About 5.7 GB of device memory per `Dgemm8192` object, in addition to A, B and C.
> - The call throws an exception if an input contains NaN or infinity.
> - A value 2^-e times the largest of its row of A or column of B keeps about 53 - e significant bits.
> - Uniform and normal inputs met the sampled ULP criterion. With wide-exponent inputs the
>   1,024 sampled errors against the original dot products had p95 248,975 and maximum 42,995,406 ULP
>   for AWE, versus 70 and 4,166 for rocBLAS. All 67,108,864 AWE outputs still matched the
>   correctly rounded dot products of the quantized inputs.
> - Separate builds with the 29-product table at K = 4096 were timed with no gap between calls. 4096 × 4096 × 4096 took 3.04 ms against 2.44 ms for rocBLAS. 8192 × 8192 × 4096 took 9.95 ms against 9.41 ms for rocBLAS.

<details><summary>Details</summary>

- The operand layout, the split of K into segments and the kernel grid are written for the 8192 shape. The
  modulus set is exact for K <= 8192 at 53 bits.
- The plan allocates 5.67 GB, including 2.55 GB for the residue planes.
- Each row of A and column of B shares one power-of-two scale.
- The MXFP6 kernel uses four wavefronts per 256 × 256 output tile, three stages in the local data share and a fixed E8M0 scale of 130.

</details>
