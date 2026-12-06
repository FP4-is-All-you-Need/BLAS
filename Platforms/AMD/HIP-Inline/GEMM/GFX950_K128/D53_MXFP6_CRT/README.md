# D53_MXFP6_CRT: FP64 GEMM (8192³) on gfx950 MXFP6 Matrix Cores

See [the platform page](../../../../README.md) for the result, build and limits. This page maps the files.

| File | Role |
|---|---|
| `plan.h` | `Dgemm8192`: allocation, the four steps of a call and their timing with HIP events |
| `crt.h` | power-of-two scaling of rows and columns; residue plane layout; CRT reconstruction as one weighted sum and the final rounding |
| `encode.h` | encoder kernel: FP64 -> residues modulo 19 moduli -> FP6 product planes in the kernel layout |
| `quantize.h` | x 2^shift rounded to the nearest integer (ties to even) as a 96-bit integer and as base-2^18 digits; residue modulo p with 32-bit arithmetic |
| `layout.h` | AITER operand layout, the longest K segment that keeps the FP32 accumulator exact, plane offsets, product records and multipliers that carry the residue from one segment to the next |
| `aiter_module.h` | loads the code object and packs a device array of 448-byte argument records, one per K segment |
| `table_d53_k8192.h` | generated: moduli, product weights, FP6 code tables, CRT constants |
| `table_d53_k4096.h`, `table_select.h` | generated 29-product table, used when K <= 4096; the choice of table by K |
| `wide_integer.h`, `word_round.h` | multi-word integers and rounding to binary64 |
| `AITER/` | kernel assembly and metadata; `generate.py` writes them from `base/` ([THIRD_PARTY.md](THIRD_PARTY.md)) |
| `Tests/host_exact_test.cpp` | The CPU test checks table bounds, all outputs of small matrix products, and whether each form (the weighted FP6 products for one modulus `p`) sums to `r × s` modulo `p` for every pair of residues `r` and `s`. |
| `Tests/gpu_check.hip` | GPU: sampled exact outputs, accuracy criterion against rocBLAS, full-output bound |
| `Tools/bench.hip`, `Tools/common.h` | timing against rocBLAS and hipBLASLt; shared host helpers |

One call runs, on one stream:

1. `shifts_a_partial` + `shifts_finish` (A rows) and `shifts_b` (B columns): shift = 52 - exponent of the
   largest magnitude of the row or column.
2. `encode_planes<false>` (A) and `encode_planes<true>` (B): each wave encodes
   16 rows or columns by 16 K elements at a time and writes all 30 product planes.
3. One launch of `f6gemm_awe_modular_v3`: each workgroup runs its four 256 × 256 output tiles one
   after another; for each tile it holds the partial residue of a modulus in its accumulators and
   stores it once per modulus.
4. `reconstruct_kernel`: 19 residues -> signed residue -> binary64 times 2^-(shift_A + shift_B).

Each K segment must accumulate exact FP32 integers. Of the 30 products, 29 span K = 8192 and the
second product of modulus 121 uses two segments of 4096. `layout.h` derives these bounds from the
code tables. The kernel flags any noninteger accumulator or magnitude of 2²⁴ or greater.
