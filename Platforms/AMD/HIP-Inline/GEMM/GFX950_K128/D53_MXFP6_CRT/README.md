# D53_MXFP6_CRT: FP64 GEMM on gfx950 MXFP6 Matrix Cores

See [the platform page](../../../../README.md) for the result, build and limits. This page maps the files.

| File | Role |
|---|---|
| `engine.h` | `Engine`: allocation, the four stages of a call, their timing with HIP events; `run` (8192³) and `run16384` (16384³) |
| `plan.h` | `Dgemm8192`: the interface of release v1.1.2 (53-bit grid), a thin layer over `Engine` |
| `stats.h` | stage 1: largest magnitude and scaled sum of squares of every row of A and column of B |
| `encode.h` | stage 2: FP64 -> integers on the row or column grid -> residues -> FP6 codes in the product planes |
| `product_module.h` | stage 3: loads the product kernel and packs its 448-byte records, one per product and K segment |
| `crt.h` | stage 4: CRT reconstruction of the chosen forms and one rounding to binary64; sum of residue planes for 16384 |
| `forms.h` | forms, the candidate sets, and the bound that picks a set for a call |
| `records.h` | host only: the product records of a set and the carry multipliers that end each form |
| `table.h` | generated: 26 moduli, 49 FP6 products, FP6 code tables, CRT constants |
| `layout.h` | operand layout of the product kernel, the K segments that keep FP32 accumulation exact, plane offsets |
| `wide_integer.h`, `word_round.h` | multi-word integers and rounding to binary64 |
| `common.h` | device memory, error checks, shared constants |
| `AITER/base/` | the AITER kernel the product kernel is written from ([THIRD_PARTY.md](THIRD_PARTY.md)) |
| `Tools/make_product_kernel.py` | writes the product kernel from `AITER/base/`; the build assembles it |
| `Tests/gpu_check.hip` | GPU: every output against an independent exact reference; with `--libraries`, rocBLAS, hipBLASLt and GEMMul8 scored the same way |
| `Tests/host_exact_test.cpp` | CPU only: table, forms, sets, carry chain and small end-to-end products against the exact quantized dot |
| `Tools/bench.hip`, `Tools/lt_dgemm.h`, `Tools/common.h` | timing against rocBLAS, hipBLASLt and, optionally, GEMMul8; shared host helpers |

One 8192³ call runs, on one stream:

1. Statistics: `stats::a_rows_partial`, `a_rows_finish` (A rows) and `b_columns` (B columns) give
   each row and column its largest magnitude and its sum of squares. The host bounds max |C| by
   Cauchy–Schwarz on the grid of width w and picks the set with the fewest products whose modulus product
   P satisfies P > 2 max |C|.
2. Encode: `encode_planes` (A, then B) puts every value on its row or column grid, reduces it
   modulo the forms of the set (a form is one modulus and its one to three FP6 products), and
   writes the FP6 codes of every product of those forms.
3. Products: one launch of the product kernel runs every product of the set. Each workgroup keeps
   the partial residue of a form in its accumulators across that form's products and stores it
   once, as one byte when p < 256 and two bytes otherwise.
4. CRT: `reconstruct` turns the residues of four outputs at a time into a signed integer
   and rounds it once to binary64.

A 16384³ call (`run16384`) splits C into four 8192 × 8192 blocks and K into two halves. Statistics
and the set use the full K. For each block it runs stages 2 and 3 on both K halves, adds the two
residue planes of every form modulo p (`add_halves`), and runs stage 4 once.
