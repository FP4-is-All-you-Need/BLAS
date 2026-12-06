# Third-party code in this directory

## AITER (MIT): `AITER/base/` and the generated `AITER/modular.s` with its two `.bin` files

`AITER/base/modular.s`, `AITER/base/modular_descriptor.bin` and `AITER/base/modular_note.bin` hold
the MXFP6 GEMM kernel `f6gemm_awe_modular_v1` of AWE release v1.1.0, unchanged. It is derived from
the prebuilt code object `gemm_mxfp6_dmabig_grp16.co` (kernel `f6gemm_dmabig_grp16_kernel_func`,
gfx950) shipped in the [AITER repository](https://github.com/ROCm/aiter) at commit
`22c7cb461abd52a7ed1bd87709e53d1c5e46bcc5`. The code object was disassembled instruction by
instruction, re-assembled byte-identically, and then changed as listed below. The kernel-argument
layout follows AITER's `asm_gemm_a6w6.cu` and `gemm_op_a6w6.py`. The two `.bin` files are the kernel
descriptor and the code-object metadata note of the original, with the kernel name, symbol and
argument size updated. Each instruction line up to the start of the epilogue (original PC 0x2df8)
ends with its address in the original code object (`// original PC 0x...`); the epilogue after
that point is AWE's own code.

Changes in `AITER/base/` to the original kernel:

- The BF16 epilogue is replaced by a residue update: each FP32 accumulator is multiplied by a weight
  and added to the stored residue modulo the current modulus, and four 16-bit residues are stored
  with one `buffer_store_dwordx2`.
- The grid swizzle that orders the tiles in groups of 16 tile rows (the "grp16" of the code object
  name) is bypassed (`s_cbranch_scc1 swz_done` at the original PC 0x15d4 became
  `s_branch swz_done`): both K = 4096 and K = 8192 launches use full 256 x 256 tiles and the
  grid's own tile order.
- The residue update reads 56 of the 64 bytes appended to the original 384-byte argument block
  (bytes 384 to 439). Any invalid lane sets the error flag in device memory with one atomic OR.
- Apart from the branch above, every instruction before the start of the epilogue is the original one.

`AITER/modular.s`, `AITER/modular_descriptor.bin` and `AITER/modular_note.bin` are generated from
`AITER/base/` by `AITER/generate.py` and assembled by the build. The generated kernel is
`f6gemm_awe_modular_v3`. Lines derived from an instruction of the AITER code object keep its
`// original PC` comment; their register operands may differ. Changes made by the script:

- The E8M0 scale loads are removed; every MXFP6 instruction receives the constant scale 130, and
  the main loop stages three 48 KiB operand tiles in local data share (LDS).
- The kernel walks an array of 448-byte argument records, one per K segment of a product, in one
  launch. Each workgroup runs all records of one modulus on its 256 × 256 tile and on the three
  tiles 8, 16 and 24 tile rows below (grid 32 × 8), then the next modulus.
- The K loop uses two sets of operand registers: the matrix fused multiply-add instructions (MFMAs)
  of one step read one set while the LDS reads of the next stage fill the other. The MFMAs keep
  AITER's order; their scale and operand registers are changed.
- The last two steps of a record load the first two stages of the next record, which then skips
  loading those two stages.
- The partial residue of a modulus stays in the accumulators from one record to the next. The last
  record of a modulus checks that every accumulator stayed below 2^24 and stores residues in
  [0, p], one byte each when p < 256 and two bytes otherwise.
- The descriptor and note give 144 KiB of LDS, 256 vector registers and 256 accumulator registers.

MIT License text of AITER:

```
Copyright © Advanced Micro Devices, Inc. All rights reserved.

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## HipKittens (MIT)

The encoder's packets of 16 FP6 values in 3 dwords were first designed for the `fp6_dwordx3` kernels
of [HipKittens](https://github.com/HazyResearch/HipKittens) (commit
`9703faea3758f6fd6e47aed671454a437433f637`); their placement in memory follows the AITER layout
above. No HipKittens source is included. Its notice:

```
MIT License

Copyright (c) 2024 HazyResearch

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Everything else in this directory is covered by the repository [LICENSE](../../../../../../LICENSE).
