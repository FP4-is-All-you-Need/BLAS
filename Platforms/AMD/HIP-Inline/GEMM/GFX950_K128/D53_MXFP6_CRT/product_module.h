#pragma once
// Products (stage 3): loader of the persistent MXFP6 product kernel and its 448-byte records.
//
// The kernel (f6gemm_awe_modular_v1, written by Tools/make_product_kernel.py from the AITER kernel
// in AITER/base) runs once per call and walks a table of records, one per K segment of each
// product of the chosen set. A workgroup owns a 256 x 256 output tile. For each form it runs all
// records of that form on its tile, keeping the partial residue in the FP32 accumulators, and
// stores the residues after the last record; it does so for 4 tiles of a column (rounds) before the
// next form. Each record also names the operands of the next one, so the kernel loads the first
// stages of the next record during the last steps of the current one.
//
// Record epilogue (byte offsets in the record): y = acc - rint(acc / p) p, z = y m with the
// multiplier m (404). Within a form the residue returns to the accumulator; the last record of the
// form (428) stores z mod p in [0, p], one byte per output for p < 256 (444) and two bytes
// otherwise. With the multipliers of carry_multipliers the last record ends with
// sum_e w_e P_e mod p, w_e the table weight of product e.
#include "common.h"
#include "forms.h"
#include "layout.h"
#include "records.h"
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace awe_mxfp6 {

struct alignas(16) ModuleArgs {
    std::array<uint8_t, 448> bytes{};
    template <class T> void at(size_t offset, T value) {
        if (offset + sizeof(T) > bytes.size()) {
            throw std::logic_error("kernel argument block overflow");
        }
        std::memcpy(bytes.data() + offset, &value, sizeof(T));
    }
    // AITER's original arguments live at 16-byte slots.
    template <class T> void slot(size_t index, T value) {
        at(index * 16, value);
    }
};
static_assert(sizeof(ModuleArgs) == 448);

class ProductModule {
    hipModule_t module_{};
    hipFunction_t function_{};
    unsigned rounds_ = 1;

    unsigned read_global(const char *name) const {
        hipDeviceptr_t p = nullptr;
        size_t size = 0;
        hip_check(hipModuleGetGlobal(&p, &size, module_, name));
        require(size == sizeof(unsigned), "kernel constant size");
        unsigned value = 0;
        hip_check(hipMemcpyDtoH(&value, p, sizeof(unsigned)));
        return value;
    }

  public:
    static constexpr const char *symbol = "f6gemm_awe_modular_v1";

    explicit ProductModule(const std::string &path) {
        hip_check(hipModuleLoad(&module_, path.c_str()));
        try {
            hip_check(hipModuleGetFunction(&function_, module_, symbol));
            // The grid follows the kernel's tile order; the kernel must honour record byte 444
            // (one_byte_residue), as the CRT reads planes of that width.
            rounds_ = read_global("awe_rounds");
            require(rounds_ >= 1 && row_tiles % rounds_ == 0, "kernel rounds");
            require(read_global("awe_bytes") == 1, "kernel must store one-byte residues");
        } catch (...) {
            (void)hipModuleUnload(module_);
            throw;
        }
    }
    ~ProductModule() {
        if (module_) {
            (void)hipModuleUnload(module_); // a destructor cannot report the status
        }
    }
    ProductModule(const ProductModule &) = delete;
    ProductModule &operator=(const ProductModule &) = delete;

    unsigned rounds() const {
        return rounds_;
    }

    static ModuleArgs pack(const ProductRecord &x) {
        require(x.k == 4096 || x.k == 8192, "segment K must be 4096 or 8192");
        // The FP32 epilogue is exact while |y m| < 0.66 p^2 stays below 2^24.
        require(x.p >= 2 && x.p <= 2000 && x.weight < x.p && x.multiplier < x.p &&
                    x.accumulate <= 1,
                "product record arguments");
        ModuleArgs args;
        // AITER's argument block: output pointer, A, B, alpha, N as the output stride, M, N, K,
        // the scale planes and K / 32 scale groups per row. The epilogue stores through byte 384,
        // but the main loop still loads slot 0, so it holds the residue plane too. The generated
        // kernel uses the constant scale 130 and does not read the scale planes or bytes 412 and
        // 432.
        args.slot(0, x.residues);
        args.slot(2, x.a);
        args.slot(3, x.b);
        args.slot(4, 1.0f);
        args.slot(6, rows);
        args.slot(14, rows);
        args.slot(15, rows);
        args.slot(16, x.k);
        args.slot(17, x.scale_a);
        args.slot(18, x.scale_b);
        args.slot(19, x.k / 32);
        args.slot(21, x.k / 32);
        // Record tail (offsets fixed by Tools/make_product_kernel.py).
        args.at(384, x.residues);
        args.at(392, x.invalid);
        args.at(400, -float(x.p));
        args.at(404, float(x.multiplier));
        args.at(408, 1.0f / float(x.p));
        args.at(412, ((1u << 24) + x.p - 1) / x.p * x.p);
        args.at(416, x.accumulate);
        args.at(420, rows);        // residue stride
        args.at(424, 16777216.0f); // |acc| must stay below 2^24 to be an exact integer
        args.at(428, unsigned(x.last_in_form));
        args.at(432, unsigned((uint64_t(x.weight) << 32) / x.p));
        args.at(436, 0u);
        args.at(440, 0u);                              // 1 in the last record of the table
        args.at(444, unsigned(one_byte_residue(x.p))); // residue width
        return args;
    }

    // table: the records followed by one spare record (the kernel reads the next record's
    // operands before it knows that the current record is the last).
    void launch(const ModuleArgs *table, hipStream_t stream) const {
        ModuleArgs args{};
        args.at(0, table);
        size_t size = sizeof(args);
        void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args.bytes.data(),
                          HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        // rounds tile rows per workgroup: a grid of 32 x 32 / rounds workgroups.
        hip_check(hipModuleLaunchKernel(function_, row_tiles, row_tiles / rounds_, 1, 256, 1, 1, 0,
                                        stream, nullptr, config));
    }
};

} // namespace awe_mxfp6
