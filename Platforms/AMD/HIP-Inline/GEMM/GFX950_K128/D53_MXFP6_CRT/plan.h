#pragma once
// FP64 GEMM C = A B (8192 x 8192 x 8192, column-major, alpha = 1, beta = 0) on MXFP6 Matrix Cores:
//   1. shifts: one power-of-two scale per row of A and per column of B (53-bit integer grid)
//   2. encode: residues of every quantized input modulo the 19 moduli, as FP6 product planes
//   3. products: one MXFP6 launch over 30 products in 4096/8192-element K segments; each tile
//      keeps the partial residue of a modulus in its accumulators until the last segment
//   4. CRT: every output is reconstructed from its 19 residues and rounded once to binary64
// The result equals the exactly rounded dot product of the quantized inputs.
#include "aiter_module.h"
#include "common.h"
#include "crt.h"
#include "encode.h"
#include "layout.h"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace awe_mxfp6 {

struct Timings {
    float shift = 0, encode = 0, products = 0, crt = 0,
          total = 0; // milliseconds between stream events
};

class Dgemm8192 {
    static constexpr int m_ = rows, n_ = rows, k_ = rows, bits_ = table::max_bits;
    hipStream_t stream_;
    Module module_;
    Memory sa_, sb_, invalid_, shift_max_, residues_, lut_, planes_a_, planes_b_, product_args_;
    std::array<ProductOperands, table::product_count> ha_{}, hb_{};
    hipEvent_t events_[5]{};
    int encoder_blocks_ = 0;
    size_t bytes_ = 0;

    static void check_crt_coverage() {
        // The centred CRT result must hold any |C| <= K 2^(2 bits): require 2 K 2^(2 bits) < P.
        table::Big unit;
        unit.w[(2 * bits_) / 32] = uint32_t(1) << (2 * bits_ % 32);
        const table::Big bound = awe_wide::add_multiply(table::Big{}, unit, 2u * unsigned(k_));
        require(awe_wide::compare(table::modulus_product, bound) > 0,
                "modulus product does not cover K");
    }
  public:
    Dgemm8192(hipStream_t stream, const std::string &module_path)
        : stream_(stream), module_(module_path) {
        hipDeviceProp_t prop{};
        int device = 0;
        hip_check(hipGetDevice(&device));
        hip_check(hipGetDeviceProperties(&prop, device));
        require(std::string(prop.gcnArchName).rfind("gfx950", 0) == 0 && prop.warpSize == 64,
                "gfx950 (wave64) required");
        check_crt_coverage();
        for (unsigned pi = 0; pi < table::product_count; ++pi) {
            const auto p = table::host_products[pi];
            require(p.bits == 6 && p.p >= 2 && p.p <= 65535, "product table");
        }
        const size_t count = size_t(m_) * n_;
        sa_ = Memory(size_t(m_) * 4);
        sb_ = Memory(size_t(n_) * 4);
        invalid_ = Memory(4);
        shift_max_ = Memory(size_t(m_) * 8);
        residues_ = Memory(size_t(table::form_count) * count * 2);
        lut_ = Memory(sizeof(table::host_lut));
        hip_check(
            hipMemcpy(lut_.p, table::host_lut, sizeof(table::host_lut), hipMemcpyHostToDevice));
        // All product planes of one side in one allocation (layout.h, plane_offset).
        planes_a_ = Memory(side_plane_bytes);
        planes_b_ = Memory(side_plane_bytes);
        bytes_ = size_t(m_ + n_) * 4 + 4 + size_t(m_) * 8 + size_t(table::form_count) * count * 2 +
                 sizeof(table::host_lut) + 2 * side_plane_bytes;
        for (unsigned pi = 0; pi < table::product_count; ++pi) {
            const unsigned cap = segment_cap(pi), segments = unsigned(k_) / cap;
            ha_[pi].cap = hb_[pi].cap = cap;
            ha_[pi].segments = hb_[pi].segments = segments;
            for (unsigned s = 0; s < segments; ++s) {
                const size_t at = plane_offset(pi) + s * plane_bytes(cap);
                ha_[pi].data[s] = reinterpret_cast<uint32_t *>(planes_a_.as<uint8_t>() + at);
                hb_[pi].data[s] = reinterpret_cast<uint32_t *>(planes_b_.as<uint8_t>() + at);
            }
        }
        for (const auto *side : {&ha_, &hb_}) {
            for (const auto &operand : *side) encode::prepare_prefetch(operand, stream_);
        }
        hip_check(hipStreamSynchronize(stream_));
        // Persistent encoder grid: as many 1024-thread blocks as fit on all CUs at once.
        hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &encoder_blocks_, reinterpret_cast<const void *>(&encode::encode_planes<false>), 1024,
            0));
        require(encoder_blocks_ > 0, "encoder occupancy");
        encoder_blocks_ *= prop.multiProcessorCount;
        std::vector<ModuleArgs> records;
        for (const ProductRecord &r : product_records()) {
            ModuleLaunch x{};
            x.residues = residues_.as<uint16_t>() + size_t(r.form) * count;
            x.invalid = invalid_.as<int>();
            x.a = ha_[r.product].data[r.segment];
            x.b = hb_[r.product].data[r.segment];
            x.k = ha_[r.product].cap;
            x.p = r.p;
            x.multiplier = r.multiplier;
            x.accumulate = r.first ? 0u : 1u;
            records.push_back(Module::pack(x, r.last_in_form));
        }
        records.back().at(440, 1u); // end of the product sequence
        records.emplace_back();     // spare record, read but not run (aiter_module.h)
        const size_t record_bytes = records.size() * sizeof(ModuleArgs);
        product_args_ = Memory(record_bytes);
        hip_check(hipMemcpy(product_args_.p, records.data(), record_bytes, hipMemcpyHostToDevice));
        bytes_ += record_bytes;
        for (auto &event : events_) {
            hip_check(hipEventCreate(&event));
        }
    }
    // Waits for queued work before the buffers are freed; a destructor cannot report the status.
    ~Dgemm8192() {
        (void)hipStreamSynchronize(stream_);
        for (auto event : events_) {
            if (event) {
                (void)hipEventDestroy(event);
            }
        }
    }
    Dgemm8192(const Dgemm8192 &) = delete;
    Dgemm8192 &operator=(const Dgemm8192 &) = delete;

    static constexpr int m() {
        return m_;
    }
    static constexpr int n() {
        return n_;
    }
    static constexpr int k() {
        return k_;
    }
    size_t device_bytes() const {
        return bytes_;
    }
    unsigned launches() const {
        return 1;
    }
    // Residue planes of the last call, one per form, laid out as in crt.h (load_residue).
    const uint16_t *residues() const {
        return residues_.as<uint16_t>();
    }

    // All work is enqueued on the construction stream; the call returns after the stream completes.
    Timings run(const double *a, const double *b, double *c, int lda, int ldb, int ldc) {
        require(a && b && c && lda >= m_ && ldb >= k_ && ldc >= m_,
                "pointers and leading dimensions");
        const size_t count = size_t(m_) * n_;
        hip_check(hipEventRecord(events_[0], stream_));
        hip_check(hipMemsetAsync(invalid_.p, 0, 4, stream_));
        hip_check(hipMemsetAsync(shift_max_.p, 0, size_t(m_) * 8, stream_));
        hipLaunchKernelGGL(crt::shifts_a_partial, dim3((m_ + 255) / 256, (k_ + 127) / 128),
                           dim3(256), 0, stream_, a, shift_max_.as<unsigned long long>(),
                           invalid_.as<int>(), m_, k_, lda, 128);
        hip_check(hipGetLastError());
        hipLaunchKernelGGL(crt::shifts_finish, dim3((m_ + 255) / 256), dim3(256), 0, stream_,
                           shift_max_.as<unsigned long long>(), sa_.as<int>(), m_, bits_);
        hip_check(hipGetLastError());
        hipLaunchKernelGGL(crt::shifts_b, dim3(n_), dim3(256), 0, stream_, b, sb_.as<int>(),
                           invalid_.as<int>(), n_, k_, ldb, bits_);
        hip_check(hipGetLastError());
        hip_check(hipEventRecord(events_[1], stream_));

        hipLaunchKernelGGL(encode::encode_planes<false>, dim3(encoder_blocks_), dim3(1024), 0,
                           stream_, a, sa_.as<int>(), planes_a_.as<uint32_t>(), lda,
                           invalid_.as<int>(), lut_.as<uint8_t>());
        hip_check(hipGetLastError());
        hipLaunchKernelGGL(encode::encode_planes<true>, dim3(encoder_blocks_), dim3(1024), 0,
                           stream_, b, sb_.as<int>(), planes_b_.as<uint32_t>(), ldb,
                           invalid_.as<int>(), lut_.as<uint8_t>());
        hip_check(hipGetLastError());
        hip_check(hipEventRecord(events_[2], stream_));

        module_.launch(product_args_.as<ModuleArgs>(), stream_);
        hip_check(hipEventRecord(events_[3], stream_));

        hipLaunchKernelGGL(crt::reconstruct_kernel, dim3((count + 255) / 256), dim3(256), 0,
                           stream_, residues_.as<uint16_t>(), c, sa_.as<int>(), sb_.as<int>(), m_,
                           n_, ldc);
        hip_check(hipGetLastError());
        hip_check(hipEventRecord(events_[4], stream_));
        hip_check(hipEventSynchronize(events_[4]));
        int invalid = 0;
        hip_check(hipMemcpy(&invalid, invalid_.p, 4, hipMemcpyDeviceToHost));
        if (invalid) {
            throw std::runtime_error(
                "nonfinite input, quantization overflow or inexact accumulator (flag " +
                std::to_string(invalid) + ")");
        }
        Timings t;
        hip_check(hipEventElapsedTime(&t.shift, events_[0], events_[1]));
        hip_check(hipEventElapsedTime(&t.encode, events_[1], events_[2]));
        hip_check(hipEventElapsedTime(&t.products, events_[2], events_[3]));
        hip_check(hipEventElapsedTime(&t.crt, events_[3], events_[4]));
        hip_check(hipEventElapsedTime(&t.total, events_[0], events_[4]));
        return t;
    }
};

} // namespace awe_mxfp6
