#pragma once
// FP64 GEMM C = A B on the MXFP6 Matrix Cores of MI350X (gfx950) with a CRT width chosen per call.
//
// One call for M = N = K = 8192 (column-major, alpha = 1, beta = 0) runs on one stream:
//   1. stats (stats.h): per row of A and column of B the shift onto a w-bit integer grid and a
//      Cauchy-Schwarz bound of the row norm. The host reads the two largest bounds, which bound
//      every integer output |C|, and picks the covering set of forms with the fewest products.
//   2. encode (encode.h): residues of every quantized input modulo the forms of the set, written
//      as FP6 product planes.
//   3. products (product_module.h): one launch of the persistent MXFP6 kernel over the records of
//      the set; the residue of a form stays in the accumulators across its products.
//   4. CRT (crt.h): every output from the residues of the set, rounded once to binary64.
// The result is the correctly rounded value of sum_k q'_A q'_B 2^-(shift_A + shift_B), with q' the
// quantized inputs. run16384 composes M = N = K = 16384 from such products. The only Matrix Core
// instructions are the MXFP6 MFMA of the product kernel.
#include "common.h"
#include "crt.h"
#include "encode.h"
#include "forms.h"
#include "layout.h"
#include "product_module.h"
#include "stats.h"
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace awe_mxfp6 {

// The covering set chosen for one 8192 x 8192 output block and the bound it covers.
struct SetChoice {
    unsigned index = 0; // candidate set (mask_at)
    Mask mask = 0;
    unsigned forms = 0, products = 0, records = 0;
    // log2 of the largest row / column norm bound
    double log2_norm_a = 0, log2_norm_b = 0;
    // log2 of 2 max |C|; 0 when a side is all zero
    double need_bits = 0;
    // log2 of the modulus product of the set, rounded down
    double covered_bits = 0;
};

// Milliseconds between stream events of one 8192 call.
struct Timings {
    float stats = 0, encode = 0, products = 0, crt = 0, total = 0;
};

struct Call {
    SetChoice set;
    Timings ms;
};

class Engine {
    static constexpr int n_ = rows;

    // Planes of one product on one side.
    struct Planes {
        uint32_t *data[2]; // per K segment
        uint8_t *scale[2]; // E8M0 scale planes of the argument block (product_module.h)
        unsigned cap, segments;
    };
    // Statistics of A in chunks of 128 K values, for one K.
    struct ChunkStats {
        Memory max, e, ss;
    };

    hipStream_t stream_;
    ProductModule module_;
    int cus_ = 0;
    Memory shifts_a_, shifts_b_, invalid_, bound_, residues_, lut_;
    ChunkStats stats8_, stats16_;
    unsigned long long *host_bound_ = nullptr; // pinned: the two log2 bounds as double bits
    Memory planes_a_, planes_b_;               // plane arenas (layout.h)
    std::vector<std::unique_ptr<Memory>> scale_planes_;
    std::array<Planes, table::product_count> pa_{}, pb_{};
    // Per candidate set: record table, products, records, product time and log2 P.
    std::array<Memory, mask_count> records_;
    std::array<unsigned, mask_count> products_{}, record_count_{};
    std::array<double, mask_count> log2P_{};
    std::array<crt::Kernel, mask_count> crt_ = crt::kernels(std::make_index_sequence<mask_count>{});
    hipEvent_t events_[6]{};
    // run16384: copies of one K half of the A and B blocks, and the residues of the first half.
    Memory half_a_, half_b_, first_half_;

    static ChunkStats chunk_stats(int k) {
        const size_t chunks = size_t(n_) * (k / 128);
        return {Memory(chunks * 8), Memory(chunks * 4), Memory(chunks * 8)};
    }

    uint8_t *new_scale_plane(unsigned cap) {
        scale_planes_.push_back(std::make_unique<Memory>(plane_scale_bytes(cap)));
        return scale_planes_.back()->as<uint8_t>();
    }

    // The two stages after the last real stage of every tile stay zero (the kernel's prefetch
    // reads them); the encoder writes only the real stages. Scale bytes: 130 (2^3) for real
    // stages, 127 (2^0) for the padding.
    void fill_padding(const Planes &x) {
        const size_t stages = x.cap / 128;
        const size_t stage_bytes = 6144 * sizeof(uint32_t);
        for (unsigned s = 0; s < x.segments; ++s) {
            auto *data = reinterpret_cast<uint8_t *>(x.data[s]);
            hip_check(hipMemset2DAsync(data + stages * stage_bytes, (stages + 2) * stage_bytes, 0,
                                       2 * stage_bytes, row_tiles, stream_));
            hip_check(hipMemset2DAsync(x.scale[s], (stages + 2) * 1024, 130, stages * 1024,
                                       row_tiles, stream_));
            hip_check(hipMemset2DAsync(x.scale[s] + stages * 1024, (stages + 2) * 1024, 127,
                                       2 * 1024, row_tiles, stream_));
        }
    }

    void allocate_planes() {
        planes_a_ = Memory(size_t(table::product_count) * product_bytes);
        planes_b_ = Memory(size_t(table::product_count) * product_bytes);
        for (unsigned pi = 0; pi < table::product_count; ++pi) {
            const unsigned cap = segment_cap(pi), segments = unsigned(n_) / cap;
            pa_[pi].cap = pb_[pi].cap = cap;
            pa_[pi].segments = pb_[pi].segments = segments;
            for (unsigned s = 0; s < segments; ++s) {
                const size_t at = pi * product_bytes + s * segment_bytes;
                pa_[pi].data[s] = reinterpret_cast<uint32_t *>(planes_a_.as<uint8_t>() + at);
                pb_[pi].data[s] = reinterpret_cast<uint32_t *>(planes_b_.as<uint8_t>() + at);
                pa_[pi].scale[s] = new_scale_plane(cap);
                pb_[pi].scale[s] = new_scale_plane(cap);
            }
            fill_padding(pa_[pi]);
            fill_padding(pb_[pi]);
        }
        hip_check(hipStreamSynchronize(stream_));
    }

    // One record table per candidate set: the persistent kernel walks its records in order, all
    // records of one form back to back.
    void build_record_tables() {
        const size_t count = size_t(n_) * n_;
        for (unsigned F = 0; F < mask_count; ++F) {
            const Mask M = mask_at(F);
            std::vector<RecordSlot> slots;
            std::vector<ProductRecord> records = form_records(M, slots);
            unsigned products = 0;
            for (size_t i = 0; i < records.size(); ++i) {
                ProductRecord &x = records[i];
                const RecordSlot &at = slots[i];
                x.residues = residues_.as<uint16_t>() + size_t(at.form) * count;
                x.invalid = invalid_.as<int>();
                x.a = pa_[at.product].data[at.segment];
                x.b = pb_[at.product].data[at.segment];
                x.scale_a = pa_[at.product].scale[at.segment];
                x.scale_b = pb_[at.product].scale[at.segment];
                products += at.segment == 0;
            }
            std::vector<ModuleArgs> args;
            for (const ProductRecord &x : records) {
                args.push_back(ProductModule::pack(x));
            }
            args.back().at(440, 1u); // end of the table
            products_[F] = products;
            record_count_[F] = unsigned(args.size());
            // One spare record: the kernel reads the next record's operands.
            records_[F] = Memory((args.size() + 1) * sizeof(ModuleArgs));
            hip_check(hipMemcpy(records_[F].p, args.data(), args.size() * sizeof(ModuleArgs),
                                hipMemcpyHostToDevice));
            // log2 P from the exact product, rounded down by a margin.
            const Big P = mask_product(M);
            double v = 0;
            for (int i = int(big_words) - 1; i >= 0; --i) {
                v = v * 4294967296.0 + double(P.w[i]);
            }
            log2P_[F] = std::log2(v) - 1e-9;
        }
    }

    // w bits of the grid, held as at most 4 digits of 18 bits (|q| < 2^71).
    static void check_width(int w) {
        require(w >= 24 && w <= 71, "w must be 24..71");
    }

    // Stage 1 for the 8192 rows of a (leading dimension lda) and the 8192 columns of b (ldb) over
    // k values of K; the two bounds go to host_bound_.
    void enqueue_stats(const double *a, const double *b, int lda, int ldb, int k,
                       const ChunkStats &cs, int w) {
        hip_check(hipMemsetAsync(invalid_.p, 0, 4, stream_));
        hip_check(hipMemsetAsync(bound_.p, 0, 16, stream_));
        hipLaunchKernelGGL(stats::a_rows_partial, dim3(n_ / 256, k / 128), dim3(256), 0, stream_, a,
                           cs.max.as<uint64_t>(), cs.e.as<int>(), cs.ss.as<double>(),
                           invalid_.as<int>(), n_, k, lda);
        hip_check(hipGetLastError());
        hipLaunchKernelGGL(stats::a_rows_finish, dim3(n_ / 256), dim3(256), 0, stream_,
                           cs.max.as<uint64_t>(), cs.e.as<int>(), cs.ss.as<double>(),
                           shifts_a_.as<int>(), bound_.as<unsigned long long>(), n_, k / 128, w, k);
        hipLaunchKernelGGL(stats::b_columns, dim3(n_), dim3(256), 0, stream_, b,
                           shifts_b_.as<int>(), bound_.as<unsigned long long>() + 1,
                           invalid_.as<int>(), k, ldb, w);
        hip_check(hipGetLastError());
        hip_check(hipMemcpyAsync(host_bound_, bound_.p, 16, hipMemcpyDeviceToHost, stream_));
    }

    // After stage 1 (stream synchronized): the covering set with the fewest products, then the
    // fewest forms.
    SetChoice plan() const {
        SetChoice set;
        std::memcpy(&set.log2_norm_a, &host_bound_[0], 8);
        std::memcpy(&set.log2_norm_b, &host_bound_[1], 8);
        // A side that is all zero has bound 0: every set is exact.
        set.need_bits =
            (host_bound_[0] && host_bound_[1]) ? set.log2_norm_a + set.log2_norm_b + 1.0 : 0.0;
        unsigned F = mask_count;
        for (unsigned s = 0; s < mask_count; ++s) {
            if (!(log2P_[s] > set.need_bits)) {
                continue;
            }
            if (F == mask_count || products_[s] < products_[F] ||
                (products_[s] == products_[F] &&
                 popcount_mask(mask_at(s)) < popcount_mask(mask_at(F)))) {
                F = s;
            }
        }
        if (F == mask_count) {
            throw std::runtime_error("CRT width " + std::to_string(set.need_bits) +
                                     " bits exceeds the table");
        }
        set.index = F;
        set.mask = mask_at(F);
        set.forms = popcount_mask(set.mask);
        set.products = products_[F];
        set.records = record_count_[F];
        set.covered_bits = log2P_[F];
        return set;
    }

    // Stage 2 for both sides; a and b with leading dimensions lda and ldb. Uses the shifts of
    // stage 1. D digits of 18 bits hold the w-bit integers.
    void enqueue_encoders(const double *a, const double *b, int lda, int ldb, Mask mask, int w) {
        const unsigned D = w <= 35 ? 2u : w <= 53 ? 3u : 4u;
        const unsigned last = encode::last_form(mask);
        for (int s = 0; s < 2; ++s) {
            const auto fn = s ? encode::pick<true>(D) : encode::pick<false>(D);
            // Persistent grid: as many 1024-thread blocks as fit on all CUs at once.
            int per_cu = 0;
            hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_cu, reinterpret_cast<const void *>(fn), 1024, 0));
            require(per_cu > 0, "encoder occupancy");
            const unsigned grid = unsigned(per_cu) * unsigned(cus_);
            hipLaunchKernelGGL(fn, dim3(grid), dim3(1024), 0, stream_, s ? b : a,
                               s ? shifts_b_.as<int>() : shifts_a_.as<int>(),
                               (s ? planes_b_ : planes_a_).as<uint32_t>(), s ? ldb : lda,
                               invalid_.as<int>(), lut_.as<uint8_t>(), mask, last);
            hip_check(hipGetLastError());
        }
    }

    // Stage 3.
    void enqueue_products(unsigned F) {
        module_.launch(records_[F].as<ModuleArgs>(), stream_);
    }

    // Stage 4 into the 8192 x 8192 block c (leading dimension ldc).
    void enqueue_crt(unsigned F, double *c, int ldc) {
        const size_t count = size_t(n_) * n_;
        hipLaunchKernelGGL(crt_[F], dim3(unsigned((count / 4 + 255) / 256)), dim3(256), 0, stream_,
                           residues_.as<uint16_t>(), c, shifts_a_.as<int>(), shifts_b_.as<int>(),
                           n_, n_, ldc);
        hip_check(hipGetLastError());
    }

    void check_invalid() const {
        int invalid = 0;
        hip_check(hipMemcpy(&invalid, invalid_.p, 4, hipMemcpyDeviceToHost));
        if (invalid) {
            throw std::runtime_error(
                "nonfinite input, quantization overflow or inexact accumulator (flag " +
                std::to_string(invalid) + ")");
        }
    }

  public:
    Engine(hipStream_t stream, const std::string &module_path)
        : stream_(stream), module_(module_path) {
        hipDeviceProp_t prop{};
        int device = 0;
        hip_check(hipGetDevice(&device));
        hip_check(hipGetDeviceProperties(&prop, device));
        require(std::string(prop.gcnArchName).rfind("gfx950", 0) == 0 && prop.warpSize == 64,
                "gfx950 (wave64) required");
        cus_ = prop.multiProcessorCount;
        const size_t count = size_t(n_) * n_;
        shifts_a_ = Memory(size_t(n_) * 4);
        shifts_b_ = Memory(size_t(n_) * 4);
        invalid_ = Memory(4);
        bound_ = Memory(16);
        stats8_ = chunk_stats(n_);
        residues_ = Memory(size_t(form_total) * count * 2); // plane i belongs to form i
        lut_ = Memory(sizeof(table::host_lut));
        hip_check(
            hipMemcpy(lut_.p, table::host_lut, sizeof(table::host_lut), hipMemcpyHostToDevice));
        hip_check(hipHostMalloc(reinterpret_cast<void **>(&host_bound_), 16));
        allocate_planes();
        build_record_tables();
        for (auto &event : events_) {
            hip_check(hipEventCreate(&event));
        }
    }
    // Waits for queued work before the buffers are freed; a destructor cannot report the status.
    ~Engine() {
        (void)hipStreamSynchronize(stream_);
        for (auto event : events_) {
            if (event) {
                (void)hipEventDestroy(event);
            }
        }
        if (host_bound_) {
            (void)hipHostFree(host_bound_);
        }
    }
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    static constexpr int n() {
        return n_;
    }
    // Shifts of the rows of A and the columns of B of the last 8192 block.
    const int *shifts_a() const {
        return shifts_a_.as<int>();
    }
    const int *shifts_b() const {
        return shifts_b_.as<int>();
    }
    double set_bits(unsigned F) const {
        return log2P_[F];
    }
    unsigned set_products(unsigned F) const {
        return products_[F];
    }
    unsigned set_records(unsigned F) const {
        return record_count_[F];
    }
    unsigned kernel_rounds() const {
        return module_.rounds();
    }

    // C = A B for M = N = K = 8192, column-major, lda, ldb, ldc >= 8192. w: bits of the row and
    // column grid (24..71). All work is enqueued on the construction stream; the call returns
    // after the stream completes.
    Call run(const double *a, const double *b, double *c, int lda, int ldb, int ldc, int w) {
        check_width(w);
        require(a && b && c && lda >= n_ && ldb >= n_ && ldc >= n_,
                "pointers and leading dimensions (>= 8192)");
        Call call;
        hip_check(hipEventRecord(events_[0], stream_));
        enqueue_stats(a, b, lda, ldb, n_, stats8_, w);
        hip_check(hipEventRecord(events_[1], stream_));
        hip_check(hipStreamSynchronize(stream_));
        call.set = plan();

        hip_check(hipEventRecord(events_[2], stream_));
        enqueue_encoders(a, b, lda, ldb, call.set.mask, w);
        hip_check(hipEventRecord(events_[3], stream_));

        enqueue_products(call.set.index);
        hip_check(hipEventRecord(events_[4], stream_));

        enqueue_crt(call.set.index, c, ldc);
        hip_check(hipEventRecord(events_[5], stream_));
        hip_check(hipEventSynchronize(events_[5]));
        check_invalid();
        // stats and the stages on the stream; total includes the host's set choice between them.
        hip_check(hipEventElapsedTime(&call.ms.stats, events_[0], events_[1]));
        hip_check(hipEventElapsedTime(&call.ms.encode, events_[2], events_[3]));
        hip_check(hipEventElapsedTime(&call.ms.products, events_[3], events_[4]));
        hip_check(hipEventElapsedTime(&call.ms.crt, events_[4], events_[5]));
        hip_check(hipEventElapsedTime(&call.ms.total, events_[0], events_[5]));
        return call;
    }

    // C = A B for M = N = K = 16384, column-major, lda, ldb, ldc >= 16384, from eight 8192^3
    // products.
    // Per 8192 x 8192 output block (I, J): the statistics of rows I of A and columns J of B over
    // the full K (shifts and the bound of the K = 16384 sum), the covering set for that bound,
    // then per K half the encoders and the products on copies of the half blocks. The residue
    // planes of the two halves are added modulo p in 32-bit integers and one CRT rounds each
    // output once. Returns the set of each block (blocks 0..3: I = block & 1, J = block >> 1).
    std::array<SetChoice, 4> run16384(const double *a, const double *b, double *c, int lda, int ldb,
                                      int ldc, int w) {
        constexpr int k = 2 * n_;
        check_width(w);
        require(a && b && c && lda >= k && ldb >= k && ldc >= k,
                "pointers and leading dimensions (>= 16384)");
        const size_t count = size_t(n_) * n_;
        if (!half_a_.p) {
            stats16_ = chunk_stats(k);
            half_a_ = Memory(count * 8);
            half_b_ = Memory(count * 8);
            first_half_ = Memory(size_t(form_total) * count * 2);
        }
        std::array<SetChoice, 4> sets{};
        for (int block = 0; block < 4; ++block) {
            const int I = block & 1, J = block >> 1;
            const double *ai = a + size_t(I) * n_;       // rows I of A, all K
            const double *bj = b + size_t(J) * n_ * ldb; // columns J of B, all K
            enqueue_stats(ai, bj, lda, ldb, k, stats16_, w);
            hip_check(hipStreamSynchronize(stream_));
            const SetChoice set = plan();
            require(log2P_[set.index] > set.need_bits, "covering set for the K = 16384 bound");
            sets[block] = set;
            for (int h = 0; h < 2; ++h) {
                hip_check(hipMemcpy2DAsync(half_a_.p, size_t(n_) * 8, ai + size_t(h) * n_ * lda,
                                           size_t(lda) * 8, size_t(n_) * 8, n_,
                                           hipMemcpyDeviceToDevice, stream_));
                hip_check(hipMemcpy2DAsync(half_b_.p, size_t(n_) * 8, bj + size_t(h) * n_,
                                           size_t(ldb) * 8, size_t(n_) * 8, n_,
                                           hipMemcpyDeviceToDevice, stream_));
                enqueue_encoders(half_a_.as<double>(), half_b_.as<double>(), n_, n_, set.mask, w);
                enqueue_products(set.index);
                for (unsigned i = 0; i < form_total; ++i) {
                    if (!((set.mask >> i) & 1)) {
                        continue;
                    }
                    const uint32_t p = form_p(i);
                    const int bytes = one_byte_residue(p) ? 1 : 0;
                    uint16_t *plane = residues_.as<uint16_t>() + size_t(i) * count;
                    uint16_t *kept = first_half_.as<uint16_t>() + size_t(i) * count;
                    if (h == 0) {
                        hip_check(hipMemcpyAsync(kept, plane, count * (bytes ? 1 : 2),
                                                 hipMemcpyDeviceToDevice, stream_));
                    } else {
                        hipLaunchKernelGGL(crt::add_halves, dim3(unsigned((count + 255) / 256)),
                                           dim3(256), 0, stream_, plane, kept, count, p, bytes);
                    }
                }
                hip_check(hipGetLastError());
            }
            enqueue_crt(set.index, c + size_t(I) * n_ + size_t(J) * n_ * ldc, ldc);
            hip_check(hipStreamSynchronize(stream_));
            check_invalid();
        }
        return sets;
    }
};

} // namespace awe_mxfp6
