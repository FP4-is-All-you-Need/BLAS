#pragma once
// Operand layout of the product kernel, the K segments of each product and the placement of the
// FP6 product planes.
//
// The kernel reads A and B as 256-row tiles of 128-element K stages. A stage holds 1024 groups of
// 32 FP6 values (24 bytes), stored as 16 + 8 bytes in two halves. Two zero stages follow the last
// real stage of a tile because the kernel's prefetch reads past K. One K segment of one product
// (cap = 4096 or 8192 values) is one such plane per side.
#include "common.h"
#include "forms.h"
#include <cstdint>

namespace awe_mxfp6 {

constexpr unsigned rows = 8192; // M = N = K of one product call (engine.h composes 16384 from it)
constexpr unsigned row_tiles = rows / 256;

AWE_MXFP6_HD constexpr uint64_t plane_words(unsigned cap) {
    return uint64_t(row_tiles) * (cap / 128 + 2) * 6144;
}
// E8M0 scale bytes of a plane in the AITER argument block (one per group of 32 values).
AWE_MXFP6_HD constexpr uint64_t plane_scale_bytes(unsigned cap) {
    return uint64_t(row_tiles) * (cap / 128 + 2) * 1024;
}
AWE_MXFP6_HD constexpr unsigned group(unsigned row, unsigned k) {
    return ((row % 256) / 16) * 64 + ((k % 128) / 32) * 16 + row % 16;
}
// Word w (0..2) of the 16-value packet at (row, k) in a plane of K segment cap.
AWE_MXFP6_HD constexpr uint64_t word_index(unsigned row, unsigned k, unsigned w, unsigned cap) {
    const uint64_t base = (uint64_t(row / 256) * (cap / 128 + 2) + k / 128) * 6144;
    const unsigned g = group(row, k), j = 3 * ((k % 32) / 16) + w;
    return j < 4 ? base + g * 4 + j : base + 4096 + g * 2 + j - 4;
}

// ---- K segments ---------------------------------------------------------------------------------
// The FP32 accumulator of the kernel must stay an exact integer, so a product whose largest |FP6
// value| (times 8) are max_a and max_b sums at most (2^24 - 1) / (max_a max_b) terms per segment.
// A product runs as one segment of 8192 when that allows 8192 terms, else as two of 4096.
constexpr unsigned magnitude(unsigned code) {
    const unsigned f = code & 7, e = (code >> 3) & 3;
    return e ? (8 + f) << (e - 1) : f;
}
constexpr uint64_t exact_terms(unsigned pi) {
    const auto p = table::host_products[pi];
    unsigned max_a = 0, max_b = 0;
    for (unsigned r = 0; r < p.p; ++r) {
        const unsigned a = magnitude(table::host_lut[p.lut_a + r]),
                       b = magnitude(table::host_lut[p.lut_b + r]);
        max_a = a > max_a ? a : max_a;
        max_b = b > max_b ? b : max_b;
    }
    const uint64_t term = uint64_t(max_a) * max_b;
    return term ? ((uint64_t(1) << 24) - 1) / term : UINT64_MAX;
}
constexpr unsigned segment_cap(unsigned pi) {
    return exact_terms(pi) >= 8192 ? 8192u : 4096u;
}
constexpr bool products_fit() {
    for (unsigned pi = 0; pi < table::product_count; ++pi) {
        const auto p = table::host_products[pi];
        if (p.bits != 6 || p.p < 2 || p.p > 4096 || p.lut_a + p.p > sizeof(table::host_lut) ||
            p.lut_b + p.p > sizeof(table::host_lut) || exact_terms(pi) < 4096) {
            return false;
        }
        for (unsigned r = 0; r < p.p; ++r) {
            if (table::host_lut[p.lut_a + r] >= 64 || table::host_lut[p.lut_b + r] >= 64) {
                return false;
            }
        }
    }
    return true;
}
static_assert(products_fit(), "every product needs FP6 codes in range and an exact 4096 segment");

// Bit pi is set when product pi runs as one segment of 8192.
constexpr uint64_t make_cap8() {
    uint64_t out = 0;
    for (unsigned pi = 0; pi < table::product_count; ++pi) {
        if (segment_cap(pi) == 8192) {
            out |= uint64_t(1) << pi;
        }
    }
    return out;
}
inline constexpr uint64_t cap8 = make_cap8();
static_assert(table::product_count <= 64);

// ---- Plane arena --------------------------------------------------------------------------------
// The planes of one side live in one allocation: product pi at byte pi * product_bytes, its second
// segment (cap 4096) at + segment_bytes. The encoder then stores with a scalar offset known at
// compile time (pi * product_bytes plus the segment) and one vector offset per tile, without a
// table of plane pointers.
constexpr uint64_t segment_bytes = plane_words(4096) * 4, product_bytes = 2 * segment_bytes;
static_assert(plane_words(8192) * 4 <= product_bytes &&
              product_bytes * table::product_count < (uint64_t(1) << 32));

} // namespace awe_mxfp6
