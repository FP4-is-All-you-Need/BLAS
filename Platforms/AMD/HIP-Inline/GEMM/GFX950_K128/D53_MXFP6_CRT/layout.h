#pragma once
// Operand layout of the AITER MXFP6 GEMM kernel, the K segmentation of each product, the placement
// of all product planes of one side in one allocation, and the order of the product records.
#include "common.h"
#include "table_select.h"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace awe_mxfp6 {
namespace table = fp6_catalog_table;

static_assert(table::form_count == 19 && table::product_count == AWE_MXFP6_TABLE_PRODUCTS &&
                  table::max_bits == 53 && table::max_k == 8192,
              "this engine is written for the 19-modulus tables of table_select.h");

// ---- AITER operand layout -------------------------------------------------------------------
// The kernel reads A and B as 256-row tiles of 128-element K stages. Each stage holds 1024 groups of
// 32 FP6 values (24 bytes) stored as 16 + 8 bytes in two halves. Matrix fused multiply-add uses constant E8M0 scale 130.
// Two zero-filled stages follow the last real stage because the kernel's prefetch reads past K.
// A segment of K columns (cap = 4096 or 8192) of one product is one such operand plane per side.
struct ProductOperands {
    uint32_t *data[2]; // plane data per K segment (at most 2 segments at K = 8192)
    uint32_t cap;      // K columns per segment
    uint32_t segments; // 8192 / cap
};
static_assert(sizeof(ProductOperands) == 24 && offsetof(ProductOperands, cap) == 16,
              "device copy of the table");

constexpr unsigned rows = 8192; // M = N = K = 8192 is the only shape this engine handles
constexpr unsigned row_tiles = rows / 256;

AWE_MXFP6_HD constexpr uint64_t plane_words(unsigned cap) {
    return uint64_t(row_tiles) * (cap / 128 + 2) * 6144;
}
AWE_MXFP6_HD constexpr unsigned group(unsigned row, unsigned k) {
    return ((row % 256) / 16) * 64 + ((k % 128) / 32) * 16 + row % 16;
}
AWE_MXFP6_HD constexpr uint64_t word_index(unsigned row, unsigned k, unsigned w, unsigned cap) {
    const uint64_t base = (uint64_t(row / 256) * (cap / 128 + 2) + k / 128) * 6144;
    const unsigned g = group(row, k), j = 3 * ((k % 32) / 16) + w;
    return j < 4 ? base + g * 4 + j : base + 4096 + g * 2 + j - 4;
}
// ---- Product bounds and K segmentation ------------------------------------------------------
// The FP32 accumulator of the kernel must stay an exact integer. It starts from the carried
// residue of the previous record of the same modulus (|r| < p) and then sums the products of one
// segment, so a product whose largest |code| values are max_a and max_b may sum at most
// (2^24 - 1 - p) / (max_a * max_b) terms per segment.
constexpr unsigned magnitude(unsigned code) {
    if (code >= 64) {
        throw std::invalid_argument("E2M3 code range");
    }
    const unsigned f = code & 7, e = (code >> 3) & 3;
    return e ? (8 + f) << (e - 1) : f;
}

struct ProductBound {
    unsigned max_a = 0, max_b = 0;
    uint64_t terms = 0;
};

constexpr ProductBound product_bound(unsigned pi) {
    if (pi >= table::product_count) {
        throw std::invalid_argument("product index");
    }
    const auto p = table::host_products[pi];
    ProductBound b;
    if (p.bits != 6 || p.p < 2 || p.p > 65535 ||
        uint64_t(p.lut_a) + p.p > sizeof(table::host_lut) ||
        uint64_t(p.lut_b) + p.p > sizeof(table::host_lut)) {
        throw std::invalid_argument("product LUT range");
    }
    for (unsigned r = 0; r < p.p; ++r) {
        const unsigned a = magnitude(table::host_lut[p.lut_a + r]),
                       c = magnitude(table::host_lut[p.lut_b + r]);
        if (a > b.max_a) {
            b.max_a = a;
        }
        if (c > b.max_b) {
            b.max_b = c;
        }
    }
    const uint64_t term = uint64_t(b.max_a) * b.max_b;
    b.terms = term ? ((uint64_t(1) << 24) - 1 - p.p) / term : UINT64_MAX;
    return b;
}

// Largest segment the kernel supports that keeps the accumulator exact; 0 when even 4096 is unsafe.
constexpr unsigned select_cap(uint64_t safe_terms) {
    return safe_terms >= 16384 ? 16384 : safe_terms >= 8192 ? 8192 : safe_terms >= 4096 ? 4096 : 0;
}

// Segment cap of product pi at K = 8192 (each record covers a K segment of 4096 or 8192).
constexpr unsigned segment_cap(unsigned pi) {
    const unsigned cap = select_cap(product_bound(pi).terms);
    if (!cap) {
        throw std::invalid_argument("a product has no exact 4096 segment");
    }
    return cap < 8192 ? cap : 8192;
}

inline std::vector<unsigned> segment_caps() {
    std::vector<unsigned> caps(table::product_count);
    for (unsigned pi = 0; pi < table::product_count; ++pi) {
        caps[pi] = segment_cap(pi);
    }
    return caps;
}

// ---- Planes of one side in one allocation -----------------------------------------------------
// Product pi starts at byte plane_offset(pi); a product with two K segments of 4096 keeps its
// second segment right after the first. The encoder then stores with a compile-time offset per
// product instead of loading a plane pointer.
AWE_MXFP6_HD constexpr uint64_t plane_bytes(unsigned cap) {
    return plane_words(cap) * 4;
}
constexpr uint64_t product_bytes(unsigned pi) {
    return segment_cap(pi) == 8192 ? plane_bytes(8192) : 2 * plane_bytes(4096);
}
constexpr uint64_t plane_offset(unsigned pi) {
    uint64_t offset = 0;
    for (unsigned j = 0; j < pi; ++j) {
        offset += product_bytes(j);
    }
    return offset;
}
inline constexpr uint64_t side_plane_bytes = plane_offset(table::product_count);
static_assert(side_plane_bytes < (uint64_t(1) << 32), "32-bit buffer offsets of the encoder");

// ---- Product records ----------------------------------------------------------------------------
// One record per K segment, in table order: the modulus of form 0, then form 1, and so on. The
// kernel carries the residue of a modulus in its accumulators from one record to the next: a
// record with weight w_e reduces (acc mod p) * m_e, with m_e = w_e / w_{e+1} mod p when record
// e + 1 has the same modulus and m_e = w_e for the last record, so the last record ends with
// sum_e w_e P_e mod p.
struct ProductRecord {
    unsigned form, product, segment; // table indices and K segment of this record
    unsigned p, weight, multiplier;  // modulus, product weight mod p, carry multiplier m_e
    bool first;                      // first record of its modulus (accumulators start at 0)
    bool last_in_form;               // the record stores the residues of its modulus
};

constexpr uint32_t inverse_mod(uint32_t a, uint32_t p) {
    int64_t t = 0, nt = 1, r = p, nr = a % p;
    while (nr) {
        const int64_t q = r / nr, tt = t - q * nt, rr = r - q * nr;
        t = nt;
        nt = tt;
        r = nr;
        nr = rr;
    }
    return r == 1 ? uint32_t(t < 0 ? t + p : t) : 0u;
}

inline std::vector<ProductRecord> product_records() {
    std::vector<ProductRecord> out;
    for (unsigned fi = 0; fi < table::form_count; ++fi) {
        const auto f = table::host_forms[fi];
        for (unsigned pi = f.first; pi < f.first + f.count; ++pi) {
            const unsigned segments = rows / segment_cap(pi);
            for (unsigned s = 0; s < segments; ++s) {
                ProductRecord x{};
                x.form = fi;
                x.product = pi;
                x.segment = s;
                x.p = f.p;
                x.weight = table::host_products[pi].weight % f.p;
                x.first = pi == f.first && s == 0;
                x.last_in_form = pi + 1 == f.first + f.count && s + 1 == segments;
                out.push_back(x);
            }
        }
    }
    for (size_t i = 0; i < out.size(); ++i) {
        auto &x = out[i];
        x.multiplier = x.weight;
        if (!x.last_in_form) {
            const uint32_t next = inverse_mod(out[i + 1].weight, x.p);
            if (!next) {
                throw std::runtime_error("product weight not invertible modulo p");
            }
            x.multiplier = uint32_t(uint64_t(x.weight) * next % x.p);
        }
    }
    return out;
}

} // namespace awe_mxfp6
