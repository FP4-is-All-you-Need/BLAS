#pragma once
// Product records on the host: one K segment of one product, and the carry multipliers that make
// the last record of a form end with sum_e w_e P_e mod p (product_module.h packs them for the
// kernel). Host-only, so the CPU test (Tests/host_exact_test.cpp) uses the same code.
#include "common.h"
#include "forms.h"
#include "layout.h"
#include <cstdint>
#include <vector>

namespace awe_mxfp6 {

// One record: one K segment of one product.
struct ProductRecord {
    uint16_t *residues;  // residue plane of the form (crt.h)
    int *invalid;        // set when an accumulator is not an exact integer below 2^24
    const void *a, *b;   // operand planes of this segment (layout.h)
    const void *scale_a; // E8M0 scale planes of the AITER argument block
    const void *scale_b;
    unsigned k;          // segment length: 4096 or 8192
    unsigned p;          // modulus
    unsigned weight;     // table weight w_e of the product, reduced mod p
    unsigned multiplier; // carry multiplier m_e (carry_multipliers)
    unsigned accumulate; // 0: first record of the form; 1: add to the carried residue
    bool last_in_form;   // store the residues after this record
};

// Entry e of a form is reduced as r = (acc mod p) m_e with m_e = w_e w_{e+1}^-1 mod p when entry
// e + 1 belongs to the same form and m_e = w_e for the last entry, so the last entry ends with
// sum_e w_e P_e mod p.
inline void carry_multipliers(std::vector<ProductRecord> &records) {
    for (size_t i = 0; i < records.size(); ++i) {
        ProductRecord &x = records[i];
        uint32_t m = x.weight;
        if (!x.last_in_form) {
            require(i + 1 < records.size() && records[i + 1].p == x.p, "carry order");
            const uint32_t inv = inverse_mod(records[i + 1].weight, x.p);
            require(inv != 0, "carry weight invertible mod p");
            m = uint32_t(uint64_t(x.weight) * inv % x.p);
        }
        x.multiplier = m;
    }
}

// Position of a record: its form, product and K segment.
struct RecordSlot {
    unsigned form, product, segment;
};

// The records of a set of forms in kernel order (all records of one form back to back), for
// K = 8192: modulus, weight, segment length, accumulate and last flags and the carry multipliers.
// The engine adds the plane pointers.
inline std::vector<ProductRecord> form_records(Mask M, std::vector<RecordSlot> &slots) {
    std::vector<ProductRecord> records;
    slots.clear();
    for (unsigned fi = 0; fi < form_total; ++fi) {
        if (!((M >> fi) & 1)) {
            continue;
        }
        const auto f = table::host_forms[fi];
        bool first = true;
        for (unsigned pi = f.first; pi < f.first + f.count; ++pi) {
            const unsigned cap = segment_cap(pi), segments = 8192 / cap;
            for (unsigned s = 0; s < segments; ++s) {
                ProductRecord x{};
                x.k = cap;
                x.p = f.p;
                x.weight = table::host_products[pi].weight % f.p;
                x.accumulate = first ? 0u : 1u;
                x.last_in_form = pi + 1 == f.first + f.count && s + 1 == segments;
                records.push_back(x);
                slots.push_back({fi, pi, s});
                first = false;
            }
        }
    }
    carry_multipliers(records);
    return records;
}

} // namespace awe_mxfp6
