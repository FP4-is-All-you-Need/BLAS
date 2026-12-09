#pragma once
// Forms and the candidate sets of forms.
//
// A form is one modulus p together with the FP6 products whose weighted sum is x y modulo p
// (table.h, forms 0..25). A set of forms is a bit mask (bit i = form i). Its modulus product P covers a call when P > 2 max |C| over the integer outputs
// C; the engine then reconstructs every output from the residues of the set (crt.h). The host
// picks, per call, the covering candidate set with the fewest products (engine.h).
#include "common.h"
#include "table.h"
#include "wide_integer.h"
#include <cstdint>

namespace awe_mxfp6 {
namespace table = fp6_catalog_table;

static_assert(table::form_count == 26 && table::product_count == 49 && table::max_k == 8192,
              "this engine is written for the 26-modulus table of table.h");

using Big = table::Big;
constexpr unsigned big_words = sizeof(Big) / 4;

constexpr unsigned form_total = table::form_count;
constexpr uint32_t form_p(unsigned i) {
    return table::host_forms[i].p;
}

// ---- Multi-word constants -----------------------------------------------------------------------
template <unsigned N>
constexpr awe_wide::Integer<N> multiply_small(awe_wide::Integer<N> a, uint32_t m) {
    uint64_t carry = 0;
    for (unsigned i = 0; i < N; ++i) {
        const uint64_t v = uint64_t(a.w[i]) * m + carry;
        a.w[i] = uint32_t(v);
        carry = v >> 32;
    }
    return a;
}
template <unsigned N> constexpr uint32_t modulo_small(const awe_wide::Integer<N> &a, uint32_t p) {
    uint64_t r = 0;
    for (int i = int(N) - 1; i >= 0; --i) {
        r = ((r << 32) | a.w[i]) % p;
    }
    return uint32_t(r);
}
template <unsigned N>
constexpr awe_wide::Integer<N> divide_small(const awe_wide::Integer<N> &a, uint32_t p) {
    awe_wide::Integer<N> q{};
    uint64_t r = 0;
    for (int i = int(N) - 1; i >= 0; --i) {
        const uint64_t cur = (r << 32) | a.w[i];
        q.w[i] = uint32_t(cur / p);
        r = cur % p;
    }
    return q;
}

// Width of a stored residue plane: one byte per output for p < 256, else two bytes. The product
// kernel (record byte 444), the CRT and the K-half sum all take the width from here.
constexpr bool one_byte_residue(uint32_t p) {
    return p < 256;
}

// a^-1 mod p, or 0 when a is not invertible.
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

// ---- Sets of forms ------------------------------------------------------------------------------
using Mask = uint32_t;
static_assert(form_total <= 31, "a set is a 32-bit mask");

constexpr unsigned popcount_mask(Mask m) {
    unsigned c = 0;
    for (; m; m &= m - 1) {
        ++c;
    }
    return c;
}
constexpr Big mask_product(Mask m) {
    Big p{};
    p.w[0] = 1;
    for (unsigned i = 0; i < form_total; ++i) {
        if ((m >> i) & 1) {
            p = multiply_small(p, form_p(i));
        }
    }
    return p;
}
constexpr unsigned words_of(const Big &a) {
    for (int i = int(big_words) - 1; i >= 0; --i) {
        if (a.w[i]) {
            return unsigned(i) + 1;
        }
    }
    return 1;
}
constexpr Mask prefix_mask(unsigned f) {
    return f >= 32 ? ~Mask(0) : (Mask(1) << f) - 1;
}

// Candidate sets, in this order:
//   1. the prefixes of the table, forms 0 .. F - 1 for F = 1 .. 26;
//   2. the prefixes F = 21 .. 26 without form 19 (the one-product modulus 13);
//   3. sets_by_cost: the sets with the most bits for 14 .. 47 products that no earlier set reaches
//      (they move 13 ahead of the three-product forms and may drop 121).
constexpr unsigned skip_form = 19;
static_assert(table::host_forms[skip_form].p == 13 && table::host_forms[skip_form].count == 1);

// clang-format off
inline constexpr Mask sets_by_cost[] = {
    0x82fffu,    0x83fffu,    0x86fffu,    0x87fffu,    0x8efffu,    0x8ffffu,    0x9efffu,
    0x9ffffu,    0xbefffu,    0xbffffu,    0xfefffu,    0x1fefffu,   0x3fefffu,   0x7fefffu,
    0xffefffu,   0x1ffefffu,  0x3ffefffu,
};
// clang-format on
constexpr unsigned cost_set_count = sizeof(sets_by_cost) / sizeof(sets_by_cost[0]);
constexpr unsigned prefix_set_count = table::form_count + (table::form_count - skip_form - 1);
constexpr unsigned mask_count = prefix_set_count + cost_set_count;

constexpr Mask mask_at(unsigned i) {
    return i < table::form_count ? prefix_mask(i + 1)
           : i < prefix_set_count
               ? prefix_mask(i - table::form_count + skip_form + 2) & ~(Mask(1) << skip_form)
               : sets_by_cost[i - prefix_set_count];
}

} // namespace awe_mxfp6
