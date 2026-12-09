// CPU test of the integer arithmetic behind the engine, without a GPU or ROCm headers:
//   1. the table: E2M3 codes, form layout and segment caps;
//   2. the plane identity of every form: sum_j w_j a_j(r) b_j(s) = r s (mod p) for all residues;
//   3. the candidate sets: pairwise coprime moduli, the table's prefixes and inverses, distinct
//      sets inside the table;
//   4. the residue update of the product kernel (Tools/make_product_kernel.py, epilogue) with the
//      engine's records and carry multipliers (records.h), for random segment sums;
//   5. small shapes end to end on the host: w-bit row and column grid -> residues -> FP6 codes ->
//      integer products per segment -> residue update -> CRT of a covering set -> binary64
//      (word_round.h), compared bit for bit with the exact dot of the quantized inputs rounded once.
// The device kernels are checked against an independent reference by Tests/gpu_check.hip.
#include "../forms.h"
#include "../layout.h"
#include "../records.h"
#include "../word_round.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

using namespace awe_mxfp6;
using Wide = awe_wide::Integer<8>;

static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

// E2M3 code -> signed integer value (the E2M3 value times 8).
static int decode(unsigned code) {
    const int v = int(magnitude(code & 63u));
    return code & 32u ? -v : v;
}

static void test_table() {
    for (unsigned char code : table::host_lut) {
        check(code <= 63, "LUT entries are E2M3 codes");
    }
    unsigned expected_first = 0, segments = 0;
    for (unsigned fi = 0; fi < table::form_count; ++fi) {
        const auto f = table::host_forms[fi];
        check(f.first == expected_first && f.count >= 1 && f.count <= 3, "form layout");
        expected_first += f.count;
    }
    check(expected_first == table::product_count, "forms cover the products");
    for (unsigned pi = 0; pi < table::product_count; ++pi) {
        const unsigned cap = segment_cap(pi);
        check(cap == 4096 || cap == 8192, "segment cap 4096 or 8192");
        // Largest |a b| of the product times the terms of one segment stays below 2^24 (FP32 exact
        // integers) together with a carried residue below p.
        const auto pr = table::host_products[pi];
        unsigned ma = 0, mb = 0;
        for (unsigned r = 0; r < pr.p; ++r) {
            ma = std::max(ma, magnitude(table::host_lut[pr.lut_a + r]));
            mb = std::max(mb, magnitude(table::host_lut[pr.lut_b + r]));
        }
        check(uint64_t(ma) * mb * cap + pr.p < (uint64_t(1) << 24), "segment sum below 2^24");
        segments += 8192 / cap;
    }
    check(segments >= table::product_count, "segments at K = 8192");
}

static void test_plane_identity() {
    for (unsigned fi = 0; fi < table::form_count; ++fi) {
        const auto f = table::host_forms[fi];
        bool ok = true;
        for (unsigned r = 0; r < f.p && ok; ++r) {
            for (unsigned s = 0; s < f.p && ok; ++s) {
                int64_t sum = 0;
                for (unsigned j = 0; j < f.count; ++j) {
                    const auto p = table::host_products[f.first + j];
                    sum += int64_t(p.weight) * decode(table::host_lut[p.lut_a + r]) *
                           decode(table::host_lut[p.lut_b + s]);
                }
                sum %= int64_t(f.p);
                if (sum < 0) {
                    sum += f.p;
                }
                ok = sum == int64_t(uint64_t(r) * s % f.p);
            }
        }
        check(ok, "plane identity of a form");
    }
}

static uint64_t gcd(uint64_t a, uint64_t b) {
    while (b) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static void test_sets() {
    Big prefix{};
    prefix.w[0] = 1;
    for (unsigned fi = 0; fi < table::form_count; ++fi) {
        const auto f = table::host_forms[fi];
        for (unsigned fj = fi + 1; fj < table::form_count; ++fj) {
            check(gcd(f.p, table::host_forms[fj].p) == 1, "moduli pairwise coprime");
        }
        check(awe_wide::compare(prefix, f.prefix) == 0, "prefix = product of the earlier moduli");
        check(uint64_t(awe_wide::remainder(prefix, f.p)) * f.inverse % f.p == 1,
              "inverse of the prefix modulo p");
        prefix = multiply_small(prefix, f.p);
    }
    check(awe_wide::compare(prefix, table::modulus_product) == 0, "modulus product of the table");
    std::set<Mask> seen;
    for (unsigned F = 0; F < mask_count; ++F) {
        const Mask M = mask_at(F);
        check(M != 0 && (M >> table::form_count) == 0, "candidate set inside the table");
        check(seen.insert(M).second, "candidate sets distinct");
    }
}

// The product kernel's residue update in FP32: y = acc - rint(acc / p) p, z = y m; not last:
// z - rint(z / p) p returns to the accumulator; last: z - floor(z / p) p in [0, p] is stored.
static float kernel_reduce(float acc, unsigned p, unsigned m, bool last) {
    const float neg_p = -float(p), inv = 1.0f / float(p);
    const float y = std::fma(std::nearbyint(inv * acc), neg_p, acc);
    const float z = float(m) * y;
    const float t = inv * z;
    return std::fma(last ? std::floor(t) : std::nearbyint(t), neg_p, z);
}

// Every carry chain of a form ends with sum_e w_e P_e mod p, for random segment sums P_e.
static void test_carry_chain() {
    std::vector<RecordSlot> slots;
    const auto records = form_records(prefix_mask(table::form_count), slots);
    std::mt19937_64 rng(11);
    for (int trial = 0; trial < 2000; ++trial) {
        float acc = 0;
        int64_t expected = 0;
        for (const ProductRecord &x : records) {
            const int64_t bound = (int64_t(1) << 24) - 1 - x.p;
            const int64_t sum = int64_t(rng() % uint64_t(2 * bound + 1)) - bound;
            expected = x.accumulate ? expected : 0;
            expected = (expected + int64_t(x.weight) * (sum % int64_t(x.p))) % int64_t(x.p);
            acc = kernel_reduce(float((x.accumulate ? int64_t(acc) : 0) + sum), x.p, x.multiplier,
                                x.last_in_form);
            if (x.last_in_form) {
                const int64_t want = (expected + x.p) % x.p;
                check(acc >= 0 && acc <= float(x.p) && int64_t(acc) % x.p == want,
                      "carried residue chain of a form");
            }
        }
    }
}

// q = RNE(x 2^shift) (round to nearest, ties to even) of a finite x, |q| < 2^72, as m 2^s with |m| < 2^53.
struct Quantized {
    int64_t m = 0;
    int s = 0;
};
static Quantized quantize(double x, int shift) {
    const double q = std::nearbyint(std::ldexp(x, shift));
    Quantized r;
    if (q == 0) {
        return r;
    }
    int e;
    const double f = std::frexp(q, &e);
    r.s = e > 53 ? e - 53 : 0;
    r.m = int64_t(std::ldexp(f, e - r.s));
    return r;
}
static uint32_t residue(const Quantized &q, uint32_t p) {
    uint64_t v = uint64_t(q.m < 0 ? -q.m : q.m) % p;
    for (int i = 0; i < q.s; ++i) {
        v = v * 2 % p;
    }
    return q.m < 0 ? uint32_t((p - v) % p) : uint32_t(v);
}
static Wide magnitude_of(const Quantized &q) {
    Wide r{};
    const uint64_t m = uint64_t(q.m < 0 ? -q.m : q.m);
    const unsigned __int128 v = (unsigned __int128)m << q.s;
    for (int i = 0; i < 4; ++i) {
        r.w[i] = uint32_t(v >> (32 * i));
    }
    return r;
}
static Wide add(Wide a, const Wide &b) {
    uint64_t c = 0;
    for (int i = 0; i < 8; ++i) {
        const uint64_t v = uint64_t(a.w[i]) + b.w[i] + c;
        a.w[i] = uint32_t(v);
        c = v >> 32;
    }
    return a;
}
static Wide product(const Quantized &a, const Quantized &b) {
    const Wide x = magnitude_of(a), y = magnitude_of(b);
    Wide r{};
    for (int i = 0; i < 4; ++i) {
        Wide shifted{};
        for (int j = 0; j + i < 8; ++j) {
            shifted.w[j + i] = x.w[j];
        }
        r = awe_wide::add_multiply(r, shifted, y.w[i]);
    }
    return r;
}
static int shift_of(const std::vector<double> &line, int w) {
    double largest = 0;
    for (double v : line) {
        largest = std::max(largest, std::fabs(v));
    }
    return largest > 0 ? (w - 1) - std::ilogb(largest) : 0;
}

// One output from the residues of the forms of M: residue update per record, then the CRT
// (mixed radix with the multi-word integers) and one rounding.
static double host_output(const std::vector<Quantized> &qa, const std::vector<Quantized> &qb,
                          int shift, Mask M) {
    const int k = int(qa.size());
    std::vector<RecordSlot> slots;
    const auto records = form_records(M, slots);
    std::vector<uint32_t> res(table::form_count);
    float acc = 0;
    for (size_t i = 0; i < records.size(); ++i) {
        const ProductRecord &x = records[i];
        const auto pr = table::host_products[slots[i].product];
        const int k0 = int(slots[i].segment * x.k);
        int64_t sum = 0;
        for (int t = k0; t < std::min(k, k0 + int(x.k)); ++t) {
            sum += int64_t(decode(table::host_lut[pr.lut_a + residue(qa[t], x.p)])) *
                   decode(table::host_lut[pr.lut_b + residue(qb[t], x.p)]);
        }
        const int64_t total = (x.accumulate ? int64_t(acc) : 0) + sum;
        check(total < (int64_t(1) << 24) && total > -(int64_t(1) << 24), "accumulator below 2^24");
        acc = kernel_reduce(float(total), x.p, x.multiplier, x.last_in_form);
        if (x.last_in_form) {
            check(acc >= 0 && acc <= float(x.p), "stored residue in [0, p]");
            res[slots[i].form] = uint32_t(acc) % x.p;
        }
    }
    Wide X{}, P{};
    P.w[0] = 1;
    for (unsigned fi = 0; fi < table::form_count; ++fi) {
        if (!((M >> fi) & 1)) {
            continue;
        }
        const uint32_t p = table::host_forms[fi].p;
        const uint64_t xr = awe_wide::remainder(X, p), pr = awe_wide::remainder(P, p);
        const uint64_t t = (res[fi] + p - xr) % p * inverse_mod(uint32_t(pr), p) % p;
        X = awe_wide::add_multiply(X, P, uint32_t(t));
        P = awe_wide::add_multiply(Wide{}, P, p);
    }
    const bool negative = awe_wide::compare(X, awe_wide::half(P)) > 0;
    const Wide mag = negative ? awe_wide::subtract(P, X) : X;
    return awe_word_round::to_double(mag, negative, -shift);
}

static void test_small_shapes() {
    struct Case {
        int k, w;
        double spread;
    };
    const Case cases[] = {{300, 53, 0}, {4097, 34, 2}, {1000, 68, 6}, {8192, 71, 1}, {8192, 53, 4}};
    std::mt19937_64 rng(20261021);
    std::normal_distribution<double> z(0, 1);
    for (const auto &cs : cases) {
        size_t mismatches = 0, outputs = 0;
        for (int out = 0; out < 6; ++out) {
            std::vector<double> a(cs.k), b(cs.k);
            for (int t = 0; t < cs.k; ++t) {
                a[t] = z(rng) * std::exp(cs.spread * z(rng));
                b[t] = z(rng) * std::exp(cs.spread * z(rng));
            }
            if (out == 0) { // exact cancellation
                for (int t = 0; t < cs.k; ++t) {
                    b[t] = t % 2 ? -a[t - 1] : a[t + 1 < cs.k ? t + 1 : t];
                }
            }
            const int sa = shift_of(a, cs.w), sb = shift_of(b, cs.w);
            std::vector<Quantized> qa(cs.k), qb(cs.k);
            Wide pos{}, neg{};
            for (int t = 0; t < cs.k; ++t) {
                qa[t] = quantize(a[t], sa);
                qb[t] = quantize(b[t], sb);
                const Wide v = product(qa[t], qb[t]);
                ((qa[t].m < 0) != (qb[t].m < 0) ? neg : pos) =
                    add((qa[t].m < 0) != (qb[t].m < 0) ? neg : pos, v);
            }
            const bool negative = awe_wide::compare(neg, pos) > 0;
            const Wide mag = negative ? awe_wide::subtract(neg, pos) : awe_wide::subtract(pos, neg);
            const double want = awe_word_round::to_double(mag, negative, -(sa + sb));
            // The smallest table prefix with P > 2 |C|, and the whole table.
            const int need = awe_wide::bit_length(mag) + 1;
            Mask M = 0;
            for (unsigned f = 1; f <= table::form_count; ++f) {
                const Big Pf = mask_product(prefix_mask(f));
                if (awe_wide::bit_length(Pf) - 1 > need) {
                    M = prefix_mask(f);
                    break;
                }
            }
            check(M != 0, "a table prefix covers the output");
            for (const Mask m : {M, prefix_mask(table::form_count)}) {
                const double got = host_output(qa, qb, sa + sb, m);
                mismatches += std::memcmp(&got, &want, 8) != 0;
                ++outputs;
            }
        }
        std::printf("K %d w %d: %zu outputs, %zu mismatches against the exact quantized dot\n",
                    cs.k, cs.w, outputs, mismatches);
        check(mismatches == 0, "small-shape exact reconstruction");
    }
}

int main() {
    test_table();
    test_plane_identity();
    test_sets();
    test_carry_chain();
    test_small_shapes();
    if (failures) {
        std::printf("%d failures\n", failures);
        return 1;
    }
    std::printf("host exact test passed\n");
    return 0;
}
