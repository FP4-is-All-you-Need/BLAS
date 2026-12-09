#pragma once
// CRT reconstruction (stage 4) for a set of forms M, and the sum of residue planes used when two K
// halves are composed (engine.h, run16384).
//
// Sum form: C = S - k P with P the product of the moduli p_i of M, Q_i = P / p_i,
// c_i = Q_i^-1 mod p_i, y_i = r_i c_i and S = sum_i y_i Q_i. y_i is not reduced modulo p_i
// (r_i <= p_i <= 2^11, c_i < p_i, so y_i < 2^22), and S stays congruent to C modulo P. The words
// of S are summed in 64-bit accumulators (each term < 2^54, at most 29 terms) with one carry pass
// at the end. k = rint(f) with f = sum_i y_i / p_i, which equals S / P in real numbers; the
// covering set keeps |C| below P / 2 by far more than the FP64 error of f, so k is exact and
// S - k P is the centred integer C. Its sign and magnitude are rounded once to binary64 times
// 2^-(shift_A + shift_B).
#include "common.h"
#include "forms.h"
#include "wide_integer.h"
#include "word_round.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace awe_mxfp6::crt {

template <Mask M> struct Info {
    static constexpr unsigned C = popcount_mask(M);
    static constexpr Big Pbig = mask_product(M);
    static constexpr unsigned NW = words_of(Pbig);
    using Mag = awe_wide::Integer<NW>;
    using Wide = awe_wide::Integer<NW + 1>; // S < 2^21 P needs one more word than P
};
template <Mask M> struct SumTable {
    unsigned form[Info<M>::C];
    typename Info<M>::Wide q[Info<M>::C];
    uint32_t c[Info<M>::C];
    typename Info<M>::Wide P;
};
template <Mask M> constexpr SumTable<M> make_sum_table() {
    using I = Info<M>;
    SumTable<M> t{};
    typename I::Mag P{};
    for (unsigned i = 0; i < I::NW; ++i) {
        P.w[i] = I::Pbig.w[i];
    }
    unsigned j = 0;
    for (unsigned i = 0; i < form_total; ++i) {
        if (!((M >> i) & 1)) {
            continue;
        }
        const uint32_t p = form_p(i);
        const typename I::Mag qi = divide_small(P, p);
        t.form[j] = i;
        for (unsigned w = 0; w < I::NW; ++w) {
            t.q[j].w[w] = qi.w[w];
        }
        t.c[j] = inverse_mod(modulo_small(qi, p), p);
        ++j;
    }
    for (unsigned w = 0; w < I::NW; ++w) {
        t.P.w[w] = P.w[w];
    }
    return t;
}
template <Mask M> inline constexpr SumTable<M> sum_table = make_sum_table<M>();

#if defined(__HIPCC__)
// Residue planes: form i starts at residues + i * stride (16-bit units). A form with p < 256 keeps
// one byte per output in the first stride bytes of its plane, the other forms two bytes. Stored
// residues lie in [0, p] (r = p for a multiple of p), which the sum form accepts.
// Each thread reconstructs 4 consecutive outputs and reads the residues of a form with one 4-byte
// (one-byte residues) or one 8-byte load.
template <Mask M, unsigned J = 0>
__device__ __forceinline__ void sum_terms(uint64_t (&acc)[4][Info<M>::NW + 1], double (&f)[4],
                                          const uint16_t *residues, size_t index, size_t stride) {
    if constexpr (J < Info<M>::C) {
        constexpr unsigned I = sum_table<M>.form[J];
        constexpr uint32_t p = form_p(I), c = sum_table<M>.c[J];
        static_assert(c != 0u, "Q_i invertible mod p_i");
        static_assert(p <= 2048 && c < p, "y < 2^22");
        constexpr auto q = sum_table<M>.q[J];
        constexpr double inv = 1.0 / double(p);
        uint32_t r[4];
        if constexpr (one_byte_residue(p)) {
            const uint32_t v = *reinterpret_cast<const uint32_t *>(
                reinterpret_cast<const uint8_t *>(residues + size_t(I) * stride) + index);
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                r[e] = (v >> (8 * e)) & 0xffu;
            }
        } else {
            const uint2 v = *reinterpret_cast<const uint2 *>(residues + size_t(I) * stride + index);
            r[0] = v.x & 0xffffu;
            r[1] = v.x >> 16;
            r[2] = v.y & 0xffffu;
            r[3] = v.y >> 16;
        }
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) {
            const uint32_t y = r[e] * c;
#pragma unroll
            for (unsigned w = 0; w < Info<M>::NW + 1; ++w) {
                if (q.w[w]) {
                    acc[e][w] += uint64_t(q.w[w]) * y;
                }
            }
            f[e] = __builtin_fma(double(y), inv, f[e]);
        }
        sum_terms<M, J + 1>(acc, f, residues, index, stride);
    }
}

// S from its 64-bit word sums, then C = S - rint(f) P rounded to binary64 times 2^exponent.
template <Mask M>
__device__ __forceinline__ double finish(const uint64_t (&acc)[Info<M>::NW + 1], double f,
                                         int exponent) {
    using I = Info<M>;
    constexpr unsigned NW = I::NW;
    typename I::Wide s{};
    uint64_t carry = 0;
#pragma unroll
    for (unsigned w = 0; w < NW + 1; ++w) {
        const uint64_t v = acc[w] + carry;
        s.w[w] = uint32_t(v);
        carry = v >> 32;
    }
    const uint32_t k = uint32_t(__builtin_rint(f));
    constexpr typename I::Wide P = sum_table<M>.P;
    const typename I::Wide kp = awe_wide::add_multiply(typename I::Wide{}, P, k);
    typename I::Wide d{};
    uint64_t borrow = 0;
#pragma unroll
    for (unsigned w = 0; w < NW + 1; ++w) {
        const uint64_t rhs = uint64_t(kp.w[w]) + borrow;
        d.w[w] = uint32_t(uint64_t(s.w[w]) - rhs);
        borrow = uint64_t(s.w[w]) < rhs;
    }
    const bool negative = borrow != 0;
    if (negative) {
        uint64_t cy = 1;
#pragma unroll
        for (unsigned w = 0; w < NW + 1; ++w) {
            const uint64_t v = uint64_t(~d.w[w]) + cy;
            d.w[w] = uint32_t(v);
            cy = v >> 32;
        }
    }
    typename I::Mag magnitude{};
#pragma unroll
    for (unsigned w = 0; w < NW; ++w) {
        magnitude.w[w] = d.w[w];
    }
    return awe_word_round::to_double(magnitude, negative, exponent);
}

// C (column-major m x n, leading dimension ld) from the residue planes of M; m n and m multiples
// of 4. sa, sb: the shifts of the rows of A and the columns of B.
template <Mask M>
__global__ __launch_bounds__(256) void reconstruct(const uint16_t *residues, double *output,
                                                   const int *sa, const int *sb, int m, int n,
                                                   int ld) {
    const size_t i = 4 * (size_t(blockIdx.x) * blockDim.x + threadIdx.x);
    if (i >= size_t(m) * n) {
        return;
    }
    uint64_t acc[4][Info<M>::NW + 1]{};
    double f[4]{};
    sum_terms<M>(acc, f, residues, i, size_t(m) * n);
    const int col = int(i / m), row = int(i % m), eb = -sb[col];
#pragma unroll
    for (unsigned e = 0; e < 4; ++e) {
        output[size_t(col) * ld + row + e] = finish<M>(acc[e], f[e], eb - sa[row + e]);
    }
}

// One reconstruction kernel per candidate set (mask_at).
using Kernel = void (*)(const uint16_t *, double *, const int *, const int *, int, int, int);
template <size_t... I> inline std::array<Kernel, sizeof...(I)> kernels(std::index_sequence<I...>) {
    return {&reconstruct<mask_at(unsigned(I))>...};
}

// Residue plane of the first K half (keep) added to that of the second (res): (r0 + r1) mod p in
// 32 bits, in the plane's representation (one byte per output when bytes = 1, else 16 bits).
__global__ __launch_bounds__(256) void add_halves(uint16_t *res, const uint16_t *keep, size_t count,
                                                  uint32_t p, int bytes) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) {
        return;
    }
    if (bytes) {
        uint8_t *r = reinterpret_cast<uint8_t *>(res);
        const uint8_t *k = reinterpret_cast<const uint8_t *>(keep);
        r[i] = uint8_t((uint32_t(r[i]) + uint32_t(k[i])) % p);
    } else {
        res[i] = uint16_t((uint32_t(res[i]) + uint32_t(keep[i])) % p);
    }
}
#endif

} // namespace awe_mxfp6::crt
