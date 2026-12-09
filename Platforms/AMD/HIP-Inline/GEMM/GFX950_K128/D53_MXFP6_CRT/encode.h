#pragma once
// Encoder (stage 2): FP64 rows of A and columns of B -> integers q -> residues modulo the forms of
// the chosen set -> FP6 codes in the product planes of the kernel layout (layout.h).
//
// Quantization (RNE: round to nearest, ties to even). x of a row with shift S (stats.h) becomes
// q = RNE(x 2^S) with |q| < 2^L, L = 18 D - 1, held as D digits of 18 bits of 2^L + q; D = 2, 3
// or 4 by w.
//
// Residue of one value and form, without a division:
//   n = -(lo + mid r + hi r^2 + top r^3) with r = 2^18 mod p (D - 1 multiply-adds of 24-bit
//       operands; n >= -2^30);
//   g = fma(n, -1/p, 2^23 + 1) lies in [2^23, 2^24), so its low 24 bits are 1 + rint(-n / p);
//   r' = (1 + rint(-n / p)) p + n = -x (mod p) lies in [p (0.5 - d), p (1.5 + d)], d the FP32
//       quotient error (quotient_error).
// The table of each product is rotated so that entry r' holds the code of q = -r' - 2^L (mod p):
// one LDS byte read per product gives the code, with no bias term at run time.
//
// Work split: one wave encodes 16 rows by one packet of 16 K values; lane = 4 row + part holds 4
// values, so the three words of a packet come from a quad DPP (data-parallel primitive) move, one
// shift and one or. Each persistent block of 1024 threads loads the tables of the selected forms
// into LDS once.
#include "forms.h"
#include "layout.h"
#include "stats.h"
#include <array>
#include <cstdint>
#include <utility>

namespace awe_mxfp6::encode {

using stats::exponent_of;
using stats::none_exponent;

// ---- LDS tables of the forms --------------------------------------------------------------------
// Per form and product a table of size entries for r' in [lo, lo + size).
constexpr unsigned pad = 512; // keeps start - lo >= 0 for every form

struct Info {
    unsigned p, count, first, lo, size, start; // product j of the form at start + j size
    unsigned lut_a[3], lut_b[3];               // its codes in table::host_lut
};

// Bound of the FP32 quotient error in units of p for D = 4: the estimate of n / p with
// |n| <= (2^18 - 1)(1 + 3 (p - 1)) errs by at most 3 2^-24 relative (conversion, reciprocal, fma).
constexpr double quotient_error(unsigned p) {
    const double s = double((1u << 18) - 1) * (1.0 + 3.0 * (p - 1)) / p;
    return s * 3.0 / 16777216.0 + 1e-6;
}

constexpr std::array<Info, table::form_count> make_infos() {
    std::array<Info, table::form_count> out{};
    unsigned at = pad;
    for (unsigned f = 0; f < table::form_count; ++f) {
        const auto F = table::host_forms[f];
        const double d = quotient_error(F.p);
        const double lo_r = F.p * (0.5 - d) - 1, hi_r = F.p * (1.5 + d) + 1;
        const unsigned lo = unsigned(lo_r), hi = unsigned(hi_r) + 1;
        Info x{};
        x.p = F.p;
        x.count = F.count;
        x.first = F.first;
        x.lo = lo;
        x.size = hi - lo + 1;
        x.start = at;
        for (unsigned j = 0; j < F.count; ++j) {
            x.lut_a[j] = table::host_products[F.first + j].lut_a;
            x.lut_b[j] = table::host_products[F.first + j].lut_b;
        }
        at += x.size * F.count;
        out[f] = x;
    }
    return out;
}
inline constexpr auto infos = make_infos();
constexpr Info last_info = infos[table::form_count - 1];
constexpr unsigned forms_end = last_info.start + last_info.size * last_info.count;
// Offsets below 65536 fold into the 16-bit immediate of the LDS read.
static_assert(forms_end < 65536u, "LDS table size");
constexpr bool offsets_fit() {
    for (unsigned f = 0; f < table::form_count; ++f) {
        if (infos[f].start < infos[f].lo) {
            return false;
        }
    }
    return true;
}
static_assert(offsets_fit());

// The same table in constant memory, for the loops of build_tables that index it at run time.
struct InfoTable {
    Info form[table::form_count];
};
template <size_t... I> constexpr InfoTable info_table(std::index_sequence<I...>) {
    return {{infos[I]...}};
}
__constant__ InfoTable device_infos = info_table(std::make_index_sequence<table::form_count>{});

constexpr unsigned lds_bytes = (forms_end + 15) & ~15u;

// The code format of table.h (sign bit 32, magnitude as layout.h): residue 5 of form 0 (p = 17).
constexpr bool code_format_matches() {
    const unsigned c = table::host_lut[table::host_products[0].lut_a + 5];
    const int v = (c & 32) ? -int(magnitude(c)) : int(magnitude(c));
    return ((v % 17) + 17) % 17 == 5;
}
static_assert(code_format_matches(), "FP6 code format of the table");

// ---- Device helpers -----------------------------------------------------------------------------
// a b + c with 24-bit signed a and b in one v_mad_i32_i24 (the compiler would otherwise split it
// into a multiply and an add); b is a constant in a scalar register.
__device__ __forceinline__ int mad24(int a, int b, int c) {
    int d;
    asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(d) : "v"(a), "s"(b), "v"(c));
    return d;
}
template <int Ctrl> __device__ __forceinline__ int dpp(int v) {
    return __builtin_amdgcn_update_dpp(0, v, Ctrl, 0xf, 0xf, false);
}
__device__ inline uint64_t raw_binary64(double value) {
    return __double_as_longlong(value);
}

// Digits of x = 2^L + q, q = RNE(v 2^s), L = 18 D - 1; false when |q| >= 2^L or v is not finite.
template <unsigned D>
__device__ __forceinline__ bool digits(uint64_t raw, int s, unsigned (&d)[4]) {
    constexpr int L = 18 * int(D) - 1;
    const unsigned enc = unsigned(raw >> 52) & 2047;
    uint64_t m = raw & 0x000fffffffffffffull;
    if (enc) {
        m |= uint64_t(1) << 52;
    }
    const int h = (enc ? int(enc) - 1075 : -1074) + s;
    bool ok = enc != 2047;
    unsigned __int128 q;
    if (h >= 0) {
        ok &= h <= L || m == 0;
        q = (unsigned __int128)m << (h <= L ? h : 0);
    } else {
        const unsigned dd = unsigned(-h);
        uint64_t integer = 0;
        if (dd < 64) {
            integer = m >> dd;
            const uint64_t rem = m & ((uint64_t(1) << dd) - 1), half = uint64_t(1) << (dd - 1);
            integer += rem > half || (rem == half && (integer & 1));
        }
        q = integer;
    }
    ok &= (q >> L) == 0;
    const unsigned __int128 x = ((unsigned __int128)1 << L) + ((raw >> 63) ? -q : q);
    d[0] = unsigned(x) & 0x3ffff;
    d[1] = unsigned(x >> 18) & 0x3ffff;
    d[2] = unsigned(x >> 36) & 0x3ffff;
    d[3] = unsigned(x >> 54) & 0x3ffff;
    return ok;
}

// Buffer stores over all planes of one side: base address, no stride, unbounded size.
typedef int int32x4_t __attribute__((ext_vector_type(4)));
__device__ void raw_store_i32(int v, int32x4_t rsrc, int voffset, int soffset,
                              int aux) __asm("llvm.amdgcn.raw.buffer.store.i32");
__device__ void raw_store_i16(short v, int32x4_t rsrc, int voffset, int soffset,
                              int aux) __asm("llvm.amdgcn.raw.buffer.store.i16");
__device__ __forceinline__ int32x4_t make_rsrc(const void *base) {
    const uint64_t a = reinterpret_cast<uint64_t>(base);
    int32x4_t r;
    r.x = int(uint32_t(a));
    r.y = int(uint32_t(a >> 32)); // stride 0
    r.z = int(0xffffffffu);       // number of records
    r.w = 0x00020000;             // 32-bit data format
    return r;
}

// Store position of one lane: byte offsets of its packet word for caps 4096 and 8192, the segment
// for cap 4096, and the shifts that join the 24-bit chunks of neighbouring lanes into words.
struct Store {
    int32x4_t rsrc;
    unsigned i4, i8;   // byte offsets for caps 4096 and 8192
    unsigned seg4;     // segment for cap 4096
    unsigned down, up; // shifts 8 w and (32 - 8 w) mod 32
    unsigned writes;   // lanes w < 3 of a quad write words 0..2 of the packet
};

// r' = -x (mod p) in [lo, lo + size) for value i of the lane.
// neglo = -(low digit), d = the digits of 2^L + q.
template <unsigned D, unsigned p>
__device__ __forceinline__ int residue_index(const int (&neglo)[4], const unsigned (&d)[4][4],
                                             unsigned i) {
    constexpr int r1 = int((1u << 18) % p), r2 = int(uint64_t(r1) * r1 % p),
                  r3 = int(uint64_t(r2) * r1 % p);
    constexpr float ninv = -1.0f / float(p);
    int n = mad24(int(d[i][1]), -r1, neglo[i]);
    if constexpr (D >= 3) {
        n = mad24(int(d[i][2]), -r2, n);
    }
    if constexpr (D >= 4) {
        n = mad24(int(d[i][3]), -r3, n);
    }
    const float g = __builtin_fmaf(float(n), ninv, 8388609.0f);
    return mad24(__float_as_int(g), int(p), n);
}

// Codes of all products of form Fi for the 4 values of this lane, packed into words and stored;
// then the next form. Forms outside mask are skipped.
template <unsigned D, unsigned Fi>
__device__ __forceinline__ void forms(const int (&neglo)[4], const unsigned (&d)[4][4],
                                      const uint8_t *lds, const Store &st, Mask mask) {
    if constexpr (Fi < table::form_count) {
        if ((mask >> Fi) == 0) {
            return;
        }
        constexpr Info I = infos[Fi];
        constexpr unsigned p = I.p;
        if ((mask >> Fi) & 1) {
            unsigned chunk[I.count]{};
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const int r = residue_index<D, p>(neglo, d, i);
#pragma unroll
                for (unsigned j = 0; j < I.count; ++j) {
                    chunk[j] |= unsigned(lds[I.start + j * I.size - I.lo + unsigned(r)]) << (6 * i);
                }
            }
#pragma unroll
            for (unsigned j = 0; j < I.count; ++j) {
                const unsigned x = chunk[j] >> st.down, y = chunk[j] << st.up;
                // quad_perm [1, 2, 3, 3]: lane w takes y of lane w + 1
                const unsigned word =
                    x | unsigned(__builtin_amdgcn_mov_dpp(int(y), 0xF9, 0xf, 0xf, true));
                const unsigned pi = I.first + j;
                const bool c8 = (cap8 >> pi) & 1;
                const unsigned soff =
                    unsigned(pi * product_bytes) + (c8 ? 0u : st.seg4 * unsigned(segment_bytes));
                if (st.writes) {
                    raw_store_i32(int(word), st.rsrc, int(c8 ? st.i8 : st.i4), int(soff), 0);
                }
            }
        }
        forms<D, Fi + 1>(neglo, d, lds, st, mask);
    }
}

// ---- Encoder kernel -----------------------------------------------------------------------------
// Tables of the selected forms in LDS, shared by the block, rotated: entry r' = code of -r' - 2^L.
template <bool SideB, unsigned D>
__device__ __forceinline__ void build_tables(uint8_t *lds, const uint8_t *lut, Mask mask,
                                             unsigned last) {
    constexpr int L = 18 * int(D) - 1;
    for (unsigned f = 0; f <= last; ++f) {
        if (!((mask >> f) & 1)) {
            continue;
        }
        const Info &I = device_infos.form[f];
        unsigned off = 1 % I.p;
        for (int i = 0; i < L; ++i) {
            off = off * 2 % I.p;
        }
        const unsigned total = I.size * I.count;
        for (unsigned idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const unsigned j = idx / I.size, i = I.lo + idx % I.size, im = i % I.p;
            const unsigned v = (2 * I.p - im - off) % I.p;
            lds[I.start + idx] = lut[(SideB ? I.lut_b[j] : I.lut_a[j]) + v];
        }
    }
}

// input: A (column-major, element (row, k) at k ld + row) or B (element (k, column) at
// column ld + k); shifts from stats.h; planes: the plane arena of the side (layout.h). last: the
// last table form of mask. Persistent: each wave walks 16 x 16 tiles with a stride of all waves.
template <bool SideB, unsigned D>
// clang-format off
__global__ __launch_bounds__(1024) __attribute__((amdgpu_waves_per_eu(8, 8)))
void encode_planes(const double *input, const int *shifts, uint32_t *planes, int ld, int *invalid,
                   const uint8_t *lut, Mask mask, unsigned last) {
    // clang-format on
    __shared__ uint8_t lds[lds_bytes]; // static, so the table offsets fold into the read immediates
    constexpr int L = 18 * int(D) - 1;
    build_tables<SideB, D>(lds, lut, mask, last);
    __syncthreads();
    const unsigned lane = threadIdx.x & 63, w = lane & 3, r = lane >> 2;
    constexpr unsigned blocks16 = rows / 16, tiles = blocks16 * blocks16;
    const unsigned waves = (gridDim.x * blockDim.x) >> 6;
    unsigned tile = (blockIdx.x * blockDim.x + threadIdx.x) >> 6;
    // Tile order: neighbouring waves take the two 16-wide halves of one 32-wide K group of the
    // same 16 rows, so the 6 words per row of that group are written at about the same time.
    auto row_of = [](unsigned tl) { return ((tl >> 1) % blocks16) * 16; };
    auto k_of = [](unsigned tl) { return ((tl >> 1) / blocks16) * 32 + (tl & 1) * 16; };
    auto load = [&](unsigned tl, uint64_t (&raw)[4]) {
        const unsigned row = row_of(tl) + r, k = k_of(tl) + 4 * w;
        if constexpr (SideB) {
            const double2 *src = reinterpret_cast<const double2 *>(input + size_t(row) * ld + k);
            const double2 a = src[0], b = src[1];
            raw[0] = raw_binary64(a.x);
            raw[1] = raw_binary64(a.y);
            raw[2] = raw_binary64(b.x);
            raw[3] = raw_binary64(b.y);
        } else {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                raw[i] = raw_binary64(input[size_t(k + i) * ld + row]);
            }
        }
    };
    bool bad = false;
    for (; tile < tiles; tile += waves) {
        uint64_t raw[4];
        load(tile, raw);
        const unsigned row = row_of(tile) + r, packet_k = k_of(tile);
        const int shift = shifts[row];
        unsigned d[4][4];
        int neglo[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            bad |= !digits<D>(raw[i], shift, d[i]);
            neglo[i] = -int(d[i][0]);
        }
        Store st;
        st.rsrc = make_rsrc(planes);
        st.i8 = 4 * unsigned(word_index(row, packet_k & 8191u, w < 3 ? w : 0, 8192));
        st.i4 = 4 * unsigned(word_index(row, packet_k & 4095u, w < 3 ? w : 0, 4096));
        st.writes = w < 3;
        st.seg4 = packet_k >> 12;
        st.down = 8 * w;
        st.up = (32 - 8 * w) & 31;
        Mask m = mask;
        asm volatile("" : "+s"(m)); // keeps the per-form tests in the loop instead of hoisted masks
        forms<D, 0>(neglo, d, lds, st, m);
    }
    if (bad) {
        atomicOr(invalid, 1);
    }
}

using EncodeKernel = void (*)(const double *, const int *, uint32_t *, int, int *, const uint8_t *,
                              Mask, unsigned);
// D: digits (2, 3 or 4 by w).
template <bool SideB> inline EncodeKernel pick(unsigned D) {
    return D == 2   ? &encode_planes<SideB, 2>
           : D == 3 ? &encode_planes<SideB, 3>
                    : &encode_planes<SideB, 4>;
}
inline unsigned last_form(Mask mask) {
    unsigned last = 0;
    for (unsigned i = 0; i < table::form_count; ++i) {
        if ((mask >> i) & 1) {
            last = i;
        }
    }
    return last;
}

} // namespace awe_mxfp6::encode
