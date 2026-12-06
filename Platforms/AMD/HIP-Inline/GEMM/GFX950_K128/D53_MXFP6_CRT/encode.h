#pragma once
// Encoder: FP64 input -> 53-bit integers q -> residues modulo the 19 moduli -> FP6 product planes.
// One wave encodes a block of 16 rows (A) or columns (B) by 16 K values; each lane holds 4 values.
// Per value and modulus the work is 2 integer multiply-adds, one FP32 quotient estimate, one more
// multiply-add and one LDS byte read per product (forms). Persistent blocks of 1024
// threads share one copy of the lookup tables in LDS.
#include "layout.h"
#include "quantize.h"
#include <array>
#include <utility>

namespace awe_mxfp6::encode {

inline void prepare_prefetch(const ProductOperands &out, hipStream_t stream) {
    // Each 256-row tile has two zero K stages for the three-stage prefetch.
    const size_t stages = out.cap / 128;
    const size_t stage_bytes = 6144 * sizeof(uint32_t);
    for (unsigned s = 0; s < out.segments; ++s) {
        auto *data = reinterpret_cast<uint8_t *>(out.data[s]);
        hip_check(hipMemset2DAsync(data + stages * stage_bytes, (stages + 2) * stage_bytes,
                                   0, 2 * stage_bytes, row_tiles, stream));
    }
}

// ---- Lookup tables in LDS ---------------------------------------------------------------------
// The residue step leaves an index r' = -x (mod p) in [lo, lo + size) instead of x mod p in
// [0, p). Entry r' of a product's table holds the code of q = -r' - 2^53 (mod p), so the table
// read also removes the 2^53 bias of the digits. Products of one form follow each other.
struct Info {
    unsigned p, count, first, lo, size, start; // product j of the form at start + j size
    unsigned lut_a[3], lut_b[3];               // its codes in table::host_lut
};

// Bound of the FP32 quotient error in units of p, for |n| <= (2^18 - 1)(1 + 2 (p - 1)): the
// conversion of n, the reciprocal and the multiply-add each err by at most 2^-24 relative.
constexpr double quotient_error(unsigned p) {
    const double s = double((1u << 18) - 1) * (1.0 + 2.0 * (p - 1)) / p;
    return s * 3.0 / 16777216.0 + 1e-6;
}

constexpr unsigned lds_pad = 512; // keeps start - lo >= 0 for every form
constexpr std::array<Info, table::form_count> make_infos() {
    std::array<Info, table::form_count> out{};
    unsigned at = lds_pad;
    for (unsigned f = 0; f < table::form_count; ++f) {
        const auto F = table::host_forms[f];
        const double d = quotient_error(F.p);
        const unsigned lo = unsigned(F.p * (0.5 - d) - 1),
                       hi = unsigned(F.p * (1.5 + d) + 1) + 1;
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
constexpr unsigned lds_end = infos[table::form_count - 1].start +
                             infos[table::form_count - 1].size * infos[table::form_count - 1].count;
// Offsets below 65536 fold into the immediate offset of the LDS read.
static_assert(lds_end < 65536, "LDS table size");
constexpr bool offsets_fit() {
    for (const auto &x : infos) {
        if (x.start < x.lo) {
            return false;
        }
    }
    return true;
}
static_assert(offsets_fit());
constexpr unsigned lds_bytes = (lds_end + 15) & ~15u;

template <size_t... I>
constexpr std::array<Info, sizeof...(I)> info_array(std::index_sequence<I...>) {
    return {infos[I]...};
}
__constant__ std::array<Info, table::form_count> device_infos =
    info_array(std::make_index_sequence<table::form_count>{});

// ---- Device helpers -----------------------------------------------------------------------------
constexpr unsigned bias_mod(unsigned p) { // 2^53 mod p
    unsigned r = 1 % p;
    for (unsigned i = 0; i < 53; ++i) {
        r = r * 2 % p;
    }
    return r;
}
// a b + c with 24-bit signed a and b; b is a constant in a scalar register. One v_mad_i32_i24
// (the compiler would otherwise split it into a multiply and an add).
__device__ __forceinline__ int mad24(int a, int b, int c) {
    int d;
    asm("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(d) : "v"(a), "s"(b), "v"(c));
    return d;
}

// Bit j of cap8 is set when product j uses one K segment of 8192 (layout.h).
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
// Byte offset of product Pi in the planes of one side, evaluated on the host at compile time.
template <unsigned Pi> inline constexpr unsigned plane_start = unsigned(plane_offset(Pi));

typedef int int32x4_t __attribute__((ext_vector_type(4)));
__device__ void raw_store_i32(int v, int32x4_t rsrc, int voffset, int soffset, int aux) __asm(
    "llvm.amdgcn.raw.buffer.store.i32");
// Buffer resource over all planes of one side: base address, no stride, unbounded size.
__device__ __forceinline__ int32x4_t make_rsrc(const void *base) {
    const uint64_t a = reinterpret_cast<uint64_t>(base);
    int32x4_t r;
    r.x = int(uint32_t(a));
    r.y = int(uint32_t(a >> 32));
    r.z = int(0xffffffffu);
    r.w = 0x00020000; // 32-bit data format
    return r;
}

// Store position of one lane: byte offsets of its word for caps 4096 and 8192, the K segment for
// cap 4096, and the shifts that join the 24-bit chunks of neighbouring lanes into words.
struct Store {
    int32x4_t rsrc;
    unsigned i4, i8, seg4, down, up;
    bool writes; // lanes 0..2 of each quad write words 0..2 of the packet
};

// Store of one packet word of product Pi: lane w joins its chunk with the next lane's chunk.
template <unsigned Pi> __device__ __forceinline__ void store_word(unsigned chunk, const Store &st) {
    constexpr bool c8 = (cap8 >> Pi) & 1;
    constexpr unsigned base = plane_start<Pi>;
    const unsigned x = chunk >> st.down, y = chunk << st.up;
    // quad_perm [1, 2, 3, 3]: lane w takes y of lane w + 1
    const unsigned word = x | unsigned(__builtin_amdgcn_mov_dpp(int(y), 0xF9, 0xf, 0xf, true));
    const unsigned soff = base + (c8 ? 0u : st.seg4 * unsigned(plane_bytes(4096)));
    if (st.writes) {
        raw_store_i32(int(word), st.rsrc, int(c8 ? st.i8 : st.i4), int(soff), 0);
    }
}

// Codes of all products of form Fi for the 4 values of this lane, packed into words and stored;
// then the next form. neglo = -(low digit), d = the 3 digits of 2^53 + q.
template <unsigned Fi>
__device__ __forceinline__ void forms(const int (&neglo)[4], const uint32_t (&d)[4][3],
                                      const uint8_t *lds, const Store &st) {
    if constexpr (Fi < table::form_count) {
        constexpr Info I = infos[Fi];
        constexpr unsigned p = I.p;
        constexpr int w18 = int((1u << 18) % p), w36 = int(uint64_t(w18) * w18 % p);
        constexpr float ninv = -1.0f / float(p);
        unsigned chunk[I.count]{};
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            // n = -(lo + mid w18 + hi w36) = -x (mod p); g in [2^23, 2^24) holds 1 + rint(-n / p)
            // in its low 24 bits, so r = (1 + rint(-n / p)) p + n lies in [lo, lo + size).
            int n = mad24(int(d[i][1]), -w18, neglo[i]);
            n = mad24(int(d[i][2]), -w36, n);
            const float g = __builtin_fmaf(float(n), ninv, 8388609.0f);
            const int r = mad24(__float_as_int(g), int(p), n);
#pragma unroll
            for (unsigned j = 0; j < I.count; ++j) {
                chunk[j] |= unsigned(lds[I.start + j * I.size - I.lo + unsigned(r)]) << (6 * i);
            }
        }
        [&]<unsigned... J>(std::integer_sequence<unsigned, J...>) {
            (store_word<I.first + J>(chunk[J], st), ...);
        }(std::make_integer_sequence<unsigned, I.count>{});
        forms<Fi + 1>(neglo, d, lds, st);
    }
}

// Tables of all forms in LDS, shared by the block.
template <bool SideB>
__device__ __forceinline__ void build_tables(uint8_t *lds, const uint8_t *lut) {
    for (unsigned f = 0; f < table::form_count; ++f) {
        const Info &I = device_infos[f];
        const unsigned bias = bias_mod(I.p), total = I.size * I.count;
        for (unsigned idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const unsigned j = idx / I.size, i = (I.lo + idx % I.size) % I.p;
            const unsigned v = (2 * I.p - i - bias) % I.p;
            lds[I.start + idx] = lut[(SideB ? I.lut_b[j] : I.lut_a[j]) + v];
        }
    }
}

// ---- Encoder kernel -----------------------------------------------------------------------------
// Persistent: grid = blocks per CU x CUs, 1024 threads. Wave t takes the 16 x 16 tiles t,
// t + waves, ... in the order below and loads the next tile's inputs while it encodes the current
// one. Lane 4 r + w holds row r of the tile and K values 4 w .. 4 w + 3, so the 4 lanes of a
// 16-value packet are one quad. Sets *invalid for a nonfinite input or |q| >= 2^53.
template <bool SideB>
__global__ __launch_bounds__(1024) __attribute__((amdgpu_waves_per_eu(8, 8))) void encode_planes(
    const double *input, const int *shifts, uint32_t *planes, int ld, int *invalid,
    const uint8_t *lut) {
    __shared__ uint8_t lds[lds_bytes]; // static, so the table offsets fold into the reads
    build_tables<SideB>(lds, lut);
    __syncthreads();
    const unsigned lane = threadIdx.x & 63, w = lane & 3, r = lane >> 2;
    constexpr unsigned blocks16 = rows / 16, tiles = blocks16 * blocks16;
    const unsigned waves = (gridDim.x * blockDim.x) >> 6;
    unsigned tile = (blockIdx.x * blockDim.x + threadIdx.x) >> 6;
    // Neighbouring waves take two adjacent 16-value packets of the same 16 rows, so the
    // 6 words per row of the two packets are written at about the same time.
    auto row_of = [](unsigned t) { return ((t >> 1) % blocks16) * 16; };
    auto k_of = [](unsigned t) { return ((t >> 1) / blocks16) * 32 + (t & 1) * 16; };
    auto load = [&](unsigned t, uint64_t (&raw)[4]) {
        const unsigned row = row_of(t) + r, k = k_of(t) + 4 * w;
        if constexpr (SideB) {
            double2 a, b;
            __builtin_memcpy(&a, input + size_t(row) * ld + k, 16);
            __builtin_memcpy(&b, input + size_t(row) * ld + k + 2, 16);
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
    uint64_t next[4]{};
    if (tile < tiles) {
        load(tile, next);
    }
    for (; tile < tiles; tile += waves) {
        uint64_t raw[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            raw[i] = next[i];
        }
        if (tile + waves < tiles) {
            load(tile + waves, next);
        }
        const unsigned row = row_of(tile) + r, packet_k = k_of(tile);
        const int shift = shifts[row];
        uint32_t d[4][3];
        int neglo[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            bad |= !digits53(raw[i], shift, d[i]);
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
        forms<0>(neglo, d, lds, st);
    }
    if (bad) {
        atomicOr(invalid, 1);
    }
}

} // namespace awe_mxfp6::encode
