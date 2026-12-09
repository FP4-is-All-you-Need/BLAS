#pragma once
// Statistics (stage 1): per row of A and per column of B the largest magnitude 2^e (exponent e)
// and the sum of squares, scaled by 2^-2e.
//
// The shift (w - 1) - e puts the row maximum on a w-bit integer grid: q = RNE(x 2^shift) (round
// to nearest, ties to even), so |q - x 2^shift| <= 1/2. By Cauchy-Schwarz every integer output
// satisfies |C| <= max_i ||q_A,i|| max_j ||q_B,j||, and
//   ||q|| <= 2^shift ||x|| + sqrt(K) / 2,   2^shift ||x|| = 2^(w - 1) sqrt(ss).
// The kernels keep the largest log2 bound of each side (as the bits of a nonnegative double, so an
// integer atomicMax orders them); the host adds them and 1 for the CRT width (engine.h).
#include "common.h"
#include <cstdint>

namespace awe_mxfp6::stats {

constexpr int none_exponent = -4000; // exponent of a row without a nonzero finite value

// floor(log2 |x|) of a nonzero finite magnitude given by its raw bits.
AWE_MXFP6_HD_INLINE int exponent_of(uint64_t raw) {
    const unsigned encoded = unsigned(raw >> 52);
    if (encoded) {
        return int(encoded) - 1023;
    }
    int e = -1075;
    while (raw) {
        raw >>= 1;
        ++e;
    }
    return e;
}

#if defined(__HIPCC__)
// (e, ss): sum of (x 2^-e)^2 with e the largest exponent seen so far; rescaled when e grows.
__device__ __forceinline__ void accumulate_square(uint64_t raw, int &e, double &ss) {
    if (!raw) {
        return;
    }
    const int ex = exponent_of(raw);
    if (ex > e) {
        ss = ldexp(ss, 2 * (e - ex));
        e = ex;
    }
    const double y = ldexp(__longlong_as_double((long long)raw), -e);
    ss = __builtin_fma(y, y, ss);
}
__device__ __forceinline__ void combine_square(int &e, double &ss, int e2, double ss2) {
    if (e2 > e) {
        ss = ldexp(ss, 2 * (e - e2)) + ss2;
        e = e2;
    } else {
        ss += ldexp(ss2, 2 * (e2 - e));
    }
}

// log2 of the upper bound of ||q||_2 for a row with scaled square sum ss at width w. ss carries a
// relative rounding error far below 2^-30; the result gets a margin of 1e-6 bits.
__device__ __forceinline__ double norm_bound_log2(double ss, int w, int k) {
    const double u = sqrt(ss * (1.0 + 0x1p-30)) * (1.0 + 0x1p-40) +
                     sqrt(double(k)) * ldexp(1.0, -1 - (w - 1)) * (1.0 + 0x1p-40);
    return double(w - 1) + log2(u) + 1e-6;
}

// A: column-major m x k. Grid (m / 256, k / 128): each thread takes one row and one chunk of 128 K
// values, loading 16 values before it sums them. Nonfinite inputs set *invalid.
__global__ __launch_bounds__(256) void a_rows_partial(const double *input, uint64_t *chunk_max,
                                                      int *chunk_e, double *chunk_ss, int *invalid,
                                                      int m, int k, int ld) {
    const int o = blockIdx.x * 256 + threadIdx.x;
    if (o >= m) {
        return;
    }
    const int k0 = blockIdx.y * 128, k1 = min(k, k0 + 128);
    uint64_t best = 0;
    int e = none_exponent;
    double ss = 0;
    bool bad = false;
    int kk = k0;
    for (; kk + 16 <= k1; kk += 16) {
        uint64_t rv[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            rv[u] = uint64_t(__double_as_longlong(input[size_t(kk + u) * ld + o]));
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const uint64_t raw = rv[u] & 0x7fffffffffffffffull;
            const bool nonfinite = (raw >> 52) == 2047;
            bad |= nonfinite;
            if (nonfinite) {
                continue;
            }
            best = raw > best ? raw : best;
            accumulate_square(raw, e, ss);
        }
    }
    for (; kk < k1; ++kk) {
        const uint64_t raw =
            uint64_t(__double_as_longlong(input[size_t(kk) * ld + o])) & 0x7fffffffffffffffull;
        const bool nonfinite = (raw >> 52) == 2047;
        bad |= nonfinite;
        if (!nonfinite) {
            best = raw > best ? raw : best;
            accumulate_square(raw, e, ss);
        }
    }
    if (bad) {
        atomicOr(invalid, 1);
    }
    const size_t at = size_t(blockIdx.y) * m + o;
    chunk_max[at] = best;
    chunk_e[at] = e;
    chunk_ss[at] = ss;
}

// A: combines the chunks of each row into its shift and the side's largest norm bound.
__global__ __launch_bounds__(256) void a_rows_finish(const uint64_t *chunk_max, const int *chunk_e,
                                                     const double *chunk_ss, int *shifts,
                                                     unsigned long long *bound, int m, int chunks,
                                                     int w, int k) {
    const int o = blockIdx.x * 256 + threadIdx.x;
    if (o >= m) {
        return;
    }
    uint64_t best = 0;
    int e = none_exponent;
    double ss = 0;
    for (int c = 0; c < chunks; ++c) {
        const size_t at = size_t(c) * m + o;
        best = chunk_max[at] > best ? chunk_max[at] : best;
        combine_square(e, ss, chunk_e[at], chunk_ss[at]);
    }
    if (!best) {
        shifts[o] = 0;
        return;
    }
    shifts[o] = (w - 1) - exponent_of(best);
    const double l = norm_bound_log2(ss, w, k);
    atomicMax(bound, (unsigned long long)__double_as_longlong(l));
}

// B: column-major k x n, one block of 256 threads per column; each thread loads 8 values (256
// apart) before it sums them, then the block reduces.
__global__ __launch_bounds__(256) void b_columns(const double *input, int *shifts,
                                                 unsigned long long *bound, int *invalid, int k,
                                                 int ld, int w) {
    __shared__ uint64_t maximum[256];
    __shared__ int es[256];
    __shared__ double sss[256];
    const unsigned o = blockIdx.x, lane = threadIdx.x;
    uint64_t best = 0;
    int e = none_exponent;
    double ss = 0;
    int kk = lane;
    bool nonfinite_seen = false;
    for (; kk + 256 * 7 < k; kk += 256 * 8) {
        uint64_t rv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            rv[u] = uint64_t(__double_as_longlong(input[size_t(o) * ld + kk + 256 * u]));
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint64_t raw = rv[u] & 0x7fffffffffffffffull;
            const bool nonfinite = (raw >> 52) == 2047;
            nonfinite_seen |= nonfinite;
            if (nonfinite) {
                continue;
            }
            best = raw > best ? raw : best;
            accumulate_square(raw, e, ss);
        }
    }
    if (nonfinite_seen) {
        atomicOr(invalid, 1);
    }
    for (; kk < k; kk += 256) {
        const uint64_t raw =
            uint64_t(__double_as_longlong(input[size_t(o) * ld + kk])) & 0x7fffffffffffffffull;
        if ((raw >> 52) == 2047) {
            atomicOr(invalid, 1);
            continue;
        }
        best = raw > best ? raw : best;
        accumulate_square(raw, e, ss);
    }
    maximum[lane] = best;
    es[lane] = e;
    sss[lane] = ss;
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (lane < stride) {
            if (maximum[lane + stride] > maximum[lane]) {
                maximum[lane] = maximum[lane + stride];
            }
            int e1 = es[lane];
            double s1 = sss[lane];
            combine_square(e1, s1, es[lane + stride], sss[lane + stride]);
            es[lane] = e1;
            sss[lane] = s1;
        }
        __syncthreads();
    }
    if (lane == 0) {
        if (!maximum[0]) {
            shifts[o] = 0;
            return;
        }
        shifts[o] = (w - 1) - exponent_of(maximum[0]);
        const double l = norm_bound_log2(sss[0], w, k);
        atomicMax(bound, (unsigned long long)__double_as_longlong(l));
    }
}
#endif

} // namespace awe_mxfp6::stats
