// GPU check of the engine: every output against an independent exact reference.
//   --n N            8192 (Engine::run, default) or 16384 (Engine::run16384)
//   --kinds LIST     generated inputs, comma separated: phi4, edge, pad, normal, uniform
//                    (default phi4,edge,pad)
//   --dir DIR        instead of --kinds: inputs DIR/A64 and DIR/B64 (raw binary64, column-major);
//                    when DIR/ref64 exists (the exact product rounded once), also its ULP score
//                    (score_spacing in Tools/common.h)
//   --cases LIST     grid widths w, 24..71 (default 34,53,68,71 for 8192, 53 for 16384)
//   --seed S         seed of the generated inputs (default 1)
//   --module PATH    product kernel code object (default: the one of the build)
//   --libraries      8192 only: also run rocBLAS DGEMM, hipBLASLt FP64 DGEMM (each usable heuristic
//                    algorithm, when built with AWE_MXFP6_HIPBLASLT) and, with AWE_MXFP6_GEMMUL8,
//                    GEMMul8 (INT8, fast mode) on the same inputs, and score the engine and them
//                    against the same reference (score_spacing in Tools/common.h): DIR/ref64 when
//                    present (the exact product of the original inputs rounded once), otherwise
//                    the reference of the case (equal to it for inputs on the grid)
//   --gemmul8-moduli LIST  moduli counts of the GEMMul8 runs (default 15)
// Reference: a GPU quantizer that shares no code with the engine (frexp, ldexp, rint) writes the
// quantized integers q as D signed 18-bit digits (D = ceil((w + 1) / 18)); rocBLAS DGEMM forms the
// 2 D - 1 digit-sum products (every partial sum is an integer below 2^53, so exact); a kernel adds
// them into a 256-bit integer and rounds once. Checks per case: all outputs bit-equal to the
// reference, the shifts equal, sampled outputs equal to a CPU computation with 256-bit integers and
// its own rounding, inputs unchanged. One JSON line per case; the exit status is 0 when every case
// passes.
#include "../engine.h"
#include "../Tools/common.h"
#include <iomanip>
#include <iostream>
#if AWE_MXFP6_HIPBLASLT
#include "../Tools/lt_dgemm.h"
#endif
#if AWE_MXFP6_GEMMUL8
#include "gemmul8.hpp"
#include <hipblas/hipblas.h>
#endif

#ifndef AWE_MXFP6_MODULE_PATH
#define AWE_MXFP6_MODULE_PATH "awe_mxfp6_modular.co"
#endif

using namespace awe_mxfp6;
using namespace awe_mxfp6::host;

// ---- GPU reference ------------------------------------------------------------------------------
// Side A: column-major n x n, element (o, g) at g n + o; side B: element (g, o) at o n + g.
template <bool SideB> __device__ inline double element(const double *x, int n, int o, int g) {
    return SideB ? x[size_t(o) * n + g] : x[size_t(g) * n + o];
}
template <bool SideB> __global__ void ref_shift(const double *x, int n, int *shift, int w) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n) {
        return;
    }
    double m = 0;
    for (int g = 0; g < n; ++g) {
        m = fmax(m, fabs(element<SideB>(x, n, o, g)));
    }
    int ex = 0;
    if (m > 0) {
        frexp(m, &ex);
        shift[o] = (w - 1) - (ex - 1);
    } else {
        shift[o] = 0;
    }
}
// Digit d of |q| (signed as q) for every element, in the storage order of x.
template <bool SideB>
__global__ void ref_digits(const double *x, int n, const int *shift, double *digits, int D) {
    const size_t cells = size_t(n) * n;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cells) {
        return;
    }
    const int o = SideB ? int(i / n) : int(i % n), g = SideB ? int(i % n) : int(i / n);
    const double v = element<SideB>(x, n, o, g);
    const double q = rint(ldexp(v, shift[o]));
    // |q| < 2^72: q = m 2^s with m < 2^63 an integer.
    const double aq = fabs(q);
    uint64_t m;
    int s = 0;
    if (aq < 0x1p63) {
        m = uint64_t(aq);
    } else {
        int e2;
        const double fr = frexp(aq, &e2);
        m = uint64_t(ldexp(fr, 53));
        s = e2 - 53;
    }
    // Digit d of |q|.
    const unsigned __int128 base = (unsigned __int128)m << s;
    for (int d = 0; d < D; ++d) {
        const int lo = 18 * d;
        const unsigned __int128 part = lo < 128 ? base >> lo : 0;
        const double digit = double(uint64_t(part) & 0x3ffff);
        digits[size_t(d) * cells + i] = q < 0 ? -digit : digit;
    }
}
struct W8 {
    uint32_t w[8];
};
// a += v 2^sh, sh < 200
__device__ inline void add_shifted(W8 &a, uint64_t v, int sh) {
    const int word = sh / 32, off = sh % 32;
    unsigned __int128 x = (unsigned __int128)v << off;
    uint64_t carry = 0;
    for (int j = word; j < 8; ++j) {
        const uint64_t s = uint64_t(a.w[j]) + uint64_t(uint32_t(x)) + carry;
        a.w[j] = uint32_t(s);
        carry = s >> 32;
        x >>= 32;
        if (!x && !carry) {
            break;
        }
    }
}
__global__ void ref_combine(const double *partials, int n, int S, const int *sa, const int *sb,
                            double *out) {
    const size_t cells = size_t(n) * n;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cells) {
        return;
    }
    W8 pos{}, neg{};
    for (int s = 0; s < S; ++s) {
        const double v = partials[size_t(s) * cells + i];
        if (v >= 0) {
            add_shifted(pos, uint64_t(v), 18 * s);
        } else {
            add_shifted(neg, uint64_t(-v), 18 * s);
        }
    }
    bool negative = false;
    for (int j = 7; j >= 0; --j) {
        if (pos.w[j] != neg.w[j]) {
            negative = neg.w[j] > pos.w[j];
            break;
        }
    }
    const W8 &big = negative ? neg : pos, &small = negative ? pos : neg;
    awe_wide::Integer<8> m{};
    uint64_t borrow = 0;
    for (int j = 0; j < 8; ++j) {
        const uint64_t rhs = uint64_t(small.w[j]) + borrow;
        m.w[j] = uint32_t(uint64_t(big.w[j]) - rhs);
        borrow = uint64_t(big.w[j]) < rhs;
    }
    out[i] = awe_word_round::to_double(m, negative, -sa[i % n] - sb[i / n]);
}

struct Reference {
    std::vector<double> c;
    std::vector<int> sa, sb;
};
static Reference gpu_reference(hipStream_t stream, const Rocblas &roc, const double *a,
                               const double *b, int n, int w) {
    const size_t cells = size_t(n) * n;
    const int D = (w + 1 + 17) / 18, S = 2 * D - 1;
    Memory sa(size_t(n) * 4), sb(size_t(n) * 4), da(size_t(D) * cells * 8),
        db(size_t(D) * cells * 8), part(size_t(S) * cells * 8), out(cells * 8);
    hipLaunchKernelGGL(ref_shift<false>, dim3(n / 256), dim3(256), 0, stream, a, n, sa.as<int>(),
                       w);
    hipLaunchKernelGGL(ref_shift<true>, dim3(n / 256), dim3(256), 0, stream, b, n, sb.as<int>(), w);
    hipLaunchKernelGGL(ref_digits<false>, dim3(unsigned(cells / 256)), dim3(256), 0, stream, a, n,
                       sa.as<int>(), da.as<double>(), D);
    hipLaunchKernelGGL(ref_digits<true>, dim3(unsigned(cells / 256)), dim3(256), 0, stream, b, n,
                       sb.as<int>(), db.as<double>(), D);
    hip_check(hipGetLastError());
    for (int s = 0; s < S; ++s) {
        bool first = true;
        for (int i = std::max(0, s - D + 1); i <= std::min(s, D - 1); ++i) {
            roc.dgemm(n, n, n, da.as<double>() + size_t(i) * cells, n,
                      db.as<double>() + size_t(s - i) * cells, n,
                      part.as<double>() + size_t(s) * cells, n, !first);
            first = false;
        }
    }
    hipLaunchKernelGGL(ref_combine, dim3(unsigned(cells / 256)), dim3(256), 0, stream,
                       part.as<double>(), n, S, sa.as<int>(), sb.as<int>(), out.as<double>());
    hip_check(hipGetLastError());
    hip_check(hipStreamSynchronize(stream));
    Reference r;
    r.c.resize(cells);
    r.sa.resize(n);
    r.sb.resize(n);
    hip_check(hipMemcpy(r.c.data(), out.p, cells * 8, hipMemcpyDeviceToHost));
    hip_check(hipMemcpy(r.sa.data(), sa.p, size_t(n) * 4, hipMemcpyDeviceToHost));
    hip_check(hipMemcpy(r.sb.data(), sb.p, size_t(n) * 4, hipMemcpyDeviceToHost));
    return r;
}

// ---- CPU samples --------------------------------------------------------------------------------
struct U256 {
    uint64_t w[4]{};
};
// a += v 2^sh; the sum stays below 2^256
static void add256(U256 &a, unsigned __int128 v, int sh) {
    const int word = sh / 64, off = sh % 64;
    uint64_t parts[3] = {uint64_t(v << off), uint64_t((v << off) >> 64), 0};
    if (off) {
        parts[2] = uint64_t(v >> (128 - off));
    }
    unsigned __int128 carry = 0;
    for (int j = 0; word + j < 4; ++j) {
        const unsigned __int128 s =
            (unsigned __int128)a.w[word + j] + (j < 3 ? parts[j] : 0) + carry;
        a.w[word + j] = uint64_t(s);
        carry = s >> 64;
    }
}
static int bit_length256(const U256 &a) {
    for (int j = 3; j >= 0; --j) {
        if (a.w[j]) {
            return 64 * j + 64 - __builtin_clzll(a.w[j]);
        }
    }
    return 0;
}
static bool bit256(const U256 &a, int i) {
    return i >= 0 && ((a.w[i / 64] >> (i % 64)) & 1);
}
// m 2^e rounded to nearest even; normal = false outside the normal range (the sample is skipped).
static double round256(const U256 &m, bool negative, int e, bool &normal) {
    const int L = bit_length256(m);
    normal = true;
    if (!L) {
        return negative ? -0.0 : 0.0;
    }
    uint64_t top = 0;
    int sh = 0;
    if (L <= 53) {
        top = m.w[0];
    } else {
        sh = L - 53;
        for (int i = 0; i < 53; ++i) {
            if (bit256(m, sh + i)) {
                top |= uint64_t(1) << i;
            }
        }
        const bool guard = bit256(m, sh - 1);
        bool sticky = false;
        for (int i = 0; i < sh - 1 && !sticky; ++i) {
            sticky = bit256(m, i);
        }
        if (guard && (sticky || (top & 1))) {
            ++top;
        }
        if (top == (uint64_t(1) << 53)) {
            top >>= 1;
            ++sh;
        }
    }
    const int exponent = L - 1 + e;
    if (exponent < -1022 || exponent > 1023) {
        normal = false;
    }
    const double r = std::ldexp(double(top), sh + e);
    return negative ? -r : r;
}
// Quantized values of one row of A or one column of B: q = m 2^s with |m| < 2^63.
struct Line {
    std::vector<int64_t> m;
    std::vector<int> s;
    int shift = 0;
};
template <class Get> static Line cpu_quantize(Get x, int n, int w) {
    Line r;
    r.m.resize(n);
    r.s.resize(n);
    double largest = 0;
    for (int g = 0; g < n; ++g) {
        largest = std::max(largest, std::fabs(x(g)));
    }
    int ex = 0;
    if (largest > 0) {
        std::frexp(largest, &ex);
    }
    r.shift = largest > 0 ? (w - 1) - (ex - 1) : 0;
    for (int g = 0; g < n; ++g) {
        const double q = std::nearbyint(std::ldexp(x(g), r.shift));
        int s = 0;
        int64_t m;
        if (std::fabs(q) < 0x1p63) {
            m = int64_t(q);
        } else {
            int e2;
            const double fr = std::frexp(q, &e2);
            m = int64_t(std::ldexp(fr, 53));
            s = e2 - 53;
        }
        r.m[g] = m;
        r.s[g] = s;
    }
    return r;
}
// Mismatches of the outputs of `count` rows and columns (0, 1, n - 1 and random ones); outputs
// outside the normal range are skipped.
static size_t cpu_samples(const std::vector<double> &A, const std::vector<double> &B,
                          const std::vector<double> &C, int n, int w, int count, size_t &checked,
                          size_t &skipped) {
    std::mt19937 rng(20261206 + w);
    std::vector<int> ri = {0, 1, n - 1}, cj = {0, 1, n - 1};
    while (int(ri.size()) < count) {
        ri.push_back(int(rng() % n));
    }
    while (int(cj.size()) < count) {
        cj.push_back(int(rng() % n));
    }
    std::vector<Line> qa(ri.size()), qb(cj.size());
#pragma omp parallel for
    for (size_t i = 0; i < ri.size(); ++i) {
        qa[i] = cpu_quantize([&](int g) { return A[size_t(g) * n + ri[i]]; }, n, w);
    }
#pragma omp parallel for
    for (size_t j = 0; j < cj.size(); ++j) {
        qb[j] = cpu_quantize([&](int g) { return B[size_t(cj[j]) * n + g]; }, n, w);
    }
    size_t bad = 0, sk = 0;
#pragma omp parallel for collapse(2) reduction(+ : bad, sk)
    for (size_t i = 0; i < ri.size(); ++i) {
        for (size_t j = 0; j < cj.size(); ++j) {
            U256 pos, neg;
            for (int g = 0; g < n; ++g) {
                const int64_t x = qa[i].m[g], y = qb[j].m[g];
                if (!x || !y) {
                    continue;
                }
                const unsigned __int128 p =
                    (unsigned __int128)(uint64_t)std::llabs(x) * (uint64_t)std::llabs(y);
                const int sh = qa[i].s[g] + qb[j].s[g];
                if ((x < 0) != (y < 0)) {
                    add256(neg, p, sh);
                } else {
                    add256(pos, p, sh);
                }
            }
            int cmp = 0;
            for (int k = 3; k >= 0 && !cmp; --k) {
                if (pos.w[k] != neg.w[k]) {
                    cmp = pos.w[k] > neg.w[k] ? 1 : -1;
                }
            }
            const U256 &big = cmp >= 0 ? pos : neg, &small = cmp >= 0 ? neg : pos;
            U256 m;
            unsigned __int128 borrow = 0;
            for (int k = 0; k < 4; ++k) {
                const unsigned __int128 rhs = (unsigned __int128)small.w[k] + borrow;
                m.w[k] = uint64_t((unsigned __int128)big.w[k] - rhs);
                borrow = (unsigned __int128)big.w[k] < rhs;
            }
            bool normal;
            const double r = round256(m, cmp < 0, -qa[i].shift - qb[j].shift, normal);
            if (!normal) {
                ++sk;
                continue;
            }
            bad += bits(r) != bits(C[size_t(cj[j]) * n + ri[i]]);
        }
    }
    checked = ri.size() * cj.size() - sk;
    skipped = sk;
    return bad;
}

// ---- Driver -------------------------------------------------------------------------------------
int main(int argc, char **argv) try {
    std::cout << std::setprecision(17);
    const int n = std::stoi(option(argc, argv, "--n", "8192"));
    require(n == 8192 || n == 16384, "--n must be 8192 or 16384");
    const std::string module = option(argc, argv, "--module", AWE_MXFP6_MODULE_PATH);
    const std::string dir = option(argc, argv, "--dir", "");
    const auto kinds = dir.empty() ? split(option(argc, argv, "--kinds", "phi4,edge,pad"), ',')
                                   : std::vector<std::string>{dir};
    const auto cases = split(option(argc, argv, "--cases", n == 8192 ? "34,53,68,71" : "53"), ',');
    const uint64_t seed = std::stoull(option(argc, argv, "--seed", "1"));
    bool libraries = false;
    for (int i = 1; i < argc; ++i) {
        libraries |= std::string(argv[i]) == "--libraries";
    }
    require(!libraries || n == 8192, "--libraries needs --n 8192");
    const auto gemmul8_moduli = split(option(argc, argv, "--gemmul8-moduli", "15"), ',');
    const size_t cells = size_t(n) * n;

    hipStream_t stream;
    hip_check(hipStreamCreate(&stream));
    Rocblas roc(stream);
    Engine engine(stream, module);
    Memory da(cells * 8), db(cells * 8), dc(cells * 8);
    std::vector<double> A, B, C(cells), after(cells), ref64;
    bool passed = true;
    for (const std::string &kind : kinds) {
        if (dir.empty()) {
            make_inputs(kind, n, seed, A, B);
        } else {
            A = read_matrix(dir + "/A64", n);
            B = read_matrix(dir + "/B64", n);
            if (std::ifstream(dir + "/ref64").good()) {
                ref64 = read_matrix(dir + "/ref64", n);
            }
        }
        hip_check(hipMemcpy(da.p, A.data(), cells * 8, hipMemcpyHostToDevice));
        hip_check(hipMemcpy(db.p, B.data(), cells * 8, hipMemcpyHostToDevice));
        for (const std::string &c : cases) {
            const int w = std::stoi(c);
            hip_check(hipMemset(dc.p, 0xff, cells * 8));
            std::cout << "{\"kind\":\"" << kind << "\",\"n\":" << n << ",\"w\":" << w;
            std::vector<SetChoice> sets;
            try {
                if (n == 8192) {
                    const Call call =
                        engine.run(da.as<double>(), db.as<double>(), dc.as<double>(), n, n, n, w);
                    sets.push_back(call.set);
                } else {
                    const auto s = engine.run16384(da.as<double>(), db.as<double>(),
                                                   dc.as<double>(), n, n, n, w);
                    sets.assign(s.begin(), s.end());
                }
            } catch (const std::exception &e) {
                std::cout << ",\"refused\":\"" << e.what() << "\",\"passed\":false}" << std::endl;
                passed = false;
                continue;
            }
            hip_check(hipMemcpy(C.data(), dc.p, cells * 8, hipMemcpyDeviceToHost));
            // The engine's shifts are those of its last 8192 block: rows and columns 8192.. for
            // 16384, whose statistics run over the full K.
            std::vector<int> sa(8192), sb(8192);
            hip_check(hipMemcpy(sa.data(), engine.shifts_a(), 8192 * 4, hipMemcpyDeviceToHost));
            hip_check(hipMemcpy(sb.data(), engine.shifts_b(), 8192 * 4, hipMemcpyDeviceToHost));

            const Reference ref =
                gpu_reference(stream, roc, da.as<double>(), db.as<double>(), n, w);
            size_t mismatch = 0, shift_mismatch = 0;
#pragma omp parallel for reduction(+ : mismatch)
            for (size_t i = 0; i < cells; ++i) {
                mismatch += bits(ref.c[i]) != bits(C[i]);
            }
            const int first = n - 8192;
            for (int i = 0; i < 8192; ++i) {
                shift_mismatch += (sa[i] != ref.sa[first + i]) + (sb[i] != ref.sb[first + i]);
            }
            size_t checked = 0, skipped = 0;
            const size_t cpu_mismatch = cpu_samples(A, B, C, n, w, 48, checked, skipped);
            bool unchanged = true;
            hip_check(hipMemcpy(after.data(), da.p, cells * 8, hipMemcpyDeviceToHost));
            unchanged &= std::memcmp(after.data(), A.data(), cells * 8) == 0;
            hip_check(hipMemcpy(after.data(), db.p, cells * 8, hipMemcpyDeviceToHost));
            unchanged &= std::memcmp(after.data(), B.data(), cells * 8) == 0;

            const bool ok = mismatch == 0 && shift_mismatch == 0 && cpu_mismatch == 0 && unchanged;
            passed &= ok;
            std::cout << ",\"sets\":[";
            for (size_t i = 0; i < sets.size(); ++i) {
                std::cout << (i ? "," : "") << "{\"set\":" << sets[i].index
                          << ",\"forms\":" << sets[i].forms << ",\"products\":" << sets[i].products
                          << ",\"need_bits\":" << sets[i].need_bits
                          << ",\"covered_bits\":" << sets[i].covered_bits << "}";
            }
            std::cout << "],\"outputs\":" << cells << ",\"mismatch_vs_reference\":" << mismatch
                      << ",\"shift_mismatch\":" << shift_mismatch << ",\"cpu_samples\":" << checked
                      << ",\"cpu_mismatch\":" << cpu_mismatch
                      << ",\"cpu_skipped_nonnormal\":" << skipped
                      << ",\"inputs_unchanged\":" << (unchanged ? "true" : "false");
            if (!ref64.empty()) {
                const Score s = score_spacing(C, ref64);
                std::cout << ",\"ref64\":{\"bit_equal\":" << s.equal << ",\"max_ulp\":" << s.max
                          << ",\"p95_ulp\":" << s.p95 << ",\"nonfinite\":" << s.nonfinite << "}";
            }
            std::cout << ",\"passed\":" << (ok ? "true" : "false") << "}" << std::endl;
            if (libraries) {
                // One line per method: its outputs against the reference of this case.
                const std::vector<double> &target = ref64.empty() ? ref.c : ref64;
                auto report = [&](const std::string &method, const std::vector<double> &out) {
                    const Score s = score_spacing(out, target);
                    std::cout << "{\"kind\":\"ULP\",\"inputs\":\"" << kind << "\",\"w\":" << w
                              << ",\"reference\":\"" << (ref64.empty() ? "case" : "ref64")
                              << "\",\"method\":\"" << method << "\",\"outputs\":" << cells
                              << ",\"bit_equal\":" << s.equal << ",\"p95_ulp\":" << s.p95
                              << ",\"max_ulp\":" << s.max << ",\"nonfinite\":" << s.nonfinite << "}"
                              << std::endl;
                };
                std::vector<double> lib(cells);
                report("engine", C);
                hip_check(hipMemset(dc.p, 0xff, cells * 8));
                roc.dgemm(n, n, n, da.as<double>(), n, db.as<double>(), n, dc.as<double>(), n);
                hip_check(hipStreamSynchronize(stream));
                hip_check(hipMemcpy(lib.data(), dc.p, cells * 8, hipMemcpyDeviceToHost));
                report("rocblas_dgemm", lib);
#if AWE_MXFP6_HIPBLASLT
                {
                    LtDgemm lt(n);
                    for (unsigned i = 0; i < lt.candidates.size(); ++i) {
                        if (lt.candidates[i].state != HIPBLAS_STATUS_SUCCESS ||
                            lt.candidates[i].workspaceSize > lt.cap) {
                            continue;
                        }
                        hip_check(hipMemset(dc.p, 0xff, cells * 8));
                        lt.run(int(i), da.as<double>(), db.as<double>(), dc.as<double>(), stream);
                        hip_check(hipStreamSynchronize(stream));
                        hip_check(hipMemcpy(lib.data(), dc.p, cells * 8, hipMemcpyDeviceToHost));
                        report("hipblaslt_dgemm_algo" + std::to_string(i), lib);
                    }
                }
#endif
#if AWE_MXFP6_GEMMUL8
                hipblasHandle_t hb;
                if (hipblasCreate(&hb) != HIPBLAS_STATUS_SUCCESS ||
                    hipblasSetStream(hb, stream) != HIPBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("hipBLAS handle");
                }
                for (const std::string &mod : gemmul8_moduli) {
                    const unsigned moduli = unsigned(std::stoi(mod));
                    Memory work(
                        gemmul8::workSize<false, gemmul8::Backend::INT8>(n, n, n, moduli));
                    const double one = 1, zero = 0;
                    hip_check(hipMemset(dc.p, 0xff, cells * 8));
                    gemmul8::gemm<double, gemmul8::Backend::INT8>(
                        hb, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &one, da.as<double>(), n,
                        db.as<double>(), n, &zero, dc.as<double>(), n, moduli, true, work.p);
                    hip_check(hipStreamSynchronize(stream));
                    hip_check(hipMemcpy(lib.data(), dc.p, cells * 8, hipMemcpyDeviceToHost));
                    report("gemmul8_int8_fast" + mod, lib);
                }
                (void)hipblasDestroy(hb);
#endif
            }
        }
    }
    std::cout << "{\"kind\":\"END\",\"passed\":" << (passed ? "true" : "false") << "}" << std::endl;
    hip_check(hipStreamDestroy(stream));
    return passed ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << "gpu_check failed: " << e.what() << '\n';
    return 2;
}
