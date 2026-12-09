#pragma once
// Host helpers shared by the check and the benchmark: rocBLAS, options, deterministic inputs,
// reading matrices from files, ULP distances.
#include "../common.h"
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace awe_mxfp6::host {

inline void rocblas_check(rocblas_status s) {
    if (s != rocblas_status_success) {
        throw std::runtime_error("rocBLAS failure");
    }
}

// rocBLAS DGEMM C = A B, column-major, on one stream.
struct Rocblas {
    rocblas_handle h{};
    explicit Rocblas(hipStream_t stream) {
        rocblas_check(rocblas_create_handle(&h));
        rocblas_check(rocblas_set_stream(h, stream));
        rocblas_check(rocblas_set_pointer_mode(h, rocblas_pointer_mode_host));
    }
    ~Rocblas() {
        (void)rocblas_destroy_handle(h);
    }
    Rocblas(const Rocblas &) = delete;
    Rocblas &operator=(const Rocblas &) = delete;
    void dgemm(int m, int n, int k, const double *a, int lda, const double *b, int ldb, double *c,
               int ldc, bool accumulate = false) const {
        const double one = 1, zero = 0;
        rocblas_check(rocblas_dgemm(h, rocblas_operation_none, rocblas_operation_none, m, n, k,
                                    &one, a, lda, b, ldb, accumulate ? &one : &zero, c, ldc));
    }
};

inline uint64_t bits(double x) {
    uint64_t r;
    std::memcpy(&r, &x, 8);
    return r;
}

inline std::string option(int argc, char **argv, const std::string &flag,
                          const std::string &fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == flag) {
            return argv[i + 1];
        }
    }
    return fallback;
}

inline std::vector<std::string> split(const std::string &s, char separator) {
    std::vector<std::string> out;
    std::stringstream in(s);
    std::string item;
    while (std::getline(in, item, separator)) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

// Median; the mean of the two middle values for an even count.
inline double median(std::vector<double> v) {
    require(!v.empty(), "median of no values");
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

// n x n binary64 matrix, column-major, from a raw file.
inline std::vector<double> read_matrix(const std::string &path, int n) {
    std::vector<double> v(size_t(n) * n);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(v.data()), std::streamsize(v.size() * 8))) {
        throw std::runtime_error("cannot read " + path);
    }
    return v;
}

// Deterministic n x n inputs A and B (column-major). Column j of A and of B uses its own
// generator, so the values do not depend on the thread count.
//   uniform: multiples of 2^-52 in [-1, 1) (53-bit values);
//   normal:  standard normal;
//   phi4:    (u - 1/2) exp(4 z), magnitudes over many binades;
//   edge:    exponents drifting along K, subnormal rows, zero rows and columns, signed zeros, powers
//            of two and halfway values;
//   pad:     300 x 5000 times 5000 x 200 inside zero padding.
inline void make_inputs(const std::string &kind, int n, uint64_t seed, std::vector<double> &a,
                        std::vector<double> &b) {
    require(kind == "uniform" || kind == "normal" || kind == "phi4" || kind == "edge" ||
                kind == "pad",
            "input kind: uniform, normal, phi4, edge or pad");
    a.assign(size_t(n) * n, 0.0);
    b.assign(size_t(n) * n, 0.0);
#pragma omp parallel for
    for (int col = 0; col < n; ++col) {
        std::mt19937_64 rng(seed * 0x9e3779b97f4a7c15ull + uint64_t(col) * 0x2545f4914f6cdd1dull +
                            kind.size());
        std::uniform_real_distribution<double> u(0, 1);
        std::normal_distribution<double> z(0, 1);
        for (int row = 0; row < n; ++row) {
            // A: (row, k = col); B: (k = row, col)
            double x = 0, y = 0;
            if (kind == "uniform") { // multiples of 2^-52 in [-1, 1)
                x = 2 * (double(rng() >> 11) * 0x1p-53) - 1;
                y = 2 * (double(rng() >> 11) * 0x1p-53) - 1;
            } else if (kind == "normal") {
                x = z(rng);
                y = z(rng);
            } else if (kind == "phi4") {
                x = (u(rng) - 0.5) * std::exp(4 * z(rng));
                y = (u(rng) - 0.5) * std::exp(4 * z(rng));
            } else if (kind == "edge") {
                const int ea = (row % 97) * 7 - 300 + (col / 512) * (row % 5);
                const int eb = (col % 89) * 5 - 200;
                x = std::ldexp(u(rng) - 0.5, ea + int(z(rng) * 6));
                y = std::ldexp(u(rng) - 0.5, eb + int(z(rng) * 6));
                if (row % 1024 == 5) {
                    x = std::ldexp(u(rng) - 0.5, -1060); // subnormal row of A
                }
                if (row % 1024 == 9) {
                    x = 0; // zero row of A
                }
                if (col % 1024 == 7) {
                    y = (row % 2) ? -0.0 : 0.0; // zero column of B
                }
                if (row % 1024 == 11) {
                    x = std::ldexp(1.0 + double(col % 3) * 0x1p-52, (col % 64) - 32);
                }
                if (col % 1024 == 13) {
                    y = (row % 4 == 0) ? std::ldexp(3.0, 40) : std::ldexp(u(rng) - 0.5, -20);
                }
                if (u(rng) < 0.01) {
                    x = -0.0;
                }
            } else {
                x = (row < 300 && col < 5000) ? (u(rng) - 0.5) * std::exp(2 * z(rng)) : 0.0;
                y = (row < 5000 && col < 200) ? (u(rng) - 0.5) * std::exp(2 * z(rng)) : 0.0;
            }
            a[size_t(col) * n + row] = x;
            b[size_t(col) * n + row] = y;
        }
    }
}

struct Score {
    size_t equal = 0, nonfinite = 0;
    uint64_t max = 0, p95 = 0;
};

// ULP error in units of the spacing of binary64 values in the binade of the reference r:
// |c - r| / 2^(max(e, -1022) - 52), r = m 2^e with 1 <= |m| < 2. The difference is formed in long
// double. Bit-equal outputs, the largest and the 95th-percentile error (rounded up to an integer).
inline Score score_spacing(const std::vector<double> &c, const std::vector<double> &r) {
    require(c.size() == r.size() && !c.empty(), "score sizes");
    std::vector<uint64_t> e(c.size());
    size_t equal = 0, nonfinite = 0;
    uint64_t mx = 0;
#pragma omp parallel for reduction(+ : equal, nonfinite) reduction(max : mx)
    for (size_t i = 0; i < c.size(); ++i) {
        const bool finite = std::isfinite(c[i]) && std::isfinite(r[i]);
        uint64_t u = ~uint64_t(0);
        if (finite) {
            const int exponent = r[i] == 0 ? -1022 : std::max(std::ilogb(r[i]), -1022);
            const long double d = std::fabs((long double)c[i] - (long double)r[i]);
            const long double units = std::ceil(std::ldexp(d, 52 - exponent));
            u = units >= 1.8e19L ? ~uint64_t(0) : uint64_t(units);
        }
        e[i] = u;
        equal += bits(c[i]) == bits(r[i]);
        nonfinite += !finite;
        mx = std::max(mx, e[i]);
    }
    const size_t rank = (c.size() * 95 + 99) / 100; // 1-based
    std::nth_element(e.begin(), e.begin() + (rank - 1), e.end());
    return {equal, nonfinite, mx, e[rank - 1]};
}

} // namespace awe_mxfp6::host
