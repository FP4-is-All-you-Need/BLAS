// Timing of the engine against rocBLAS DGEMM and, when built with AWE_MXFP6_HIPBLASLT, the fastest
// of eight hipBLASLt FP64 DGEMM heuristics and, when built with AWE_MXFP6_GEMMUL8, GEMMul8 (INT8
// backend, fast mode, --gemmul8-moduli M, default 15) on the same inputs and stream.
//   --n N            8192 (Engine::run, default) or 16384 (Engine::run16384)
//   --kind NAME      generated inputs: uniform, normal (default), phi4, edge or pad
//   --dir DIR        instead of --kind: inputs DIR/A64 and DIR/B64 (raw binary64, column-major)
//   --seed S         seed of the generated inputs (default 1)
//   --w W            grid width of the engine, 24..71 (default 53)
//   --warmup N       calls before each window (default 3)
//   --window S       seconds of one window (default 1); at least 3 calls
//   --rounds R       rounds of the arm rotations (default 3)
//   --module PATH    product kernel code object (default: the one of the build)
// Each call is timed with stream events. A window reports the median of its calls; each arm reports
// the median of its windows. Each round runs every rotation of the arm order (for three arms
// (1 2 3), (2 3 1), (3 1 2)) so no arm is always first or last. One JSON line per window and per
// arm.
#include "../engine.h"
#include "common.h"
#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#if AWE_MXFP6_GEMMUL8
#include "gemmul8.hpp"
#include <hipblas/hipblas.h>
#endif
#if AWE_MXFP6_HIPBLASLT
#include "lt_dgemm.h"
#endif

#ifndef AWE_MXFP6_MODULE_PATH
#define AWE_MXFP6_MODULE_PATH "awe_mxfp6_modular.co"
#endif

using namespace awe_mxfp6;
using namespace awe_mxfp6::host;


struct Arm {
    std::string name;
    std::function<void()> call;
    std::vector<double> windows;
};

int main(int argc, char **argv) try {
    std::cout << std::setprecision(6);
    const int n = std::stoi(option(argc, argv, "--n", "8192"));
    require(n == 8192 || n == 16384, "--n must be 8192 or 16384");
    const std::string module = option(argc, argv, "--module", AWE_MXFP6_MODULE_PATH);
    const std::string dir = option(argc, argv, "--dir", "");
    const std::string kind = option(argc, argv, "--kind", "normal");
    const uint64_t seed = std::stoull(option(argc, argv, "--seed", "1"));
    const int w = std::stoi(option(argc, argv, "--w", "53"));
    const int warmup = std::stoi(option(argc, argv, "--warmup", "3"));
    const double window = std::stod(option(argc, argv, "--window", "1"));
    const int rounds = std::stoi(option(argc, argv, "--rounds", "3"));
    const size_t cells = size_t(n) * n;

    hipStream_t stream;
    hip_check(hipStreamCreate(&stream));
    std::vector<double> A, B;
    if (dir.empty()) {
        make_inputs(kind, n, seed, A, B);
    } else {
        A = read_matrix(dir + "/A64", n);
        B = read_matrix(dir + "/B64", n);
    }
    Memory da(cells * 8), db(cells * 8), dc(cells * 8);
    hip_check(hipMemcpy(da.p, A.data(), cells * 8, hipMemcpyHostToDevice));
    hip_check(hipMemcpy(db.p, B.data(), cells * 8, hipMemcpyHostToDevice));
    const double *a = da.as<double>(), *b = db.as<double>();
    double *c = dc.as<double>();

    Engine engine(stream, module);
    Rocblas roc(stream);
    Call last{};
    std::array<SetChoice, 4> last16{};
    std::vector<Arm> arms;
    arms.push_back({"engine", [&] {
                        if (n == 8192) {
                            last = engine.run(a, b, c, n, n, n, w);
                        } else {
                            last16 = engine.run16384(a, b, c, n, n, n, w);
                        }
                    }});
    arms.push_back({"rocblas_dgemm", [&] { roc.dgemm(n, n, n, a, n, b, n, c, n); }});
#if AWE_MXFP6_HIPBLASLT
    // The fastest usable heuristic algorithm by the median of 5 calls after 3 warm-up calls.
    LtDgemm lt(n);
    int lt_best = -1;
    {
        hipEvent_t s0, s1;
        hip_check(hipEventCreate(&s0));
        hip_check(hipEventCreate(&s1));
        double best = INFINITY;
        for (unsigned i = 0; i < lt.candidates.size(); ++i) {
            if (lt.candidates[i].state != HIPBLAS_STATUS_SUCCESS ||
                lt.candidates[i].workspaceSize > lt.cap) {
                continue;
            }
            std::vector<double> ms;
            for (int j = 0; j < 8; ++j) {
                hip_check(hipEventRecord(s0, stream));
                lt.run(int(i), a, b, c, stream);
                hip_check(hipEventRecord(s1, stream));
                hip_check(hipEventSynchronize(s1));
                float t = 0;
                hip_check(hipEventElapsedTime(&t, s0, s1));
                if (j >= 3) {
                    ms.push_back(t);
                }
            }
            if (median(ms) < best) {
                best = median(ms);
                lt_best = int(i);
            }
        }
        hip_check(hipEventDestroy(s0));
        hip_check(hipEventDestroy(s1));
    }
    require(lt_best >= 0, "no usable hipBLASLt algorithm");
    arms.push_back({"hipblaslt_dgemm_algo" + std::to_string(lt_best),
                    [&] { lt.run(lt_best, a, b, c, stream); }});
#endif
#if AWE_MXFP6_GEMMUL8
    hipblasHandle_t hb;
    if (hipblasCreate(&hb) != HIPBLAS_STATUS_SUCCESS ||
        hipblasSetStream(hb, stream) != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hipBLAS handle");
    }
    const unsigned moduli = unsigned(std::stoi(option(argc, argv, "--gemmul8-moduli", "15")));
    const size_t work_bytes = gemmul8::workSize<false, gemmul8::Backend::INT8>(n, n, n, moduli);
    Memory work(work_bytes);
    arms.push_back({"gemmul8_int8_fast" + std::to_string(moduli), [&] {
                        const double one = 1, zero = 0;
                        gemmul8::gemm<double, gemmul8::Backend::INT8>(
                            hb, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &one, a, n, b, n, &zero, c, n,
                            moduli, true, work.p);
                    }});
#endif
    std::cout << "{\"kind\":\"ENV\",\"n\":" << n << ",\"inputs\":\"" << (dir.empty() ? kind : dir)
              << "\",\"w\":" << w << ",\"kernel_rounds\":" << engine.kernel_rounds()
              << ",\"arms\":" << arms.size() << "}" << std::endl;

    hipEvent_t e0, e1;
    hip_check(hipEventCreate(&e0));
    hip_check(hipEventCreate(&e1));
    using Clock = std::chrono::steady_clock;
    const size_t count = arms.size();
    std::vector<Timings> stages; // stage times of every timed 8192 engine call
    for (int r = 0; r < rounds; ++r) {
        for (size_t start = 0; start < count; ++start) {
            for (size_t i = 0; i < count; ++i) {
                Arm &arm = arms[(start + i) % count];
                for (int j = 0; j < warmup; ++j) {
                    arm.call();
                }
                hip_check(hipStreamSynchronize(stream));
                std::vector<double> ms;
                const auto t0 = Clock::now();
                while (ms.size() < 3 ||
                       std::chrono::duration<double>(Clock::now() - t0).count() < window) {
                    hip_check(hipEventRecord(e0, stream));
                    arm.call();
                    hip_check(hipEventRecord(e1, stream));
                    hip_check(hipEventSynchronize(e1));
                    if (n == 8192 && &arm == &arms[0]) {
                        stages.push_back(last.ms);
                    }
                    float t = 0;
                    hip_check(hipEventElapsedTime(&t, e0, e1));
                    ms.push_back(t);
                }
                const double m = median(ms);
                arm.windows.push_back(m);
                std::cout << "{\"kind\":\"WINDOW\",\"arm\":\"" << arm.name
                          << "\",\"calls\":" << ms.size() << ",\"median_ms\":" << m << "}"
                          << std::endl;
            }
        }
    }
    const double flop = 2.0 * double(n) * n * n;
    for (const Arm &arm : arms) {
        const double m = median(arm.windows);
        std::cout << "{\"kind\":\"ARM\",\"arm\":\"" << arm.name
                  << "\",\"windows\":" << arm.windows.size() << ",\"median_ms\":" << m
                  << ",\"tflops\":" << flop / (m * 1e-3) / 1e12 << "}" << std::endl;
    }
    // The set of the last engine call (per 8192 block for 16384) and, for 8192, the stage times of
    // the timed engine call with the median total time.
    if (n == 8192) {
        std::sort(stages.begin(), stages.end(),
                  [](const Timings &x, const Timings &y) { return x.total < y.total; });
        const Timings &t = stages[stages.size() / 2];
        const SetChoice &s = last.set;
        std::cout << "{\"kind\":\"ENGINE\",\"set\":" << s.index << ",\"forms\":" << s.forms
                  << ",\"products\":" << s.products << ",\"records\":" << s.records
                  << ",\"need_bits\":" << s.need_bits << ",\"covered_bits\":" << s.covered_bits
                  << ",\"median_call_ms\":{\"stats\":" << t.stats << ",\"encode\":" << t.encode
                  << ",\"products\":" << t.products << ",\"crt\":" << t.crt
                  << ",\"total\":" << t.total << "},\"calls\":" << stages.size() << "}"
                  << std::endl;
    } else {
        for (int k = 0; k < 4; ++k) {
            const SetChoice &s = last16[k];
            std::cout << "{\"kind\":\"ENGINE\",\"block\":" << k << ",\"set\":" << s.index
                      << ",\"forms\":" << s.forms << ",\"products_per_half\":" << s.products
                      << ",\"need_bits\":" << s.need_bits << ",\"covered_bits\":" << s.covered_bits
                      << "}" << std::endl;
        }
    }
#if AWE_MXFP6_GEMMUL8
    (void)hipblasDestroy(hb);
#endif
    hip_check(hipEventDestroy(e0));
    hip_check(hipEventDestroy(e1));
    hip_check(hipStreamDestroy(stream));
    return 0;
} catch (const std::exception &e) {
    std::cerr << "bench failed: " << e.what() << '\n';
    return 2;
}
