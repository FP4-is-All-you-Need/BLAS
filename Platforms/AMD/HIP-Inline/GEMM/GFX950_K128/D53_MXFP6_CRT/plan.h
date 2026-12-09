#pragma once
// The interface of release v1.1.2: C = A B for M = N = K = 8192 with every row of A and column of
// B on a 53-bit grid. It calls Engine::run (engine.h) with w = 53.
#include "engine.h"
#include <string>

namespace awe_mxfp6 {

class Dgemm8192 {
    Engine engine_;

  public:
    Dgemm8192(hipStream_t stream, const std::string &module_path) : engine_(stream, module_path) {}

    static constexpr int m() {
        return Engine::n();
    }
    static constexpr int n() {
        return Engine::n();
    }
    static constexpr int k() {
        return Engine::n();
    }

    // lda, ldb, ldc >= 8192. All work is enqueued on the construction stream; the call
    // returns after the stream completes.
    Timings run(const double *a, const double *b, double *c, int lda, int ldb, int ldc) {
        return engine_.run(a, b, c, lda, ldb, ldc, 53).ms;
    }
};

} // namespace awe_mxfp6
