// FP64 DGEMM through hipBLASLt, for the benchmark and the accuracy check (built with
// AWE_MXFP6_HIPBLASLT).
#pragma once
#include "../common.h"
#include <hipblaslt/hipblaslt.h>
#include <memory>
#include <stdexcept>
#include <vector>

namespace awe_mxfp6::host {
inline void lb(hipblasStatus_t s) {
    if (s != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hipBLASLt failure");
    }
}

// FP64 DGEMM through hipBLASLt: the heuristic's first eight algorithms for n x n x n.
struct LtDgemm {
    hipblasLtHandle_t h{};
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatrixLayout_t a{}, b{}, c{};
    hipblasLtMatmulPreference_t pref{};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
    std::unique_ptr<Memory> work;
    size_t cap = 64ull << 20;
    explicit LtDgemm(int n) {
        lb(hipblasLtCreate(&h));
        lb(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_64F, HIP_R_64F));
        lb(hipblasLtMatrixLayoutCreate(&a, HIP_R_64F, n, n, n));
        lb(hipblasLtMatrixLayoutCreate(&b, HIP_R_64F, n, n, n));
        lb(hipblasLtMatrixLayoutCreate(&c, HIP_R_64F, n, n, n));
        lb(hipblasLtMatmulPreferenceCreate(&pref));
        lb(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &cap, sizeof(cap)));
        candidates.resize(8);
        int returned = 0;
        lb(hipblasLtMatmulAlgoGetHeuristic(h, desc, a, b, c, c, pref, 8, candidates.data(),
                                           &returned));
        candidates.resize(returned);
        work = std::make_unique<Memory>(cap);
    }
    ~LtDgemm() {
        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatrixLayoutDestroy(a);
        hipblasLtMatrixLayoutDestroy(b);
        hipblasLtMatrixLayoutDestroy(c);
        hipblasLtMatmulDescDestroy(desc);
        hipblasLtDestroy(h);
    }
    void run(int i, const double *x, const double *y, double *z, hipStream_t s) {
        const double one = 1, zero = 0;
        lb(hipblasLtMatmul(h, desc, &one, x, a, y, b, &zero, z, c, z, c, &candidates.at(i).algo,
                           work->p, cap, s));
    }
};
} // namespace awe_mxfp6::host
