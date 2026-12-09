cmake_minimum_required(VERSION 3.21)
project(awe_mxfp6 LANGUAGES CXX)

# ROCm tools. hipcc builds the HIP executables; the ROCm clang assembles the kernel code object.
# The HIP language support of CMake is not used so the compiler arguments are passed as is.
set(AWE_HIP_ARCH "gfx950" CACHE STRING "AMD GPU architecture (MI350X)")
find_program(AWE_HIPCC hipcc HINTS "$ENV{ROCM_PATH}/bin" "$ENV{HIP_PATH}/bin" /opt/rocm/bin REQUIRED)
get_filename_component(_awe_rocm_bin "${AWE_HIPCC}" DIRECTORY)
get_filename_component(AWE_ROCM_ROOT "${_awe_rocm_bin}" DIRECTORY)
find_program(AWE_CLANG clang HINTS "${AWE_ROCM_ROOT}/llvm/bin" REQUIRED)
find_program(AWE_LLD ld.lld HINTS "${AWE_ROCM_ROOT}/llvm/bin" REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
option(AWE_MXFP6_HIPBLASLT "Link hipBLASLt into the benchmark and the check" ON)
option(AWE_MXFP6_GEMMUL8 "Build the benchmark with GEMMul8 (INT8 backend)" OFF)
set(AWE_GEMMUL8_INCLUDE_DIR "" CACHE PATH "Directory of gemmul8.hpp")
set(AWE_GEMMUL8_LIBRARY "" CACHE FILEPATH "GEMMul8 library to link")
option(AWE_ENABLE_GPU_TESTS "Register the GPU check as a test" OFF)

set(_awe_lib "${CMAKE_BINARY_DIR}/Lib")
set(_awe_bin "${CMAKE_BINARY_DIR}/Bin")
set(_awe_gen "${CMAKE_BINARY_DIR}/Kernel")
file(MAKE_DIRECTORY "${_awe_lib}" "${_awe_bin}" "${_awe_gen}")
set(_awe_src "${CMAKE_CURRENT_SOURCE_DIR}")
set(_awe_module "${_awe_lib}/awe_mxfp6_modular.co")

# Product kernel: generated from the AITER kernel in AITER/base (THIRD_PARTY.md), then assembled.
set(_awe_base "${_awe_src}/AITER/base")
set(_awe_kernel "${_awe_gen}/modular.s" "${_awe_gen}/modular_descriptor.bin"
    "${_awe_gen}/modular_note.bin")
add_custom_command(OUTPUT ${_awe_kernel}
    COMMAND "${Python3_EXECUTABLE}" "${_awe_src}/Tools/make_product_kernel.py"
        "${_awe_base}" "${_awe_gen}"
    DEPENDS "${_awe_src}/Tools/make_product_kernel.py" "${_awe_base}/modular.s"
        "${_awe_base}/modular_descriptor.bin" "${_awe_base}/modular_note.bin"
    COMMENT "Generating the MXFP6 product kernel"
    VERBATIM)
add_custom_command(OUTPUT "${_awe_module}"
    COMMAND "${AWE_CLANG}" -x assembler -target amdgcn-amd-amdhsa -mcpu=${AWE_HIP_ARCH}
        -mcode-object-version=6 -c "${_awe_gen}/modular.s" -o "${_awe_gen}/modular.o"
    COMMAND "${AWE_LLD}" -shared "${_awe_gen}/modular.o" -o "${_awe_module}"
    WORKING_DIRECTORY "${_awe_gen}"
    DEPENDS ${_awe_kernel}
    COMMENT "Assembling the MXFP6 product kernel for ${AWE_HIP_ARCH}"
    VERBATIM)
add_custom_target(awe_mxfp6_module ALL DEPENDS "${_awe_module}")

# -greedy-reverse-local-assignment changes the register allocation of the encoder and CRT kernels.
set(_awe_hip_flags -O3 -std=c++20 --offload-arch=${AWE_HIP_ARCH}
    -mllvm -greedy-reverse-local-assignment=1 -fopenmp
    "-I${_awe_src}" "-DAWE_MXFP6_MODULE_PATH=\"${_awe_module}\"")
file(GLOB _awe_headers CONFIGURE_DEPENDS "${_awe_src}/*.h" "${_awe_src}/Tools/common.h")

function(awe_hip_executable name source)
    set(_output "${_awe_bin}/${name}")
    add_custom_command(OUTPUT "${_output}"
        COMMAND "${AWE_HIPCC}" ${_awe_hip_flags} ${ARGN} "${_awe_src}/${source}"
            "-L${AWE_ROCM_ROOT}/lib" -lrocblas -o "${_output}"
        DEPENDS "${_awe_src}/${source}" ${_awe_headers} "${_awe_module}"
        COMMENT "Compiling ${name} for ${AWE_HIP_ARCH}"
        VERBATIM)
    add_custom_target(${name} ALL DEPENDS "${_output}")
    # Build the code object once, before the executables (no parallel runs of its rule).
    add_dependencies(${name} awe_mxfp6_module)
endfunction()

if(AWE_MXFP6_GEMMUL8)
    if(NOT AWE_GEMMUL8_INCLUDE_DIR OR NOT AWE_GEMMUL8_LIBRARY)
        message(FATAL_ERROR
            "AWE_MXFP6_GEMMUL8 needs AWE_GEMMUL8_INCLUDE_DIR and AWE_GEMMUL8_LIBRARY")
    endif()
    set(_awe_gemmul8 -DAWE_MXFP6_GEMMUL8=1 "-I${AWE_GEMMUL8_INCLUDE_DIR}" "${AWE_GEMMUL8_LIBRARY}"
        -lhipblas)
endif()
if(AWE_MXFP6_HIPBLASLT)
    set(_awe_hipblaslt -DAWE_MXFP6_HIPBLASLT=1 -lhipblaslt)
endif()
awe_hip_executable(awe_mxfp6_check Tests/gpu_check.hip ${_awe_gemmul8} ${_awe_hipblaslt})
awe_hip_executable(awe_mxfp6_bench Tools/bench.hip ${_awe_gemmul8} ${_awe_hipblaslt})

# CPU test of the table, the sets, the residue update and the CRT; needs no GPU or ROCm headers.
add_executable(awe_mxfp6_host_test Tests/host_exact_test.cpp)
target_compile_features(awe_mxfp6_host_test PRIVATE cxx_std_20)
target_include_directories(awe_mxfp6_host_test PRIVATE "${_awe_src}")
set_target_properties(awe_mxfp6_host_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_awe_bin}")

include(CTest)
if(BUILD_TESTING)
    add_test(NAME mxfp6_host_exact COMMAND awe_mxfp6_host_test)
    set_tests_properties(mxfp6_host_exact PROPERTIES LABELS cpu)
endif()
if(BUILD_TESTING AND AWE_ENABLE_GPU_TESTS)
    add_test(NAME mxfp6_gpu_check COMMAND "${_awe_bin}/awe_mxfp6_check")
    set_tests_properties(mxfp6_gpu_check PROPERTIES LABELS gpu TIMEOUT 3600)
    add_test(NAME mxfp6_gpu_check_16384
        COMMAND "${_awe_bin}/awe_mxfp6_check" --n 16384 --kinds phi4)
    set_tests_properties(mxfp6_gpu_check_16384 PROPERTIES LABELS gpu TIMEOUT 3600)
endif()
