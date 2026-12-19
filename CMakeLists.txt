cmake_minimum_required(VERSION 3.25)
project(inference-engine-gfx900 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -Wpedantic)
find_package(Threads REQUIRED)

add_library(gfx900-gguf STATIC src/gguf.cpp)
target_compile_features(gfx900-gguf PUBLIC cxx_std_20)
target_include_directories(gfx900-gguf PUBLIC src)

add_library(gfx900-monitor STATIC src/monitor.cpp)
target_compile_features(gfx900-monitor PUBLIC cxx_std_20)
target_include_directories(gfx900-monitor PUBLIC src)
target_link_libraries(gfx900-monitor PUBLIC Threads::Threads)

add_executable(gfx900-inspect src/inspect.cpp)
target_link_libraries(gfx900-inspect PRIVATE gfx900-gguf)

add_library(gfx900-embeddings STATIC src/ngram.cpp src/token_embedding.cpp)
target_link_libraries(gfx900-embeddings PUBLIC gfx900-gguf)
target_compile_options(gfx900-embeddings PRIVATE -mf16c)

add_library(gfx900-vision STATIC src/vision_image.cpp)
target_link_libraries(gfx900-vision PUBLIC gfx900-gguf)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(WEBP IMPORTED_TARGET libwebp)
endif()
if(WEBP_FOUND)
    target_compile_definitions(gfx900-vision PRIVATE GFX900_WEBP)
    target_link_libraries(gfx900-vision PRIVATE PkgConfig::WEBP)
endif()

set(GFX900_LLAMA_CPP "" CACHE PATH "Pinned llama.cpp checkout with a CPU ggml build")
set(GFX900_ROCM_SDK "" CACHE PATH "ROCm SDK development root for the optional HIP expert path")
if(GFX900_LLAMA_CPP)
    add_library(gfx900-tokenizer STATIC src/tokenizer.cpp
        "${GFX900_LLAMA_CPP}/src/unicode.cpp" "${GFX900_LLAMA_CPP}/src/unicode-data.cpp")
    # Pinned upstream has an unused helper and triggers GCC's std::regex warning under ASan.
    set_source_files_properties("${GFX900_LLAMA_CPP}/src/unicode.cpp"
        PROPERTIES COMPILE_OPTIONS "-Wno-unused-function;$<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>")
    target_include_directories(gfx900-tokenizer PRIVATE "${GFX900_LLAMA_CPP}/src")
    target_link_libraries(gfx900-tokenizer PUBLIC gfx900-gguf)

    target_sources(gfx900-vision PRIVATE src/vision_patch.cpp src/vision_block.cpp src/vision_encoder.cpp
        src/vision_decode.cpp src/hip_vision.cpp)
    target_include_directories(gfx900-vision PRIVATE "${GFX900_LLAMA_CPP}/ggml/include")
    target_include_directories(gfx900-vision SYSTEM PRIVATE "${GFX900_LLAMA_CPP}/vendor/stb")
    target_link_libraries(gfx900-vision PRIVATE
        "${GFX900_LLAMA_CPP}/build/bin/libggml-cpu.so" "${GFX900_LLAMA_CPP}/build/bin/libggml-base.so")

    # hip_experts.cpp compiles to a throwing stub without GFX900_HIP, so the class and
    # its symbols exist in every build and --hip fails loudly on CPU-only binaries.
    add_library(gfx900-text STATIC src/linear_layer.cpp src/delta_net.cpp src/moe.cpp src/cpu_matvec.cpp
        src/ple.cpp src/text_layers.cpp src/hyper_connection.cpp src/sparse_indexer.cpp src/sparse_attention.cpp
        src/sparse_layer.cpp src/logit_head.cpp src/text_model.cpp src/hip_experts.cpp src/hip_fast.cpp)
    target_include_directories(gfx900-text PRIVATE "${GFX900_LLAMA_CPP}/ggml/include")
    target_compile_options(gfx900-text PRIVATE -mfma -ffp-contract=off)
    target_link_libraries(gfx900-text PUBLIC gfx900-embeddings PRIVATE
        "${GFX900_LLAMA_CPP}/build/bin/libggml-cpu.so" "${GFX900_LLAMA_CPP}/build/bin/libggml-base.so")

    # OpenMP parallelizes dense CPU rows, DeltaNet heads and routed MoE experts.
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(gfx900-text PRIVATE OpenMP::OpenMP_CXX)
    endif()

    if(GFX900_ROCM_SDK)
        # Kernel object with the SDK clang++ and the flags validated in
        # tools/reference/VEGA.md; host g++ compiles hip_experts.cpp against the SDK headers.
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hip_iq3_xxs.o"
            COMMAND "${GFX900_ROCM_SDK}/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror
                --offload-arch=gfx900 "--rocm-path=${GFX900_ROCM_SDK}" -x hip
                -isystem "${GFX900_LLAMA_CPP}/ggml/src"
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_iq3_xxs.hip"
                -o "${CMAKE_CURRENT_BINARY_DIR}/hip_iq3_xxs.o"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_iq3_xxs.hip"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_iq3_xxs.hpp"
                "${GFX900_LLAMA_CPP}/ggml/src/ggml-common.h"
            VERBATIM)
        target_sources(gfx900-text PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/hip_iq3_xxs.o")
        target_compile_definitions(gfx900-text PRIVATE GFX900_HIP)
        target_include_directories(gfx900-text SYSTEM PRIVATE "${GFX900_ROCM_SDK}/include")
        set_source_files_properties(src/hip_experts.cpp PROPERTIES COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__")
        target_link_libraries(gfx900-text PRIVATE "${GFX900_ROCM_SDK}/lib/libamdhip64.so"
            "${GFX900_ROCM_SDK}/lib/librocblas.so"
            "-Wl,-rpath-link,${GFX900_ROCM_SDK}/lib")

        # Same validated kernel recipe for the Q6_K output head; the probe matched
        # the pinned CPU dot product bit for bit on Debian (2,234,880 logits).
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hip_q6_head.o"
            COMMAND "${GFX900_ROCM_SDK}/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror
                --offload-arch=gfx900 "--rocm-path=${GFX900_ROCM_SDK}" -x hip
                -isystem "${GFX900_LLAMA_CPP}/ggml/src"
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_q6_head.hip"
                -o "${CMAKE_CURRENT_BINARY_DIR}/hip_q6_head.o"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_q6_head.hip"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_q6_head.hpp"
                "${GFX900_LLAMA_CPP}/ggml/src/ggml-common.h"
            VERBATIM)
        target_sources(gfx900-text PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/hip_q6_head.o")

        # Same validated kernel recipe for the Q8_0 vision projections; host g++
        # compiles hip_vision.cpp against the SDK headers.
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hip_q8_vision.o"
            COMMAND "${GFX900_ROCM_SDK}/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror
                --offload-arch=gfx900 "--rocm-path=${GFX900_ROCM_SDK}" -x hip
                -isystem "${GFX900_LLAMA_CPP}/ggml/src"
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_q8_vision.hip"
                -o "${CMAKE_CURRENT_BINARY_DIR}/hip_q8_vision.o"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_q8_vision.hip"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_q8_vision.hpp"
                "${GFX900_LLAMA_CPP}/ggml/src/ggml-common.h"
            VERBATIM)
        target_sources(gfx900-vision PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/hip_q8_vision.o")
        target_compile_definitions(gfx900-vision PRIVATE GFX900_HIP)
        target_include_directories(gfx900-vision SYSTEM PRIVATE "${GFX900_ROCM_SDK}/include")
        set_source_files_properties(src/hip_vision.cpp PROPERTIES COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__")
        target_link_libraries(gfx900-vision PRIVATE "${GFX900_ROCM_SDK}/lib/libamdhip64.so"
            "-Wl,-rpath-link,${GFX900_ROCM_SDK}/lib")
    endif()

    # Generation shared by the CLI and the server: chat profile, end-of-generation
    # controls and the greedy loop, so both keep the same token order and timings.
    add_library(gfx900-chat STATIC src/chat.cpp)
    target_link_libraries(gfx900-chat PUBLIC gfx900-text gfx900-tokenizer)

    add_executable(gfx900-generate src/generate.cpp)
    target_include_directories(gfx900-generate SYSTEM PRIVATE "${GFX900_LLAMA_CPP}/vendor/stb")
    target_link_libraries(gfx900-generate PRIVATE gfx900-chat gfx900-vision)

    # OpenAI-compatible text server; vendored cpp-httplib and nlohmann/json come
    # from the pinned llama.cpp checkout. No libllama and no mtmd.
    set(GFX900_MONITOR_UI_HPP "${CMAKE_CURRENT_BINARY_DIR}/generated/monitor_ui.hpp")
    add_custom_command(
        OUTPUT "${GFX900_MONITOR_UI_HPP}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tools/monitor/index.html"
            "-DOUTPUT=${GFX900_MONITOR_UI_HPP}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_file.cmake"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/monitor/index.html"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_file.cmake"
        VERBATIM)
    add_executable(gfx900-server src/server.cpp src/openai_chat.cpp src/vision_service.cpp "${GFX900_MONITOR_UI_HPP}")
    target_include_directories(gfx900-server PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
        "${GFX900_LLAMA_CPP}/vendor/cpp-httplib"
        "${GFX900_LLAMA_CPP}/vendor")
    target_sources(gfx900-server PRIVATE "${GFX900_LLAMA_CPP}/vendor/cpp-httplib/httplib.cpp")
    target_link_libraries(gfx900-server PRIVATE gfx900-chat gfx900-monitor gfx900-vision)

    if(GFX900_ROCM_SDK)
        # Fast mode: native Wave64 GEMV and layer kernels (no bit parity with the CPU oracle).
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_kernels.o"
            COMMAND "${GFX900_ROCM_SDK}/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror
                --offload-arch=gfx900 "--rocm-path=${GFX900_ROCM_SDK}" -x hip
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_kernels.hip"
                -o "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_kernels.o"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_kernels.hip"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_kernels.hpp"
            VERBATIM)
        target_sources(gfx900-text PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_kernels.o")
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_ops.o"
            COMMAND "${GFX900_ROCM_SDK}/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror
                --offload-arch=gfx900 "--rocm-path=${GFX900_ROCM_SDK}" -x hip
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_ops.hip"
                -o "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_ops.o"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_ops.hip"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_kernels.hpp"
            VERBATIM)
        target_sources(gfx900-text PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_ops.o")
        add_custom_command(
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_iq.o"
            COMMAND "${GFX900_ROCM_SDK}/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror
                --offload-arch=gfx900 "--rocm-path=${GFX900_ROCM_SDK}" -x hip
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_iq.hip"
                -o "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_iq.o"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_iq.hip"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_iq.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_fast_pack.hpp"
            VERBATIM)
        target_sources(gfx900-text PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/hip_fast_iq.o" src/hip_fast_iq_tables.cpp)
        set_source_files_properties(src/hip_fast_iq_tables.cpp PROPERTIES
            COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__"
            INCLUDE_DIRECTORIES "${GFX900_LLAMA_CPP}/ggml/src"
            COMPILE_OPTIONS "-Wno-unused-const-variable;-Wno-unused-variable")
        set_source_files_properties(src/hip_fast.cpp PROPERTIES COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__")

        add_executable(gfx900-fast-verify tools/fast_verify.cpp)
        target_compile_definitions(gfx900-fast-verify PRIVATE __HIP_PLATFORM_AMD__)
        target_include_directories(gfx900-fast-verify SYSTEM PRIVATE "${GFX900_ROCM_SDK}/include"
            "${GFX900_LLAMA_CPP}/ggml/include")
        target_link_libraries(gfx900-fast-verify PRIVATE gfx900-chat "${GFX900_ROCM_SDK}/lib/libamdhip64.so"
            "${GFX900_ROCM_SDK}/lib/librocblas.so"
            "-Wl,-rpath-link,${GFX900_ROCM_SDK}/lib")
        if(OpenMP_CXX_FOUND)
            target_link_libraries(gfx900-fast-verify PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(gguf-test tests/gguf.cpp)
    target_link_libraries(gguf-test PRIVATE gfx900-embeddings)
    add_test(NAME gguf-reader COMMAND gguf-test)

    add_executable(monitor-test tests/monitor.cpp)
    target_link_libraries(monitor-test PRIVATE gfx900-monitor)
    add_test(NAME monitor-metrics COMMAND monitor-test)

    add_executable(gfx900-check-embeddings tests/reference_embeddings.cpp)
    target_link_libraries(gfx900-check-embeddings PRIVATE gfx900-embeddings)

    if(TARGET gfx900-text)
        add_executable(gfx900-check-tokenizer tests/reference_tokenizer.cpp)
        target_link_libraries(gfx900-check-tokenizer PRIVATE gfx900-tokenizer)

        add_executable(gfx900-check-hyper-connection tests/reference_hyper_connection.cpp)
        target_link_libraries(gfx900-check-hyper-connection PRIVATE gfx900-text)

        add_executable(gfx900-check-layer0 tests/reference_layer0.cpp)
        target_link_libraries(gfx900-check-layer0 PRIVATE gfx900-text)

        add_executable(gfx900-check-layer1 tests/reference_layer1.cpp)
        target_link_libraries(gfx900-check-layer1 PRIVATE gfx900-text)

        add_executable(gfx900-check-layer2 tests/reference_layer2.cpp)
        target_link_libraries(gfx900-check-layer2 PRIVATE gfx900-text)

        add_executable(gfx900-check-sparse tests/reference_sparse.cpp)
        target_link_libraries(gfx900-check-sparse PRIVATE gfx900-text)

        add_executable(gfx900-check-mixed-sparse tests/reference_mixed_sparse.cpp)
        target_link_libraries(gfx900-check-mixed-sparse PRIVATE gfx900-text)

        add_executable(gfx900-check-mixed tests/reference_mixed.cpp)
        target_link_libraries(gfx900-check-mixed PRIVATE gfx900-text gfx900-vision)

        add_executable(gfx900-check-trunk tests/reference_trunk.cpp)
        target_link_libraries(gfx900-check-trunk PRIVATE gfx900-text)

        add_executable(gfx900-check-head tests/reference_head.cpp)
        target_link_libraries(gfx900-check-head PRIVATE gfx900-text)

        add_executable(openai-chat-test tests/openai_chat.cpp src/openai_chat.cpp)
        target_include_directories(openai-chat-test PRIVATE "${GFX900_LLAMA_CPP}/vendor")
        target_link_libraries(openai-chat-test PRIVATE gfx900-chat gfx900-vision)
        add_test(NAME openai-chat COMMAND openai-chat-test)
    endif()
endif()
