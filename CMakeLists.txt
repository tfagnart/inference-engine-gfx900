cmake_minimum_required(VERSION 3.25)
project(inference-engine-gfx900 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -Wpedantic)

add_library(gfx900-gguf STATIC src/gguf.cpp)
target_compile_features(gfx900-gguf PUBLIC cxx_std_20)
target_include_directories(gfx900-gguf PUBLIC src)

add_executable(gfx900-inspect src/inspect.cpp)
target_link_libraries(gfx900-inspect PRIVATE gfx900-gguf)

add_library(gfx900-embeddings STATIC src/ngram.cpp src/token_embedding.cpp)
target_link_libraries(gfx900-embeddings PUBLIC gfx900-gguf)
target_compile_options(gfx900-embeddings PRIVATE -mf16c)

add_library(gfx900-layer STATIC src/hyper_connection.cpp)
target_link_libraries(gfx900-layer PUBLIC gfx900-gguf)
target_compile_options(gfx900-layer PRIVATE -mf16c)

include(CTest)
if(BUILD_TESTING)
    add_executable(gguf-test tests/gguf.cpp)
    target_link_libraries(gguf-test PRIVATE gfx900-embeddings)
    add_test(NAME gguf-reader COMMAND gguf-test)

    add_executable(gfx900-check-embeddings tests/reference_embeddings.cpp)
    target_link_libraries(gfx900-check-embeddings PRIVATE gfx900-embeddings)

    add_executable(gfx900-check-hyper-connection tests/reference_hyper_connection.cpp)
    target_link_libraries(gfx900-check-hyper-connection PRIVATE gfx900-layer gfx900-embeddings)
endif()
