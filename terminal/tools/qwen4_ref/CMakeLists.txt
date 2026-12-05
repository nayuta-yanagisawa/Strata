# tools/qwen4_ref - a reference run of a qwen4exp GGUF on llama.cpp's own graph (the vendored third_party/strata-llama, CPU), for comparing the
# engine's next-token choices on a new model.  Not part of any package and not built by setup.
#
#   cmake -S tools/qwen4_ref -B build-qwen4-ref -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build-qwen4-ref --target qwen4-ref
cmake_minimum_required(VERSION 3.21)
project(strata_qwen4_ref C CXX)
set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../engine/third_party/strata-llama" CACHE PATH "llama.cpp tree")
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama)
add_executable(qwen4-ref ref_logits.cpp)
target_link_libraries(qwen4-ref PRIVATE llama)
target_compile_features(qwen4-ref PRIVATE cxx_std_17)
