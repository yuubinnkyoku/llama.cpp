cmake_minimum_required(VERSION 3.20)
project(llada_token_probe LANGUAGES C CXX)

get_filename_component(LLAMA_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_ROOT}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)

add_executable(llada-token-probe diffusion-token-probe.cpp)
target_include_directories(llada-token-probe PRIVATE
    "${LLAMA_ROOT}/examples/diffusion"
    "${LLAMA_ROOT}/common"
    "${LLAMA_ROOT}/include"
    "${LLAMA_ROOT}/vendor"
    "${LLAMA_ROOT}/vendor/nlohmann"
    "${LLAMA_ROOT}/vendor/sheredom"
)
target_compile_definitions(llada-token-probe PRIVATE LLAMA_SUBPROCESS _CRT_SECURE_NO_WARNINGS)
target_link_libraries(llada-token-probe PRIVATE llama-diffusion llama llama-common)
target_compile_features(llada-token-probe PRIVATE cxx_std_17)
