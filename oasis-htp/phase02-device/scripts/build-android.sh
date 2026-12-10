#!/usr/bin/env bash
# Cross build llama-oasis for arm64 Android with the same NDK, toolchain and flags as the
# Hexagon builds, with the HTP backend off. W2 measures the CPU path only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
SDK="${HEXAGON_SDK_ROOT:-C:/Qualcomm/Hexagon_SDK/6.6.0.0}"
NDK="${ANDROID_NDK_ROOT:-C:/Users/yuubi/AppData/Local/Android/Sdk/ndk/29.0.14206865}"
CMAKE="${CMAKE_BIN:-${SDK}/tools/cmake-3.28.3-windows-x86_64/bin/cmake.exe}"
NINJA="${NINJA_BIN:-${SDK}/tools/cmake-3.28.3-windows-x86_64/bin/ninja.exe}"
BUILD="${BUILD_DIR:-${ROOT_W}/build-w2-android}"

export MSYS_NO_PATHCONV=1

if [ ! -f "${BUILD}/CMakeCache.txt" ]; then
    "${CMAKE}" -S "${ROOT_W}" -B "${BUILD}" -G Ninja \
        -DCMAKE_MAKE_PROGRAM="${NINJA}" \
        -DCMAKE_TOOLCHAIN_FILE="${NDK}/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE" \
        -DCMAKE_CXX_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE" \
        -DGGML_NATIVE=OFF -DGGML_HEXAGON=OFF -DGGML_OPENCL=OFF -DGGML_OPENMP=OFF \
        -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF \
        -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
fi

"${CMAKE}" --build "${BUILD}" --target llama-oasis -j 8
echo "BUILD_OK ${BUILD}/bin/llama-oasis"
