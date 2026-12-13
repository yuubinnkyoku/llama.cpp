#!/usr/bin/env bash
# Cross build llama-oasis for arm64 Android with the Hexagon backend on. The flags match
# the CPU only W2 build, so a W2 number and a W3 number come from the same compiler.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ROOT_W="$(cygpath -m "${ROOT}")"
SDK="${HEXAGON_SDK_ROOT:-C:/Qualcomm/Hexagon_SDK/6.6.0.0}"
TOOLS="${HEXAGON_TOOLS_ROOT:-${SDK}/tools/HEXAGON_Tools/19.0.07}"
NDK="${ANDROID_NDK_ROOT:-C:/Users/yuubi/AppData/Local/Android/Sdk/ndk/29.0.14206865}"
CMAKE="${CMAKE_BIN:-${SDK}/tools/cmake-3.28.3-windows-x86_64/bin/cmake.exe}"
NINJA="${NINJA_BIN:-${SDK}/tools/cmake-3.28.3-windows-x86_64/bin/ninja.exe}"
BUILD="${BUILD_DIR:-${ROOT_W}/build-w3-android}"

export MSYS_NO_PATHCONV=1

if [ ! -f "${BUILD}/CMakeCache.txt" ]; then
    "${CMAKE}" -S "${ROOT_W}" -B "${BUILD}" -G Ninja \
        -DCMAKE_MAKE_PROGRAM="${NINJA}" \
        -DCMAKE_TOOLCHAIN_FILE="${NDK}/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE" \
        -DCMAKE_CXX_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE" \
        -DHEXAGON_SDK_ROOT="${SDK}" -DHEXAGON_TOOLS_ROOT="${TOOLS}" \
        -DPREBUILT_LIB_DIR=android_aarch64 \
        -DGGML_NATIVE=OFF -DGGML_HEXAGON=ON -DGGML_OPENCL=OFF -DGGML_OPENMP=OFF \
        -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF \
        -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
fi

"${CMAKE}" --build "${BUILD}" --target llama-oasis -j 8
# the skel is an ExternalProject, so it needs its own target
"${CMAKE}" --build "${BUILD}" --target htp-v81 -j 8
echo "BUILD_OK ${BUILD}/bin/llama-oasis"
ls -la "${BUILD}/ggml/src/ggml-hexagon/"*.so 2>/dev/null || true
