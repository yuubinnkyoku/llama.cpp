#!/usr/bin/env bash
# Phase 74 build gate. No device, no gate. Three targets: ggml-cpu, ggml-hexagon, htp-v81 skel.
#
# Usage: p74_build.sh <build-dir> [targets...]
# Default targets: ggml-cpu ggml-hexagon htp-v81
set -u

BUILD_DIR="${1:?build dir required}"
shift || true
TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
    TARGETS=(ggml-cpu ggml-hexagon htp-v81)
fi

REPO="D:/ghq/github.com/yuubinnkyoku/llama.cpp-c74"
SDK_ROOT="C:/Qualcomm/Hexagon_SDK/6.6.0.0"
SDK_CMAKE="$SDK_ROOT/tools/cmake-3.28.3-windows-x86_64/bin/cmake.exe"
TOOLS_ROOT="$SDK_ROOT/tools/HEXAGON_Tools/19.0.07"
NDK="D:/android-sdk/ndk/29.0.14206865"
NINJA="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja"

if [ ! -x "$NINJA" ]; then
    NINJA="$(command -v ninja)"
fi

cd "$REPO" || exit 1

"$SDK_CMAKE" -B "$BUILD_DIR" -G Ninja \
    "-DCMAKE_MAKE_PROGRAM=$NINJA" \
    "-DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake" \
    "-DHEXAGON_SDK_ROOT=$SDK_ROOT" \
    "-DHEXAGON_TOOLS_ROOT=$TOOLS_ROOT" \
    -DPREBUILT_LIB_DIR=toolv19_v81 \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_HEXAGON=ON -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=ON \
    -DGGML_CPU_REPACK=ON -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm \
    || { echo "CONFIGURE FAILED"; exit 2; }

"$SDK_CMAKE" --build "$BUILD_DIR" --target "${TARGETS[@]}" -- -j 16
rc=$?
echo "BUILD_EXIT=$rc"
exit $rc
