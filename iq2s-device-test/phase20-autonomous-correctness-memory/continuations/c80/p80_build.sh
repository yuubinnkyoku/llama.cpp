#!/usr/bin/env bash
# Phase 80 build gate. Same recipe as Phase 75 (section 9.1 of the Phase 74 spec).
# No source changes: this builds one arm of the speed A/B.
#
# Usage: p80_build.sh <build-dir> [targets...]
# Default targets: ggml-cpu ggml-hexagon htp-v81
#
# The HTP skel is an ExternalProject that re-runs cmake with -GNinja and no
# CMAKE_MAKE_PROGRAM. Ninja is not on the Windows PATH here, so each skel build
# dir is configured once with an explicit CMAKE_MAKE_PROGRAM before the build.
set -u

BUILD_DIR="${1:?build dir required}"
shift || true
TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
    TARGETS=(ggml-cpu ggml-hexagon htp-v81)
fi

REPO="${REPO:-D:/ghq/github.com/yuubinnkyoku/llama.cpp-c80}"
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

for t in "${TARGETS[@]}"; do
    case "$t" in
        htp-*)
            V="${t#htp-}"
            D="$BUILD_DIR/ggml/src/ggml-hexagon/htp-$V-prefix/src/htp-$V-build"
            mkdir -p "$D"
            "$SDK_CMAKE" -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_TOOLCHAIN_FILE="$REPO/ggml/src/ggml-hexagon/htp/cmake-toolchain.cmake" \
                -DCMAKE_INSTALL_LIBDIR="$REPO/$BUILD_DIR/ggml/src/ggml-hexagon" \
                -DHEXAGON_SDK_ROOT="$SDK_ROOT" \
                -DHEXAGON_TOOLS_ROOT="$TOOLS_ROOT" \
                -DHEXAGON_HTP_DEBUG=OFF -DDSP_VERSION="$V" \
                -DPython3_EXECUTABLE="$(command -v python)" \
                -DPREBUILT_LIB_DIR="toolv21_$V" \
                "-DCMAKE_MAKE_PROGRAM=$NINJA" -GNinja \
                -S ggml/src/ggml-hexagon/htp -B "$D" \
                || { echo "HTP PRECONFIGURE FAILED $V"; exit 2; }
            ;;
    esac
done

"$SDK_CMAKE" --build "$BUILD_DIR" --target "${TARGETS[@]}" -- -j 16
rc=$?
echo "BUILD_EXIT=$rc"
exit $rc
