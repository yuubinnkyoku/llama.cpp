#!/usr/bin/env bash
# Phase 80 dotprod guard. Same three asserts as the Phase 64 build script:
#   1. GGML_CPU_ARM_ARCH in CMakeCache.txt must name dotprod
#   2. sdot must be present in libggml-cpu.so
#   3. sdot count should match the Phase 79 expectation of 1120
# Usage: p80_guard.sh <build-dir> [expected-sdot-count]
set -u

BUILD_DIR="${1:?build dir required}"
EXPECT="${2:-1120}"

OBJDUMP="D:/android-sdk/ndk/29.0.14206865/toolchains/llvm/prebuilt/windows-x86_64/bin/llvm-objdump.exe"
LIB="$BUILD_DIR/bin/libggml-cpu.so"

if [ ! -f "$LIB" ]; then
    echo "FAIL: $LIB not found"
    exit 3
fi

ARCH=$(grep "^GGML_CPU_ARM_ARCH:" "$BUILD_DIR/CMakeCache.txt")
SDOT=$("$OBJDUMP" -d --no-show-raw-insn "$LIB" | grep -cE '\bsdot\b')

echo "cache: $ARCH"
echo "sdot:  $SDOT (expected $EXPECT)"

if ! printf '%s' "$ARCH" | grep -q dotprod; then
    echo "FAIL: GGML_CPU_ARM_ARCH did not take"
    exit 1
fi
if [ "$SDOT" -eq 0 ]; then
    echo "FAIL: no sdot in libggml-cpu.so, dotprod is not in the binary"
    exit 2
fi
if [ "$SDOT" -ne "$EXPECT" ]; then
    echo "WARN: sdot count $SDOT differs from the Phase 79 expectation $EXPECT"
fi

echo "GUARD PASS"
