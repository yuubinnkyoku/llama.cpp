#!/usr/bin/env bash
# Phase 84: build the two probes for the device against a finished build tree.
#   p84_probes.sh <build-dir>
# Same flags as Phase 82: NDK 29 clang, android-28, static libc++ so the device
# does not need libc++_shared.so.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
B=${1:?build dir required}
NDK=D:/android-sdk/ndk/29.0.14206865/toolchains/llvm/prebuilt/windows-x86_64/bin
CXX="$NDK/aarch64-linux-android28-clang++"

[ -x "$CXX" ] || { echo "PROBES FAIL no clang++"; exit 2; }
for p in probe_fused probe_identity; do
    "$CXX" -std=c++17 -O2 -fPIC -static-libstdc++ \
        -I "$REPO/ggml/include" -I "$REPO/ggml/src" \
        "$HERE/$p.cpp" \
        -L "$B/bin" -lggml -lggml-base \
        -Wl,-rpath,/data/local/tmp/c84 \
        -o "$B/bin/$p" || { echo "PROBES FAIL $p"; exit 3; }
    echo "PROBES OK $p"
done
