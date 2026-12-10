#!/usr/bin/env bash
# Install the binary, the checkpoints and the reference dumps on the device, then verify
# every file by size and md5. Run inside one gate call.
set -euo pipefail

DEV=/data/local/tmp/oasis
BIN=${1:?usage: deploy.sh <llama-oasis> <gguf dir> <ref dir>}
GG=${2:?}
REF=${3:?}

# adb.exe is a Windows binary, so the local paths must be Windows paths. Device paths stay
# as they are because MSYS_NO_PATHCONV is set for every call.
BIN="$(cygpath -m "${BIN}")"
GG="$(cygpath -m "${GG}")"
REF="$(cygpath -m "${REF}")"

echo "== free space before =="
adb shell "df -h /data/local/tmp" | tr -d '\r'

adb shell "mkdir -p $DEV/bin $DEV/models $DEV/refs $DEV/out"
adb push "$BIN" "$DEV/bin/llama-oasis" | tail -1
adb shell "chmod 755 $DEV/bin/llama-oasis"

for f in oasis-dit-f32.gguf oasis-dit-f16.gguf oasis-vae-f32.gguf; do
    if adb shell "[ -f $DEV/models/$f ]"; then
        echo "skip $f (present)"
    else
        adb push "$GG/$f" "$DEV/models/$f" | tail -1
    fi
done

for d in ditref roll1 frames3; do
    if adb shell "[ -d $DEV/refs/$d ]"; then
        echo "skip $d (present)"
    else
        adb push "$REF/$d" "$DEV/refs/$d" | tail -1
    fi
done

echo "== verify =="
check() {  # $1 local path, $2 device relative path
    local lmd5 lsize dmd5 dsize
    lmd5=$(md5sum "$1" | cut -d' ' -f1)
    lsize=$(stat -c %s "$1")
    dmd5=$(adb shell "md5sum $DEV/$2" | tr -d '\r' | cut -d' ' -f1)
    dsize=$(adb shell "stat -c %s $DEV/$2" | tr -d '\r')
    if [ "$lmd5" = "$dmd5" ] && [ "$lsize" = "$dsize" ]; then
        echo "OK   $2 $dsize $dmd5"
    else
        echo "FAIL $2 local $lsize/$lmd5 device $dsize/$dmd5"
    fi
}
check "$BIN" bin/llama-oasis
check "$GG/oasis-dit-f32.gguf" models/oasis-dit-f32.gguf
check "$GG/oasis-dit-f16.gguf" models/oasis-dit-f16.gguf
check "$GG/oasis-vae-f32.gguf" models/oasis-vae-f32.gguf

echo "== ref files =="
adb shell "ls $DEV/refs/ditref $DEV/refs/roll1 $DEV/refs/frames3 | tr '\n' ' '; echo" | tr -d '\r'

echo "== free space after =="
adb shell "df -h /data/local/tmp" | tr -d '\r'
