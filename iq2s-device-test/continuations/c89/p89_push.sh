#!/usr/bin/env bash
# Phase 89: push the build and the Loyal GGUF, then verify the hashes on the device.
# Run through the gate:
#   bash /d/npu-gate/gate.sh with --project tq1_0 -- bash p89_push.sh <build-dir>
set -u
export PATH="/d/android-sdk/platform-tools:/c/Users/yuubi/scoop/shims:$PATH"
export MSYS_NO_PATHCONV=1
SERIAL=${ANDROID_SERIAL:-192.168.55.15:5555}
B=${1:?build dir required}
D=/data/local/tmp/c89
M=/data/local/tmp/llama.cpp/models/loyal-6gb.gguf
LOCAL_MODEL=${LOCAL_MODEL:-D:/models/loyal-6gb/loyal-6gb.gguf}
WANT_BYTES=6163839520
WANT_SHA=fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079

adb connect "$SERIAL" >/dev/null 2>&1
for _ in $(seq 1 20); do
    adb devices | awk 'NR>1 && $2=="device"{f=1} END{exit !f}' && break
    sleep 2
done
SER=$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')
[ -n "${SER:-}" ] || { echo "P89P NO_DEVICE"; exit 3; }
export ANDROID_SERIAL="$SER"
echo "P89P serial $SER"

adb shell "mkdir -p $D /data/local/tmp/llama.cpp/models"

# the model push needs about 6 GiB free on /data/local/tmp
FREE_KB=$(adb shell "df -k /data/local/tmp 2>/dev/null | tail -1 | tr -s ' ' | cut -d' ' -f4" | tr -d '\r')
if [ -n "${FREE_KB:-}" ] && [ "$FREE_KB" -lt 8000000 ]; then
    echo "P89P STORAGE_LOW free_kb $FREE_KB need 8000000"
    exit 4
fi
echo "P89P storage_free_kb ${FREE_KB:-unknown}"

echo "=== binaries ==="
SRC=$B/bin
[ -d "$B/push" ] && SRC=$B/push
adb push "$SRC/." "$D/" 2>&1 | tail -2
for f in llama-cli llama-bench llama-completion test-backend-ops; do
    adb shell "chmod 755 $D/$f"
done
if [ -f "$SRC/libggml-htp-v81.so" ]; then
    adb shell "ls -l $D/libggml-htp-v81.so" | tr -d '\r'
else
    adb push "$B/ggml/src/ggml-hexagon/libggml-htp-v81.so" "$D/libggml-htp-v81.so" 2>&1 | tail -1
fi
for f in p89_cleanup.sh p89_bench1.sh p89_load.sh p89_evid.sh p89_info.sh; do
    adb push "$(cygpath -w "$(dirname "$0")/$f")" "$D/$f" >/dev/null
done
adb shell "chmod 755 $D/*.sh"
adb shell "cd $D && sha256sum llama-completion llama-cli llama-bench test-backend-ops libggml-base.so libggml-cpu.so libggml-hexagon.so libggml.so libggml-htp-v81.so" | tr -d '\r'

echo "=== model ==="
if [ ! -f "$LOCAL_MODEL" ]; then
    echo "P89P NO_LOCAL_MODEL $LOCAL_MODEL"
    exit 2
fi
LB=$(stat -c %s "$LOCAL_MODEL")
[ "$LB" = "$WANT_BYTES" ] || { echo "P89P LOCAL_BYTES_MISMATCH $LB"; exit 2; }

GOT=""
if adb shell "[ -f $M ]" >/dev/null 2>&1; then
    GOT=$(adb shell "sha256sum $M" | tr -d '\r' | cut -d' ' -f1)
fi
if [ "$GOT" = "$WANT_SHA" ]; then
    echo "P89P already_present sha $GOT"
else
    T0=$(date +%s)
    adb push "$LOCAL_MODEL" "$M" 2>&1 | tail -2
    T1=$(date +%s)
    echo "P89P push_seconds $((T1 - T0)) bytes $WANT_BYTES"
    T2=$(date +%s)
    GOT=$(adb shell "sha256sum $M" | tr -d '\r' | cut -d' ' -f1)
    T3=$(date +%s)
    echo "P89P device_sha_seconds $((T3 - T2)) sha $GOT"
fi
[ "$GOT" = "$WANT_SHA" ] || { echo "P89P MODEL_SHA_MISMATCH got $GOT want $WANT_SHA"; exit 2; }
echo "P89P_MODEL ok sha $GOT"
adb shell "sh $D/p89_info.sh"
echo "P89P_DONE"
