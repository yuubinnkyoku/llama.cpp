#!/system/bin/sh
# Phase 72 goal 1 - llama-server, one request, then stop. Four phases overdue.
#
# Five minute cap on the server's life. The health endpoint only answers after the
# model is loaded, so waiting on it is the safe order; Phase 58 sent a request into
# a server that was still loading.
#
#   sh p72_server.sh <tag>
set -u
BASE=/data/local/tmp/c46-27b
. $BASE/p66_common.sh

TAG=${1:-srv}
C=$BASE/cli68
MODEL=/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
PORT=8087
LOG=$BASE/p72-$TAG.log
PIDF=$BASE/p72-$TAG.pid

[ -x $C/llama-server ] || { echo "P72S_ABORT no llama-server"; exit 1; }
p66_model_check $MODEL 9259510912 16c9802111aa9ef3 || exit 1

# curl is not guaranteed on Android; find something that can do an HTTP request
CLIENT=""
for cand in curl /system/bin/curl toybox; do
    if command -v $cand >/dev/null 2>&1; then CLIENT=$cand; break; fi
done
echo "P72S client ${CLIENT:-none}"

cat $MODEL > /dev/null 2>&1
M0=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
rm -f $LOG
S=$(date +%s)

env LD_LIBRARY_PATH=$C ADSP_LIBRARY_PATH=$C \
    GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_MM_SELECT=1 \
    GGML_HEXAGON_IQ2S_GATHER=1 GGML_HEXAGON_IQ3XXS_GATHER=1 GGML_HEXAGON_IQ3S_GATHER=1 \
    GGML_HEXAGON_NHVX=8 GGML_HEXAGON_OPPOLL=0 GGML_HEXAGON_OPBATCH=1280 \
    P20_EARLY_SOURCE_RELEASE=1 P44_NTHREADS=8 \
    $C/llama-server -m $MODEL -ngl 44 -c 256 -t 6 --host 127.0.0.1 --port $PORT \
        --no-webui > $LOG 2>&1 &
SPID=$!
echo $SPID > $PIDF
echo "P72S started pid $SPID cap0 $(p66_cap) mem $M0"

# wait for load, bounded
READY=0
i=0
while [ $i -lt 120 ]; do
    if [ "$CLIENT" = "curl" ] || [ "$CLIENT" = "/system/bin/curl" ]; then
        if $CLIENT -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then READY=1; break; fi
    else
        if grep -q "server is listening" $LOG 2>/dev/null; then READY=1; break; fi
    fi
    kill -0 $SPID 2>/dev/null || { echo "P72S server died at ${i}s"; tail -5 $LOG; exit 1; }
    sleep 1
    i=$((i + 1))
done
LOAD_S=$(( $(date +%s) - S ))
echo "P72S ready $READY after ${LOAD_S}s cap $(p66_cap) mem $(awk '/^MemAvailable/{print $2}' /proc/meminfo)"

if [ "$READY" != "1" ]; then
    echo "P72S_ABORT not ready in 120s"
    tail -8 $LOG | sed 's/^/P72S_TAIL /'
    kill -9 $SPID 2>/dev/null
    exit 1
fi

# one request, time to first token measured as total minus a zero-token run is not
# available, so report wall for a small answer and the speed the server itself logs
T0=$(date +%s)
if [ -n "$CLIENT" ] && [ "$CLIENT" != "toybox" ]; then
    $CLIENT -s -m 300 -X POST "http://127.0.0.1:$PORT/completion" \
        -H 'Content-Type: application/json' \
        -d '{"prompt":"Write a short Python function that returns the mean of a list, with one edge case handled.","n_predict":96,"temperature":0}' \
        > $BASE/p72-$TAG-resp.json 2>&1
else
    echo "P72S no http client, skipped request"
fi
REQ_S=$(( $(date +%s) - T0 ))
echo "P72S request_wall ${REQ_S}s"
if [ -f $BASE/p72-$TAG-resp.json ]; then
    echo "P72S resp_bytes $(wc -c < $BASE/p72-$TAG-resp.json)"
    head -c 300 $BASE/p72-$TAG-resp.json | tr -d '\n' | sed 's/^/P72S_RESP /'
    echo ""
fi
grep -oE "prompt eval time =.*|eval time =.*|tokens per second: *[0-9.]+" $LOG 2>/dev/null | tail -4 | sed 's/^/P72S_LOG /'

kill -9 $SPID 2>/dev/null
sleep 3
echo "P72S stopped alive=$(kill -0 $SPID 2>/dev/null && echo yes || echo no)"
echo "P72S mem_after $(awk '/^MemAvailable/{print $2}' /proc/meminfo) swapfree $(awk '/^SwapFree/{print $2}' /proc/meminfo)"
echo "P72S stray $(ps -A -o PID,NAME | awk '/llama-server/{printf "%s ", $1}')"
echo "P72S total_s $(( $(date +%s) - S ))"
echo "P72S_DONE"
