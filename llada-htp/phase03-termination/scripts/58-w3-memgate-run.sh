#!/usr/bin/env bash
# Run one gate-bound command after a checked gated am kill-all.
# This exists because the advertised min-mem=9 wait held locks while shared
# device memory oscillated around the threshold. The threshold is still
# enforced here, without releasing the gate between cleanup and the command.
set -u

export MSYS_NO_PATHCONV=1
ADB="${NPU_ADB:?NPU_ADB must be set}"
SERIAL="${NPU_ADB_SERIAL:?NPU_ADB_SERIAL must be set}"
NEED_KB=$(( 9 * 1048576 ))
FREE_MEM_SCRIPT=/d/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase01-terminal/scripts/03-free-background-memory.sh

if [ "$#" -lt 1 ]; then
    echo "usage: $0 COMMAND [ARG...]" >&2
    exit 2
fi

sleep 1
st="$(bash /d/npu-gate/gate.sh status 2>&1)"
echo "GATE_STATUS_BEGIN"
printf '%s\n' "${st}"
echo "GATE_STATUS_END"
if ! printf '%s\n' "${st}" | grep -Eq '^lock: +HELD project=llada( |$)'; then
    echo "FATAL: gate status did not show HELD project=llada" >&2
    exit 89
fi

"${ADB}" start-server
echo "adb_start_server_rc=$?"

for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    echo "=== W3 in-gate memory attempt ${attempt} ==="
    out="$(bash "${FREE_MEM_SCRIPT}" 2>&1)"
    rc=$?
    printf '%s\n' "${out}"
    echo "free_memory_script_rc=${rc}"
    avail="$(printf '%s\n' "${out}" | awk '/^--- after mem/{flag=1;next} flag && /^MemAvailable:/{print $2; exit}')"
    sleep 5
    avail_now="$("${ADB}" -s "${SERIAL}" shell "awk '/^MemAvailable:/{print \$2}' /proc/meminfo" | tr -d '\r')"
    if [ -n "${avail_now}" ]; then
        avail="${avail_now}"
    fi
    echo "W3_MEM_ASSERT_TRY attempt=${attempt} avail_kb=${avail:-unavailable} need_kb=${NEED_KB}"
    if [ -n "${avail}" ] && [ "${avail}" -ge "${NEED_KB}" ]; then
        echo "W3_MEM_ASSERT=PASS avail_kb=${avail} need_kb=${NEED_KB}"
        exec bash "$@"
    fi
    sleep 5
done

echo "FATAL: W3 in-gate memory assertion did not pass" >&2
exit 99
