#!/usr/bin/env bash
# Phase 91: serial gate for the host-side scripts.
# ANDROID_SERIAL must be set to a serial from `adb devices`. The address
# changes between nights, so nothing is hardcoded here.

require_serial() {  # $1 = tag for the error message
    local tag=${1:-P91}
    if [ -z "${ANDROID_SERIAL:-}" ]; then
        echo "$tag NO_SERIAL: export ANDROID_SERIAL=<serial from: adb devices>" >&2
        exit 2
    fi
    local state
    state=$(adb devices | awk -v s="$ANDROID_SERIAL" '$1==s{print $2; exit}')
    if [ "$state" != "device" ]; then
        echo "$tag NO_DEVICE: ANDROID_SERIAL=$ANDROID_SERIAL state=${state:-missing} (adb devices)" >&2
        exit 3
    fi
    export ANDROID_SERIAL
}
