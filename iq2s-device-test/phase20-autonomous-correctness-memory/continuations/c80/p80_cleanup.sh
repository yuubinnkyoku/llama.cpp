#!/system/bin/sh
# Phase 80: stop the resident apps before the speed A/B.
#
# The Phase 53 runner stops a candidate list only when it can read the
# foreground activity. This ROM has no topResumedActivity line, so that guard
# stops nothing and every run keeps the background load. The Phase 80 spec
# makes "resident apps stopped" the precondition of the measurement, so this
# script stops the same candidate list unconditionally. The screen is on the
# launcher with the notification shade open; no app is in the foreground.
set -u
BASE=/data/local/tmp/c46-27b
L=$BASE/libs
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
pswpout() { awk '/^pswpout /{print $2}' /proc/vmstat; }

echo "P80C before mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout)"
echo "P80C focus $(dumpsys window 2>/dev/null | sed -n 's/.*mFocusedApp=ActivityRecord{[^ ]* [^ ]* \([^\/]*\)\/.*/\1/p' | head -1)"

for p in \
    jp.hamitv.hamiand1 com.google.android.gms com.openai.chatgpt \
    de.mm20.launcher2.nightly com.android.vending com.google.android.apps.wellbeing \
    com.kazumaproject.markdownhelperkeyboard com.twitter.android.piko \
    net.waterfox.android.release org.mozilla.fenix com.nikkei.newspaper \
    com.github.android app.alextran.immich com.google.android.apps.photos \
    com.google.android.apps.walletnfcrel dev.shiggy.cord \
    com.google.android.googlequicksearchbox com.facebook.aura com.facebook.katana \
    com.google.android.apps.messaging com.google.android.gm app.morphe.android.youtube; do
    am force-stop $p >/dev/null 2>&1
    echo "P80C stop $p"
done

am kill-all >/dev/null 2>&1
sleep 2
am kill-all >/dev/null 2>&1
sync >/dev/null 2>&1
sleep 5
am kill-all >/dev/null 2>&1
sleep 2

echo "P80C after mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout)"
echo "P80C top $(ps -A -o RES,NAME | sort -n -r | head -6 | tr '\n' '|')"
