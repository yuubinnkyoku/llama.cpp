#!/system/bin/sh
# Phase 89: stop resident apps before a measurement and report the state.
set -u
memavail() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
pswpout() { awk '/^pswpout /{print $2}' /proc/vmstat; }

echo "P89C before mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout)"
echo "P89C focus $(dumpsys window 2>/dev/null | sed -n 's/.*mFocusedApp=ActivityRecord{[^ ]* [^ ]* \([^\/]*\)\/.*/\1/p' | head -1)"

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
done

am kill-all >/dev/null 2>&1
sleep 2
am kill-all >/dev/null 2>&1
sync >/dev/null 2>&1
sleep 5
am kill-all >/dev/null 2>&1
sleep 2

echo "P89C after mem_avail $(memavail) swap_free $(awk '/^SwapFree:/{print $2}' /proc/meminfo) pswpout $(pswpout)"
echo "P89C top $(ps -A -o RES,NAME | sort -n -r | head -6 | tr '\n' '|')"
echo "P89C orphans $(ps -A -o PID,NAME | grep -iE 'test-backend|llama' | grep -v grep | tr '\n' '|')"
echo "P89C_DONE"
