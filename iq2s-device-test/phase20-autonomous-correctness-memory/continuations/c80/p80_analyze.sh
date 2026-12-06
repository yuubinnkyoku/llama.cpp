#!/usr/bin/env bash
# Phase 80 analysis. Reads the session log and the per-run p53 output and
# prints the raw table, the filtered comparison and the swap/cap flags.
#
#   bash p80_analyze.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG=$HERE/logs/p80_session.log
E=$HERE/logs/p80e
OUT=$HERE/logs/p80_analysis.txt

field() {  # $1 line, $2 key
    echo "$1" | sed -E "s/.* $2 ([^ ]+).*/\1/"
}

: > "$OUT"
{
echo "# Phase 80 raw runs"
echo
echo "| tag | arm | splits | prefill s | decode ms | decode ms/token | swap GiB | swap ok | cap0 start-end | cap0 max | cap7 start-end | cap7 min | cap stable | mem0 GB | tz0 C | tokens |"
echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
for tag in w0 a1 b1 c1 a2 b2 c2 a3 b3 c3 creplay; do
    L=$(grep -m1 "^P80E_RUN tag $tag " "$LOG" || true)
    [ -n "$L" ] || continue
    arm=$(field "$L" arm)
    pre=$(field "$L" prefill_ms)
    dec=$(field "$L" decode_ms)
    swap=$(field "$L" swap_delta_pages)
    mem0=$(field "$L" mem0)
    cap=$(field "$L" cap0)
    tz=$(field "$L" tz0)
    tok=$(field "$L" tokens)
    SP=$(grep -A1 -m1 "^P80E_RUN tag $tag " "$LOG" | tail -1 | sed -E 's/.*splits = ([0-9]+).*/\1/')
    P=$E/p80e-$tag.out
    c7s=$(grep -m1 '^P53_START' "$P" | sed -E 's/.* cap7 ([0-9]+).*/\1/')
    c7e=$(grep -m1 '^P53_END' "$P" | sed -E 's/.* cap7 ([0-9]+).*/\1/')
    c7min=$(grep -m1 '^P53_CAP_RANGE' "$P" | sed -E 's/.* cap7_min ([0-9]+).*/\1/')
    c0max=$(grep -m1 '^P53_CAP_RANGE' "$P" | sed -E 's/.* cap0_max ([0-9]+).*/\1/')
    stable=$(grep -m1 '^P53_CAP_STABLE' "$P" | awk '{print $2}')
    swapg=$(awk -v p="$swap" 'BEGIN{printf "%.2f", p/262144}')
    swapok=no
    [ "$swap" -le 262144 ] && swapok=yes
    pret=$(awk -v m="$pre" 'BEGIN{printf "%.1f", m/1000}')
    dect=$(awk -v m="$dec" 'BEGIN{printf "%.0f", m/4}')
    memgb=$(awk -v m="$mem0" 'BEGIN{printf "%.1f", m/1048576}')
    tzc=$(awk -v t="$tz" 'BEGIN{printf "%.1f", t/1000}')
    printf '| %s | %s | %s | %.1f | %.0f | %.0f | %s | %s | %s | %s | %s-%s | %s | %s | %s | %.1f | %s |\n' \
        "$tag" "$arm" "$SP" "$pret" "$dec" "$dect" "$swapg" "$swapok" "$cap" "$c0max" "$c7s" "$c7e" "$c7min" "$stable" "$memgb" "$tzc" "$tok"
done

echo
echo "# Filtered comparison (swap <= 1 GiB, cap0 start=end=1785600 and cap7 start=end=1497600)"
echo
for arm in A B C; do
    vals_pre=""; vals_dec=""; n=0
    for tag in a1 a2 a3 b1 b2 b3 c1 c2 c3; do
        L=$(grep -m1 "^P80E_RUN tag $tag " "$LOG" || true)
        [ -n "$L" ] || continue
        [ "$(field "$L" arm)" = "$arm" ] || continue
        swap=$(field "$L" swap_delta_pages)
        [ "$swap" -le 262144 ] || continue
        cap=$(field "$L" cap0)
        [ "$cap" = "1785600-1785600" ] || continue
        P=$E/p80e-$tag.out
        c7s=$(grep -m1 '^P53_START' "$P" | sed -E 's/.* cap7 ([0-9]+).*/\1/')
        c7e=$(grep -m1 '^P53_END' "$P" | sed -E 's/.* cap7 ([0-9]+).*/\1/')
        [ "$c7s" = "1497600" ] && [ "$c7e" = "1497600" ] || continue
        vals_pre="$vals_pre $(field "$L" prefill_ms)"
        vals_dec="$vals_dec $(field "$L" decode_ms)"
        n=$((n+1))
        echo "P80A INCLUDE $tag $arm"
    done
    if [ "$n" -gt 0 ]; then
        MP=$(echo $vals_pre | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{ if (NR%2) print a[(NR+1)/2]; else printf "%.1f", (a[NR/2]+a[NR/2+1])/2 }')
        MD=$(echo $vals_dec | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{ if (NR%2) print a[(NR+1)/2]; else printf "%.1f", (a[NR/2]+a[NR/2+1])/2 }')
        printf 'P80A MEDIAN %s n=%d prefill_ms %s decode_ms %s prefill_s %.2f decode_ms_token %.1f\n' \
            "$arm" "$n" "$MP" "$MD" \
            "$(awk -v m="$MP" 'BEGIN{print m/1000}')" \
            "$(awk -v m="$MD" 'BEGIN{print m/4}')"
    fi
done
echo
echo "# Unfiltered medians over the nine timing runs (robustness check)"
echo
for arm in A B C; do
    vals_pre=""; vals_dec=""
    for tag in a1 a2 a3 b1 b2 b3 c1 c2 c3; do
        L=$(grep -m1 "^P80E_RUN tag $tag " "$LOG" || true)
        [ -n "$L" ] || continue
        [ "$(field "$L" arm)" = "$arm" ] || continue
        vals_pre="$vals_pre $(field "$L" prefill_ms)"
        vals_dec="$vals_dec $(field "$L" decode_ms)"
    done
    MP=$(echo $vals_pre | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{ if (NR%2) print a[(NR+1)/2]; else printf "%.1f", (a[NR/2]+a[NR/2+1])/2 }')
    MD=$(echo $vals_dec | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{ if (NR%2) print a[(NR+1)/2]; else printf "%.1f", (a[NR/2]+a[NR/2+1])/2 }')
    printf 'P80A ALLMEDIAN %s n=%d prefill_s %.2f decode_ms_token %.1f\n' \
        "$arm" "$(echo $vals_pre | wc -w)" \
        "$(awk -v m="$MP" 'BEGIN{print m/1000}')" \
        "$(awk -v m="$MD" 'BEGIN{print m/4}')"
done
} | tee "$OUT"
