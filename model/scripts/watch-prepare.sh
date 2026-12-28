#!/usr/bin/env bash
# Live progress for a running `python -m egpt.prepare`.
#
#   ./scripts/watch-prepare.sh
#
# Works on a run that is already in flight -- it measures the output file
# growing rather than talking to the process, so you can attach at any time and
# Ctrl-C without touching the run.
#
# Progress is an estimate: tweets kept divided by the measured keep rate gives
# tweets read. The keep rate moves a little across the corpus, so treat the
# percentage as a guide, not a clock.

set -euo pipefail

OUT="${1:-data/processed/masri.txt}"
TOTAL_RAW=10988458     # tweets in firebaseData.json
KEEP_RATE=0.459        # measured on the first 400k

[ -f "$OUT" ] || { echo "no $OUT yet -- is prepare.py running?"; exit 1; }

start_lines=$(wc -l < "$OUT")
start_time=$SECONDS
printf '%-12s %-12s %-8s %-11s %-9s %s\n' KEPT READ EST% LINES/S ELAPSED ETA

while true; do
  if ! pgrep -qf "egpt.prepare"; then
    kept=$(wc -l < "$OUT")
    printf '\n%s finished: %s tweets kept in %s\n' "✓" "$(printf "%'d" "$kept")" "$(date -u -r $((SECONDS - start_time)) +%Mm%Ss)"
    exit 0
  fi

  kept=$(wc -l < "$OUT")
  elapsed=$((SECONDS - start_time))
  [ "$elapsed" -eq 0 ] && { sleep 2; continue; }

  read_est=$(awk -v k="$kept" -v r="$KEEP_RATE" 'BEGIN{printf "%d", k/r}')
  pct=$(awk -v r="$read_est" -v t="$TOTAL_RAW" 'BEGIN{printf "%.1f", 100*r/t}')
  rate=$(awk -v k="$kept" -v s="$start_lines" -v e="$elapsed" 'BEGIN{printf "%d", (k-s)/e}')
  # ETA from the observed throughput since this watcher attached -- not from
  # elapsed/percent, which would assume the watcher started when the job did.
  eta=$(awk -v re="$read_est" -v t="$TOTAL_RAW" -v lr="$rate" -v kr="$KEEP_RATE" \
        'BEGIN{rr=lr/kr; if(rr>0) printf "%.1fm", (t-re)/rr/60; else printf "--"}')

  printf '\r%-12s %-12s %-8s %-11s %-9s %-8s' \
    "$(printf "%'d" "$kept")" "$(printf "%'d" "$read_est")" "${pct}%" "$rate" "${elapsed}s" "$eta"
  sleep 2
done
