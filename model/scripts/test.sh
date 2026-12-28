#!/usr/bin/env bash
# Everything that can be checked without a GPU, in one command.
#
#   ./scripts/test.sh                      # uses out/smoke/ckpt.pt
#   ./scripts/test.sh out/micro/ckpt.pt    # or any checkpoint
#
# Four layers, cheapest first, each one catching failures the next cannot see.

set -euo pipefail
cd "$(dirname "$0")/.."

CKPT="${1:-out/smoke/ckpt.pt}"
PY=.venv/bin/python
[ -x "$PY" ] || PY=python

hr() { printf '\n\033[1m%s\033[0m\n%s\n' "$1" "$(printf '%.0s-' {1..66})"; }

hr "1. CODE — does the transformer do what the paper says?"
# A broken causal mask still trains and still shows a falling loss. Only a
# test catches it, and it costs four seconds.
$PY -m pytest tests/ -q

if [ ! -f "$CKPT" ]; then
  printf '\n\033[33mno checkpoint at %s — stopping after the code tests.\033[0m\n' "$CKPT"
  printf 'train one with:  %s -m egpt.train --config configs/smoke.json\n' "$PY"
  exit 0
fi

hr "2. GENERATION — does it produce Egyptian text at all?"
$PY -m egpt.sample --ckpt "$CKPT" -n 4 --max-tokens 80

hr "3. PROMPTING — does it follow a topic?"
for topic in "مصر" "الديمقراطيه" "النهارده"; do
  $PY -m egpt.sample --ckpt "$CKPT" --prompt "$topic" -n 1 --max-tokens 80 | tail -1
done

hr "4. BEHAVIOUR — does the output look like real tweets?"
# Every metric printed beside the same measurement on the real corpus.
$PY -m egpt.eval --ckpt "$CKPT" -n 200 --max-tokens 120 \
  --corpus-lines 200000 --save "$(dirname "$CKPT")/eval.json"

hr "NEXT"
cat <<EOF
Automatic metrics catch mechanical failures only. For whether it is any good:

  $PY -m egpt.score --samples $(dirname "$CKPT")/eval.json

Four blind yes/no questions with real tweets mixed in as controls.
To poke at it by hand:

  $PY -m egpt.chat --ckpt $CKPT
EOF
