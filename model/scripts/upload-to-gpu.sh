#!/usr/bin/env bash
# Send the code and the prepared corpus to a rented GPU box. Run it on YOUR machine.
#
#   ./scripts/upload-to-gpu.sh root@1.2.3.4
#   ./scripts/upload-to-gpu.sh root@1.2.3.4 -p 40022      # non-standard ssh port
#
# Sends the code, train.bin, val.bin and the tokenizer -- about 530 MB, or
# ~150 MB if your ssh has compression on, which the -z below enables.
#
# Not sent: firebaseData.json (1.5 GB) and masri.txt (464 MB). The GPU box only
# needs the tokenised output, and uploading the raw archive to re-clean it there
# would cost more transfer than the training costs in GPU time.

set -euo pipefail
cd "$(dirname "$0")/.."

HOST="${1:-}"
shift || true
if [ -z "$HOST" ]; then
  cat <<'USAGE'
usage: upload-to-gpu.sh user@host [extra ssh args, e.g. -p 40022 -i ~/.ssh/key]

  EGPT_REMOTE_DIR=/workspace/EGPT/model ./scripts/upload-to-gpu.sh root@1.2.3.4 -p 40022

Everything after user@host is passed to ssh, so -i picks a specific key. Use one
without a passphrase, or rsync prompts for it on every invocation.

On RunPod, use the "SSH over exposed TCP" command from the Connect tab, not the
plain "SSH" one -- the latter is proxied and silently supports no file transfer
at all. If the pod offers only the proxied option it has no public IP, and you
want runpodctl instead:

  cd data/processed && runpodctl send train.bin val.bin tokenizer.json meta.json

Put the remote directory under /workspace, the persistent volume, so a container
restart does not discard the upload.
USAGE
  exit 1
fi

REMOTE_DIR="${EGPT_REMOTE_DIR:-EGPT/model}"
SSH_ARGS=("$@")

for f in data/processed/train.bin data/processed/val.bin data/processed/tokenizer.json; do
  [ -f "$f" ] || { echo "missing $f -- run prepare.py first"; exit 1; }
done

echo "sending to $HOST:$REMOTE_DIR"
ssh "${SSH_ARGS[@]}" "$HOST" "mkdir -p '$REMOTE_DIR/data/processed'"

# -rlptz, not -a: -a implies -o -g (preserve owner and group), and a Runpod
# container refuses chown on its mounted volume. rsync then reports
# "Operation not permitted" per file and exits 23 -- a partial-transfer error --
# even though every byte arrived. Under `set -e` that aborted the script before
# the data was sent at all. Ownership is irrelevant here: everything runs as
# root in the container.
#
# -z compresses in flight: the token files are 2-byte codes over a 192-character
# vocabulary, so they compress to roughly 29% of their size.
RSYNC_OPTS=(-rlptzvP --no-owner --no-group)

rsync "${RSYNC_OPTS[@]}" ${SSH_ARGS:+-e "ssh ${SSH_ARGS[*]}"} \
  egpt configs scripts pyproject.toml \
  "$HOST:$REMOTE_DIR/"

rsync "${RSYNC_OPTS[@]}" ${SSH_ARGS:+-e "ssh ${SSH_ARGS[*]}"} \
  data/processed/train.bin data/processed/val.bin \
  data/processed/tokenizer.json data/processed/meta.json \
  "$HOST:$REMOTE_DIR/data/processed/"

cat <<EOF

Done. On the box:

  cd $REMOTE_DIR
  bash scripts/setup-gpu.sh
EOF
