#!/usr/bin/env bash
# Prepare a freshly rented GPU box to train EGPT. Run it ON the box.
#
#   bash scripts/setup-gpu.sh
#
# Installs uv, creates the venv with the CUDA build of torch, checks the GPU
# is what you are paying for, and runs 50 steps to measure real throughput --
# so you get a true ETA before committing to a 30,000-step run.

set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\n\033[1m%s\033[0m\n' "$1"; }

say "GPU"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found. This script is for a CUDA box; on a Mac just use the"
  echo "default setup in README.md."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

say "Python environment"
# Runpod's PyTorch images already carry a CUDA build of torch matched to the
# host's CUDA version. Reuse it: installing our own wheel over it risks a
# CUDA mismatch, and the download is gigabytes for no gain.
PREINSTALLED=$(python3 -c 'import torch,sys; sys.stdout.write("yes" if torch.cuda.is_available() else "no")' 2>/dev/null || echo "no")

if [ "$PREINSTALLED" = "yes" ]; then
  python3 -c 'import torch; print(f"  using preinstalled torch {torch.__version__} (CUDA {torch.version.cuda})")'
  python3 -c 'import numpy' 2>/dev/null || pip install --quiet numpy
  mkdir -p .venv/bin
  # A shim, so every later command in this repo can say .venv/bin/python
  # whether the environment is ours or the image's.
  printf '#!/bin/sh\nexec %s "$@"\n' "$(command -v python3)" > .venv/bin/python
  chmod +x .venv/bin/python
else
  echo "  no CUDA torch found; building our own environment"
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv venv --python 3.12
  # The CUDA wheel, not the default PyPI one -- that is the CPU build and
  # would train at about 1% of the speed while nvidia-smi sits at 0%.
  CUDA_TAG=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. '{print ($1 >= 580) ? "cu130" : "cu124"}')
  echo "  installing torch for $CUDA_TAG"
  uv pip install --quiet torch --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
  uv pip install --quiet numpy
fi

say "Checking torch sees the GPU"
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), "torch cannot see the GPU -- wrong wheel, or the driver is unhappy"
name = torch.cuda.get_device_name(0)
mem = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"  {name}, {mem:.0f} GB, torch {torch.__version__}")
print(f"  bf16 supported: {torch.cuda.is_bf16_supported()}")
if not torch.cuda.is_bf16_supported():
    print("  -> falling back to fp32; pass --dtype float32 and expect ~half the speed")
PY

say "Checking the data arrived"
for f in train.bin val.bin tokenizer.json; do
  if [ ! -f "data/processed/$f" ]; then
    echo "  missing data/processed/$f"
    echo "  Upload it from your laptop first:  ./scripts/upload-to-gpu.sh user@host"
    exit 1
  fi
done
.venv/bin/python - <<'PY'
import json, numpy as np
meta = json.load(open("data/processed/meta.json"))
train = np.memmap("data/processed/train.bin", dtype=np.uint16, mode="r")
print(f"  {len(train):,} train tokens, vocab {meta['vocab_size']}")
assert len(train) == meta["train_tokens"], "train.bin is truncated -- the upload did not finish"
PY

say "Measuring throughput (50 steps, nothing is saved)"
# torch.compile is skipped here: it costs a minute or two to warm up, which
# would dominate a 50-step measurement. The real run leaves it on.
.venv/bin/python -m egpt.train --config configs/micro.json \
  --out_dir out/benchmark --max_iters 50 --eval_interval 50 --eval_iters 5 \
  --log_interval 10 --sample_interval 0 --save_interval 0 --compile false 2>&1 | tail -8
rm -rf out/benchmark

say "Ready"
cat <<'EOF'
Start the real run inside tmux, so closing your laptop does not kill it:

  tmux new -s egpt
  .venv/bin/python -m egpt.train --config configs/micro.json 2>&1 | tee out/micro.log

  Ctrl-B then D to detach, `tmux attach -t egpt` to come back.

If the box dies, resume rather than restart:

  .venv/bin/python -m egpt.train --config configs/micro.json --resume

When it finishes, pull the checkpoint back to your laptop:

  rsync -avP user@host:~/EGPT/model/out/micro/ckpt.pt model/out/micro/
EOF
