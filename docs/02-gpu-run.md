# Running micro.json on a rented GPU

The plan for the first real training run, with the numbers it was sized against.

## What you are buying

| | |
|---|---|
| parameters | 25,797,120 (25.8M) |
| context | 256 characters |
| tokens per step | 32,768 |
| steps | 30,000 |
| tokens seen | 983M |
| passes over the corpus | 3.75 |
| arithmetic | ~152 PFLOPs |

Estimated wall clock, assuming 35% model-FLOPs utilisation — a fair figure for a
model this small, where the GPU spends real time waiting on memory rather than
doing maths:

| GPU | time | rough cost |
|---|---|---|
| RTX 4090 | ~44 min | under $0.50 |
| A100 80GB | ~23 min | ~$0.50 |
| H100 | ~7 min | ~$0.30 |

A 4090 is the right buy. The model is too small to use an H100's extra width, so
you would pay more per hour to be bottlenecked somewhere else.

Spot or interruptible instances are roughly half price and fine here, because
`--resume` exists. Pick the cheapest one with 24 GB.

## Buying the GPU, step by step

Prices below were checked in December 2026 and move constantly — read the live
page before you trust them.

**RunPod is the right first choice.** Vast.ai is cheaper but it is a marketplace
of individual hosts, with variable reliability and separately billed bandwidth.
For a 44-minute run the few cents saved are not worth the extra variables.

RunPod RTX 4090: **~$0.34/hr Community Cloud**, ~$0.69/hr Secure Cloud. Billed
per second. Your run costs roughly **$0.25–0.40 including setup time.**

> **The real cost floor is the minimum credit purchase**, not the GPU. RunPod
> wants about $10 up front. You will spend well under a dollar of it; the rest
> stays on your account for the next run. Budget $10 once, not per experiment.

### 1. Account and credit

1. Sign up at [runpod.io](https://www.runpod.io/)
2. Billing → add $10 of credit
3. **Settings → SSH Public Keys** → paste the contents of `~/.ssh/id_ed25519.pub`

   No key yet? `ssh-keygen -t ed25519` then
   `cat ~/.ssh/id_ed25519.pub | pbcopy`

Do step 3 before deploying. Adding a key afterwards means redeploying.

### 2. Deploy the pod

1. **Pods → Deploy**
2. Filter to **RTX 4090**, pick **Community Cloud** (the cheaper tier)
3. **Choose a listing with a public IP.** Without one, direct SSH is
   unavailable and you cannot rsync — see the warning below.
4. Template: **RunPod PyTorch** (any recent version; the script installs its own
   torch regardless)
5. Disk: container 20 GB, **volume 30 GB mounted at `/workspace`**
6. Deploy

### 3. Get the SSH command — the right one

Open the pod → **Connect**. Two options appear, and they are not
interchangeable:

| | |
|---|---|
| "SSH" / basic | Proxied through RunPod. **No scp, no sftp, no rsync.** |
| **"SSH over exposed TCP"** | Direct. **This is the one you need.** |

It looks like `ssh root@213.x.x.x -p 40022 -i ~/.ssh/id_ed25519`. The port is
never 22 and differs per pod.

If only the proxied option is shown, the machine has no public IP or port 22 is
not exposed. Destroy the pod and pick a different listing — adding ports to a
running pod restarts the container and **erases everything outside
`/workspace`**.

### 4. Upload

From `model/` on your laptop, with the host and port from step 3:

```bash
EGPT_REMOTE_DIR=/workspace/EGPT/model ./scripts/upload-to-gpu.sh root@213.x.x.x -p 40022
```

`/workspace` on purpose: it is the persistent volume, so a container restart
does not take your 150 MB upload with it.

**If rsync fails**, RunPod's own CLI needs no SSH at all. On your laptop:

```bash
brew install runpod            # or: pip install runpodctl
cd model/data/processed
runpodctl send train.bin val.bin tokenizer.json meta.json
```

It prints a one-time code. On the pod, in `/workspace/EGPT/model/data/processed`,
run the `runpodctl receive <code>` command it gives you. Clone the code from
GitHub on the pod rather than uploading it.

### 5. Run

```bash
cd /workspace/EGPT/model
bash scripts/setup-gpu.sh          # installs CUDA torch, checks the GPU, benchmarks 50 steps
tmux new -s egpt
.venv/bin/python -m egpt.train --config configs/micro.json 2>&1 | tee out/micro.log
```

`Ctrl-B` then `D` to detach. `tmux attach -t egpt` to return.

### 6. Collect and shut down

```bash
rsync -avP -e "ssh -p 40022" root@213.x.x.x:/workspace/EGPT/model/out/micro/ckpt.pt model/out/micro/
```

Then **Pods → Terminate**. Stopping is not terminating — a stopped pod still
bills for its volume. Terminate when the checkpoint is safely on your laptop.

## Reference: the commands alone

**1. Rent the box.** RunPod, Vast.ai or Lambda. Any 4090 or A100 with 24 GB+ and
a PyTorch or plain Ubuntu image. Note the ssh command it gives you.

**2. Send the code and data** — from your laptop, in `model/`:

```bash
./scripts/upload-to-gpu.sh root@<host> -p <port>
```

About 530 MB, compressed in flight to roughly 150 MB. It sends `train.bin`,
`val.bin`, the tokenizer and the code. It deliberately does **not** send
`firebaseData.json` (1.5 GB) or `masri.txt` (464 MB) — the box only needs the
tokenised output, and re-cleaning the archive there would cost more transfer
than the training costs in GPU time.

**3. Set up and benchmark** — on the box:

```bash
cd EGPT/model
bash scripts/setup-gpu.sh
```

Installs the **CUDA** build of torch (the default PyPI wheel is CPU-only and
would train at about 1% of the speed while `nvidia-smi` reads 0%), verifies the
GPU, checks the upload finished, then runs 50 steps to measure real throughput.
Compare the tokens/s it prints against the table above before committing.

**4. Train, inside tmux** so a dropped connection does not kill the run:

```bash
tmux new -s egpt
.venv/bin/python -m egpt.train --config configs/micro.json 2>&1 | tee out/micro.log
```

`Ctrl-B` then `D` detaches; `tmux attach -t egpt` returns.

If the box dies, resume — do not restart:

```bash
.venv/bin/python -m egpt.train --config configs/micro.json --resume
```

`last.pt` is written every 1,000 steps and carries the optimiser state as well
as the weights. That matters: AdamW's moment estimates take hundreds of steps to
warm back up, so resuming from weights alone throws away real progress.

**5. Bring the checkpoint home:**

```bash
rsync -avP root@<host>:~/EGPT/model/out/micro/ckpt.pt model/out/micro/
```

~100 MB. Then kill the pod — you are billed while it idles.

## What to watch

Training prints bits per character next to the loss.

| bpc | meaning |
|---|---|
| 7.6 | step 0, uniform guessing over 192 characters |
| 2.89 | what the smoke model reached |
| ~2.0 | phrases hold together |
| 1.6–1.9 | the realistic target for this run |
| ~1.5 | fluent enough to post |

Stop and think if: val loss rises while train loss falls for more than a few
thousand steps (overfitting — 3.75 epochs is enough for it), loss goes NaN
(lower the learning rate), or throughput is far below the benchmark (something
else is using the GPU).

## After it finishes

```bash
cd model
./scripts/test.sh out/micro/ckpt.pt
.venv/bin/python -m egpt.eval --ckpt out/micro/ckpt.pt -n 300 --save out/micro/eval.json
.venv/bin/python -m egpt.score --samples out/micro/eval.json
```

Two numbers to check first:

**`copied_5grams`.** 25.8M parameters over 3.75 passes is enough capacity to
memorise rather than learn. The smoke model scored 0.000 because it was far too
small to copy anything. If this run scores high, the apparent quality is
recitation and the honest response is fewer epochs or more data, not a
celebration. Remember the metric is a lower bound.

**`terminated`.** The smoke model emitted `<eot>` only 65% of the time, against
99% for real tweets — it did not reliably know how to stop. `<eot>` is roughly
one token in sixty and the last thing a model learns. If this is still low at
25.8M parameters, it is a real problem and not just undertraining.

Then serve it:

```bash
EGPT_CKPT=model/out/micro/ckpt.pt uvicorn server.app:app --port 8000
```
