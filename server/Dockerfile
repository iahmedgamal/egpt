# Build context is the repo root, not server/ -- the API imports the model
# package from model/egpt, so both directories have to be in the image.
FROM python:3.12-slim

WORKDIR /app

# CPU-only torch. The CUDA wheel is ~2.5 GB and a 25M-parameter character model
# generates fast enough on a CPU that a GPU in production would be money spent
# on nothing.
COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cpu

# The trained weights come from the Hugging Face Hub, not from git. A 103 MB
# checkpoint in the repository would be downloaded by every clone forever, and
# GitHub refuses files over 100 MB anyway.
#
# The digest is pinned, so the build fails loudly if the published file ever
# changes under us rather than silently serving a different model. Re-pin it
# deliberately when publishing a new one:
#   shasum -a 256 model/out/hf/model.pt
ARG MODEL_REPO=shankout/egpt-micro
ARG MODEL_REVISION=main
ARG MODEL_SHA256=1543bc8104d860bd930f351bc2687531cc6684275ae5842473e3bdbbb6ed3a23

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/checkpoints \
    && base="https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}" \
    && curl -fsSL "$base/model.pt"       -o /app/checkpoints/model.pt \
    && curl -fsSL "$base/tokenizer.json" -o /app/checkpoints/tokenizer.json \
    && echo "${MODEL_SHA256}  /app/checkpoints/model.pt" | sha256sum -c - \
    && apt-get purge -y curl && apt-get autoremove -y

COPY model/egpt ./model/egpt
COPY model/pyproject.toml ./model/
COPY server ./server

# Both were fetched above and verified, so the image is self-contained: no
# volume to populate by hand, and nothing to forget when the server is rebuilt.
ENV EGPT_CKPT=/app/checkpoints/model.pt \
    EGPT_TOKENIZER=/app/checkpoints/tokenizer.json \
    EGPT_DEVICE=cpu \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
