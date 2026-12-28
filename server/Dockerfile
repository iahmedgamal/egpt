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

COPY model/egpt ./model/egpt
COPY model/pyproject.toml ./model/
COPY server ./server

# Checkpoint and tokenizer are mounted at runtime, not baked in: they are
# build artefacts that change every training run, and a checkpoint can be
# hundreds of megabytes.
ENV EGPT_CKPT=/app/checkpoints/ckpt.pt \
    EGPT_TOKENIZER=/app/checkpoints/tokenizer.json \
    EGPT_DEVICE=cpu \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
