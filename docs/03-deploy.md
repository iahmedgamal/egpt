# Deploying EGPT to egpt.shankout.dev

Same shape as the other shankout.dev projects: Coolify on a Hetzner VPS, building from
git, terminating SSL and routing the domain itself. Nothing in `docker-compose.yml`
publishes a port or carries a Traefik label, because Coolify owns that layer.

## What makes this deploy different from a normal web app

The model weights are 103 MB and are **not in git**. GitHub refuses files over 100 MB,
and even under the limit every clone would pay for it forever.

Instead `server/Dockerfile` downloads them from the Hugging Face Hub at build time and
verifies a pinned SHA-256:

```dockerfile
ARG MODEL_REPO=shankout/egpt-micro
ARG MODEL_SHA256=1543bc8104d860bd930f351bc2687531cc6684275ae5842473e3bdbbb6ed3a23
RUN curl -fsSL "https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/model.pt" \
      -o /app/checkpoints/model.pt \
 && echo "${MODEL_SHA256}  /app/checkpoints/model.pt" | sha256sum -c -
```

Three consequences worth understanding:

- **The image is self-contained.** A fresh server needs no files copied to it, no volume
  seeded by hand, and no step that lives only in someone's memory.
- **A changed model fails the build.** If the file on the Hub is replaced, the digest no
  longer matches and the build stops. That is the desired behaviour: silently serving a
  different model than the one you tested is worse than a red build.
- **Publishing a new model is a two-step change.** Upload to the Hub, then update
  `MODEL_SHA256` in `docker-compose.yml` and redeploy. Deliberate, not automatic.

## Prerequisites

- Coolify running on the VPS (already there, same instance as the other projects)
- DNS: an `A` record for `egpt.shankout.dev` pointing at the VPS IP
- The GitHub repo reachable by Coolify (it is public)

## Steps

**1. Point DNS.** In your DNS provider, add `egpt` as an `A` record to the VPS IP. Do this
first — certificate issuance needs it to have propagated.

**2. New resource in Coolify.** *+ New* → *Docker Compose* → pick the GitHub repository
and the `main` branch. Set the compose path to `docker-compose.yml` at the repo root.

**3. Let it read the compose file.** Coolify parses it and lists two services, `backend`
and `frontend`. No ports are declared, which is correct.

**4. Set the domain on the frontend service only.** `https://egpt.shankout.dev`, port
`80`. The backend gets **no** domain: it is reached only from the frontend container over
the internal network, which is why nothing has to be exposed publicly.

**5. Environment variables.** Only one matters:

| key | value |
|---|---|
| `EGPT_ORIGINS` | `https://egpt.shankout.dev` |

The browser is served the app and the API from the same origin, so this is a backstop
rather than load-bearing.

**6. Deploy.** The first build is slow — several minutes for the CPU torch wheel plus
103 MB of weights. Later builds reuse the layer cache unless `requirements.txt` or the
model digest changes.

**7. Check it.** Coolify shows the backend as healthy once `/api/health` answers; the
compose healthcheck allows a 60-second `start_period` because loading the model on a cold
CPU container is not instant.

```bash
curl https://egpt.shankout.dev/api/model
# {"params":25797120,...,"step":30000,"val_loss":1.3792,"bpc":1.99}
```

If `params` comes back as `877696`, you are looking at the old smoke model: the digest or
the repo argument is pointing at the wrong file.

## Sizing

The container is CPU-only on purpose. A 25.8M-parameter character model generates at
roughly 50 characters/second on a modest CPU, which is faster than anyone reads, so a GPU
in production would be money spent on nothing. Expect ~1.5 GB of RAM resident: torch's
CPU runtime dominates, not the 103 MB of weights.

## Streaming, and the one nginx setting that matters

Generation is streamed token by token over Server-Sent Events. `web/nginx.conf` sets:

```nginx
proxy_buffering off;
proxy_cache off;
proxy_read_timeout 300s;
```

Without `proxy_buffering off` the proxy holds the whole response until the generation
finishes, and the UI shows nothing for several seconds and then everything at once. The
stream still "works" in that the bytes arrive, which is what makes it an annoying bug to
find.

## Rolling back

Redeploy a previous commit from Coolify's deployment list. Because the model digest is
pinned in `docker-compose.yml`, rolling back the code rolls back the model with it — the
pair always move together.
