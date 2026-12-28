"""The EGPT transformer, written from scratch.

This is a decoder-only transformer. Every class below names the piece of
"Attention Is All You Need" (Vaswani et al., 2017) it corresponds to, and where
we deliberately depart from the paper, a comment says what changed and why.

Shapes use these letters throughout:
    B = batch size
    T = time / sequence length (number of tokens)
    C = channels / embedding dimension (n_embd)
    H = number of attention heads (n_head)
    D = head dimension = C // H
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 256      # context length (the paper's maximum sequence length)
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    rope_theta: float = 10_000.0

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0, "n_embd must divide evenly into n_head"
        return self.n_embd // self.n_head


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root-mean-square layer norm.

    PAPER: used LayerNorm, which subtracts the mean and divides by the standard
    deviation, then applies a learned scale and bias.
    HERE: RMSNorm drops the mean-subtraction and the bias, keeping only the
    division by the RMS and a learned scale. It turns out the re-centering does
    almost nothing for transformers, so this is the same quality for less
    compute and fewer parameters. (Zhang & Sennrich, 2019.)
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in float32 even under bf16 autocast: the mean of squares is
        # the one place where low precision actually bites.
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype) * self.weight)


# ---------------------------------------------------------------------------
# Positional information
# ---------------------------------------------------------------------------

def build_rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype):
    """Precompute the cos/sin tables for rotary position embeddings (RoPE).

    PAPER: added a fixed sinusoidal positional *encoding* to the token
    embeddings at the bottom of the stack, so position entered the model once.
    HERE: RoPE instead *rotates* the query and key vectors by an angle
    proportional to their position, inside every attention layer. Two things
    follow from that. First, the dot product q·k then depends only on the
    distance between the two tokens, which is exactly the thing attention should
    care about. Second, nothing is added to the residual stream, so position
    information cannot be washed out by later layers. (Su et al., 2021.)
    """
    assert head_dim % 2 == 0, "RoPE needs an even head dimension"
    # Each pair of channels gets its own frequency, geometrically spaced -- the
    # same idea as the paper's sinusoids, just applied as a rotation.
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    angles = torch.outer(pos, inv_freq)              # (T, D/2)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x -- shape (B, H, T, D) -- by the cached angles."""
    T = x.size(-2)
    cos = cos[:T].view(1, 1, T, -1)
    sin = sin[:T].view(1, 1, T, -1)
    # Split each head's channels into pairs and treat them as 2-D points.
    x1, x2 = x.float().chunk(2, dim=-1)
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.to(x.dtype)


# ---------------------------------------------------------------------------
# Attention -- section 3.2 of the paper
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention.

    This is the paper's Figure 2 verbatim in spirit:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    computed for n_head heads in parallel, then concatenated and projected.

    Two implementation notes:
      * The three projections W_q, W_k, W_v are fused into one Linear, so a
        single matmul produces Q, K and V. Purely a speed trick; mathematically
        identical to three separate matrices.
      * The softmax(QK^T/sqrt(d_k))V is handed to PyTorch's
        scaled_dot_product_attention, which dispatches to FlashAttention on CUDA.
        Flash never materialises the full T x T attention matrix -- it streams
        the computation in tiles -- so memory goes from O(T^2) to O(T). Same
        numbers, far less memory. A readable reference implementation of what it
        is doing is in `_attention_the_slow_way` below.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.dropout_p = config.dropout

        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)   # W_O in the paper
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, cos, sin):
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, D): heads become a batch dimension so all heads
        # are attended in one call.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Position enters here, not at the embeddings.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # is_causal=True applies the paper's "masking out ... all values in the
        # input of the softmax which correspond to illegal connections", i.e. a
        # token may only attend to itself and the past.
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # concat the heads
        return self.resid_dropout(self.proj(y))

    @staticmethod
    def _attention_the_slow_way(q, k, v):
        """Unused. Kept as the readable version of the line above.

        This is literally equation (1) from the paper. Compare it with the
        scaled_dot_product_attention call to see that nothing is hidden.
        """
        d_k = q.size(-1)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)       # (B, H, T, T)
        T = q.size(-2)
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        att = att.masked_fill(~mask, float("-inf"))            # causal mask
        att = att.softmax(dim=-1)
        return att @ v


# ---------------------------------------------------------------------------
# Feed-forward -- section 3.3 of the paper
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    """Position-wise feed-forward network.

    PAPER: FFN(x) = max(0, xW_1 + b_1)W_2 + b_2  -- two linear layers with a
    ReLU between them, inner dimension 4*d_model.
    HERE: a gated variant. We compute two projections instead of one and
    multiply them, with SiLU on the gate:
        FFN(x) = (SiLU(xW_gate) * xW_up) W_down
    The gate lets the layer suppress channels multiplicatively rather than just
    clipping them at zero, and it measurably beats ReLU for the same parameter
    count. Because gating needs a third matrix, the inner dimension is shrunk
    from 4*C to 8/3*C to keep the parameter count roughly equal.
    (Shazeer, 2020, "GLU Variants Improve Transformer".)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = int(8 * config.n_embd / 3)
        hidden = 64 * ((hidden + 63) // 64)   # round up to a multiple of 64; GPUs like it
        self.gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.up = nn.Linear(config.n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


# ---------------------------------------------------------------------------
# One transformer block
# ---------------------------------------------------------------------------

class Block(nn.Module):
    """A single layer: attention, then feed-forward, each with a residual.

    PAPER: post-norm. Each sublayer computed LayerNorm(x + Sublayer(x)) -- the
    norm sat *after* the residual addition.
    HERE: pre-norm. x + Sublayer(Norm(x)) -- the norm sits *inside* the branch.
    This leaves a clean, unnormalised path from the input embedding all the way
    to the output ("the residual stream"), which is what makes deep stacks train
    without the learning-rate warmup gymnastics the original paper needed.
    Every transformer since about 2019 does it this way.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_attn = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_mlp = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln_attn(x), cos, sin)
        x = x + self.mlp(self.ln_mlp(x))
        return x


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class EGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the embedding matrix and the output matrix are the same
        # parameters. The paper does this too (section 3.4). For a character
        # model the vocabulary is tiny so it saves little memory, but it still
        # helps: the two matrices are forced to agree on what each token means.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        # Scaled init for the two matrices that write into the residual stream.
        # With n_layer blocks each adding to it, the stream's variance would
        # otherwise grow with depth; 1/sqrt(2*n_layer) keeps it stable.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.token_embedding.weight.numel()
        return n

    def _rope(self, device, dtype):
        if self._rope_cache is None or self._rope_cache[0].device != device:
            self._rope_cache = build_rope_cache(
                self.config.block_size, self.config.head_dim,
                self.config.rope_theta, device, torch.float32,
            )
        return self._rope_cache

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) token ids. targets: (B, T) the same sequence shifted by one."""
        B, T = idx.shape
        assert T <= self.config.block_size, f"sequence of {T} exceeds block_size {self.config.block_size}"

        cos, sin = self._rope(idx.device, torch.float32)

        x = self.drop(self.token_embedding(idx))
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.ln_f(x)

        if targets is None:
            # Inference: only the last position matters for the next token, so
            # skip the vocab projection for every earlier one.
            logits = self.lm_head(x[:, [-1], :])
            return logits, None

        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-1,
        )
        return logits, loss

    def configure_optimizers(self, weight_decay: float, lr: float, betas, device_type: str):
        """AdamW, with decay applied only to matrices.

        Weight decay on a 2-D matrix is a sensible regulariser. Applying it to
        1-D parameters -- norm gains, biases -- just drags them toward zero for
        no benefit, so those go in a second group with decay disabled.
        """
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        # The fused kernel is a straight speedup on CUDA and absent elsewhere.
        fused = device_type == "cuda"
        opt = torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)
        return opt, (sum(p.numel() for p in decay), sum(p.numel() for p in no_decay))

    @torch.no_grad()
    def generate_stream(self, idx, max_new_tokens: int, temperature: float = 1.0,
                        top_k: int | None = None, stop_token: int | None = None):
        """generate(), but yielding each token id as it is produced.

        Same sampling, one token at a time, so a caller can print or send it
        immediately instead of waiting for the whole post. The interactive chat
        uses this, and so will the HTTP server's SSE endpoint -- streaming is
        what makes a slow model feel responsive.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, k)[0][..., -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            token = int(next_id[0, 0])
            if stop_token is not None and token == stop_token:
                return
            yield token

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, stop_token: int | None = None):
        """Sample tokens one at a time, feeding each back in.

        temperature < 1 sharpens the distribution (safer, more repetitive),
        > 1 flattens it (wilder). top_k truncates to the k most likely tokens
        before sampling, which removes the long tail of nonsense that a small
        model otherwise emits a few percent of the time.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop to the last block_size tokens: the model has never seen longer.
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, k)[0][..., -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if stop_token is not None and (next_id == stop_token).all():
                break
        return idx
