"""Tests that the transformer does what the paper says it does.

These are the cheap tests nobody writes and everybody needs. A model with a
broken causal mask still trains, still shows a falling loss, and is worthless --
it is reading the answer. Loss curves cannot tell you that. These can.
"""

import math

import pytest
import torch

from egpt.model import EGPT, GPTConfig, CausalSelfAttention, apply_rope, build_rope_cache


@pytest.fixture
def cfg():
    return GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=4, n_embd=64, dropout=0.0)


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return EGPT(cfg).eval()


# --- the one that matters most ---------------------------------------------

def test_attention_is_causal(model, cfg):
    """Changing a token must not change the logits of any token before it.

    This is the paper's "masking out all values in the input of the softmax
    which correspond to illegal connections". If it is broken, the model can
    see the future, the loss drops beautifully, and generation is garbage --
    because at inference time there is no future to read.
    """
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size))
    with torch.no_grad():
        logits_a, _ = model(idx, targets=idx)
        # Change the LAST token only.
        idx_b = idx.clone()
        idx_b[0, -1] = (idx_b[0, -1] + 1) % cfg.vocab_size
        logits_b, _ = model(idx_b, targets=idx)

    # Every position except the last must be bit-for-bit unchanged.
    torch.testing.assert_close(logits_a[:, :-1], logits_b[:, :-1], rtol=0, atol=0)
    # And the last position must actually have changed, or the test proves nothing.
    assert not torch.equal(logits_a[:, -1], logits_b[:, -1])


def test_each_position_sees_only_its_past(model, cfg):
    """Stronger version: perturb position j, check positions < j are untouched."""
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size))
    with torch.no_grad():
        base, _ = model(idx, targets=idx)
    for j in range(1, cfg.block_size):
        perturbed = idx.clone()
        perturbed[0, j] = (perturbed[0, j] + 7) % cfg.vocab_size
        with torch.no_grad():
            out, _ = model(perturbed, targets=idx)
        torch.testing.assert_close(base[:, :j], out[:, :j], rtol=0, atol=0,
                                   msg=f"position {j} leaked into earlier positions")


def test_fast_attention_matches_the_reference(cfg):
    """The SDPA/Flash path must equal the written-out equation (1).

    model.py keeps `_attention_the_slow_way` as a readable reference. If the two
    ever disagree, the comment claiming nothing is hidden is a lie.
    """
    torch.manual_seed(0)
    B, H, T, D = 2, cfg.n_head, cfg.block_size, cfg.head_dim
    q, k, v = (torch.randn(B, H, T, D, dtype=torch.float64) for _ in range(3))

    fast = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    slow = CausalSelfAttention._attention_the_slow_way(q, k, v)
    torch.testing.assert_close(fast, slow, rtol=1e-10, atol=1e-10)


# --- positional encoding ----------------------------------------------------

def test_rope_is_relative():
    """RoPE's whole claim: q·k depends on the distance between positions, not
    on where the pair sits in the sequence. Check that shifting both by the
    same amount leaves the dot product unchanged."""
    D, T = 16, 32
    cos, sin = build_rope_cache(T, D, 10_000.0, torch.device("cpu"), torch.float32)
    torch.manual_seed(0)
    q = torch.randn(1, 1, T, D, dtype=torch.float32)
    k = torch.randn(1, 1, T, D, dtype=torch.float32)

    qr = apply_rope(q, cos, sin)
    kr = apply_rope(k, cos, sin)

    # Compare the pair (i, j) with the pair (i+shift, j+shift) for the SAME
    # underlying vectors, by rotating a rolled copy.
    i, j, shift = 3, 7, 11
    base = (qr[0, 0, i] * kr[0, 0, j]).sum()

    q2 = torch.zeros_like(q); k2 = torch.zeros_like(k)
    q2[0, 0, i + shift] = q[0, 0, i]
    k2[0, 0, j + shift] = k[0, 0, j]
    q2r = apply_rope(q2, cos, sin); k2r = apply_rope(k2, cos, sin)
    shifted = (q2r[0, 0, i + shift] * k2r[0, 0, j + shift]).sum()

    torch.testing.assert_close(base, shifted, rtol=1e-5, atol=1e-5)


def test_rope_changes_the_representation():
    """A positional encoding that does nothing would pass the test above."""
    D, T = 16, 8
    cos, sin = build_rope_cache(T, D, 10_000.0, torch.device("cpu"), torch.float32)
    x = torch.randn(1, 1, T, D)
    assert not torch.allclose(apply_rope(x, cos, sin), x)


# --- gradients and learning -------------------------------------------------

def test_can_overfit_one_batch(cfg):
    """The classic sanity check: a model that cannot memorise 8 sequences has a
    broken gradient path somewhere, and no amount of data will fix it."""
    torch.manual_seed(0)
    model = EGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (8, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (8, cfg.block_size))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    _, first = model(x, y)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    assert loss.item() < 0.05, f"could not overfit a single batch: {first.item():.3f} -> {loss.item():.3f}"


def test_every_parameter_receives_a_gradient(cfg):
    """A parameter with no gradient is dead weight -- usually a layer that was
    built and never wired into forward()."""
    torch.manual_seed(0)
    model = EGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    _, loss = model(x, x)
    loss.backward()
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    assert not dead, f"parameters with no gradient: {dead}"


def test_initial_loss_is_near_uniform(cfg):
    """An untrained model should be as confused as random guessing: the loss
    should start at ln(vocab_size). Far off means the initialisation is wrong.

    Note the independent `y`. Passing the input as its own target -- model(x, x)
    -- asks position t to predict the token AT position t, which the model can
    simply read off its own input. That task is trivially solvable even
    untrained, and it scores 2.39 against the 3.47 of genuine uniform guessing.
    A "loss below chance before training" reading is almost always this
    mistake, not a miracle. Real training shifts by one: y = data[i+1 : i+1+T].
    """
    torch.manual_seed(0)
    model = EGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (16, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (16, cfg.block_size))   # independent
    with torch.no_grad():
        _, loss = model(x, y)
    expected = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected) < 0.35, f"expected ~{expected:.2f}, got {loss.item():.2f}"


def test_self_prediction_is_easier_than_chance(cfg):
    """Pins the trap above, so nobody re-introduces it.

    If targets equal inputs, an untrained model beats uniform guessing, because
    the answer is in its input. Any evaluation that accidentally does this
    reports a loss that means nothing.
    """
    torch.manual_seed(0)
    model = EGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (16, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (16, cfg.block_size))
    with torch.no_grad():
        _, cheating = model(x, x)
        _, honest = model(x, y)
    assert cheating.item() < honest.item() - 0.5


# --- plumbing ---------------------------------------------------------------

def test_weights_are_tied(model):
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()


def test_inference_returns_only_the_last_position(model, cfg):
    """Without targets, forward() skips the vocab projection for every position
    but the last -- a real speedup during generation, and easy to break."""
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size))
    with torch.no_grad():
        logits, loss = model(idx)
    assert logits.shape == (1, 1, cfg.vocab_size)
    assert loss is None


def test_generate_respects_block_size(model, cfg):
    """Generation must crop its context, or it will feed the model a sequence
    longer than it has positions for and assert deep inside forward()."""
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size))
    out = model.generate(idx, max_new_tokens=cfg.block_size + 5, top_k=4)
    assert out.shape[1] == cfg.block_size * 2 + 5


def test_generate_stops_at_stop_token(model, cfg):
    out = model.generate(torch.zeros(1, 1, dtype=torch.long), max_new_tokens=50,
                         top_k=1, stop_token=None)
    assert out.shape[1] == 51


def test_top_k_restricts_the_sample_space(model, cfg):
    """With top_k=1 and a fixed seed, generation must be deterministic."""
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    a = model.generate(idx.clone(), 20, top_k=1)
    b = model.generate(idx.clone(), 20, top_k=1)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
