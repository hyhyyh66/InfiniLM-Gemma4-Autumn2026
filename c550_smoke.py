"""Offline Gemma 4 component checks. No pretrained weights or CPU inference."""

import inspect
import json
import math

import torch
import torch.nn.functional as F
import transformers
from transformers import Gemma4ForCausalLM, Gemma4TextConfig


def grouped_attention(q, k, v, window=None):
    """Gemma 4 scaling = 1. Queries align with the suffix of the KV sequence."""
    batch, heads, nq, dim = q.shape
    kv_heads, nk = k.shape[1:3]
    if heads % kv_heads or nq > nk or (window is not None and window < 1):
        raise ValueError("bad attention geometry")
    offset = torch.arange(nq, device=q.device)[:, None] + nk - nq
    age = offset - torch.arange(nk, device=q.device)
    allowed = age >= 0
    if window is not None:
        allowed = allowed & (age < window)
    # Group Q heads instead of copying K and V for every query head.
    query = q.reshape(batch, kv_heads, -1, dim)
    scores = (query @ k.transpose(-1, -2)).view(batch, heads, nq, nk)
    probs = scores.masked_fill(~allowed, -torch.inf).softmax(-1, dtype=torch.float32)
    return (probs.to(v.dtype).reshape(batch, kv_heads, -1, nk) @ v).reshape_as(q)


def check_attention(device):
    errors = []
    for nq, nk in [(7, 7), (8, 8), (9, 9), (1, 9), (3, 17)]:
        q = torch.randn(2, 4, nq, 32, device=device)
        k, v = torch.randn(2, 2, 2, nk, 32, device=device).unbind()
        for window in (None, 8):
            mask = torch.ones(nq, nk, dtype=torch.bool, device=device).tril(nk - nq)
            if window:
                mask = mask.triu(nk - nq - window + 1)
            ref = F.scaled_dot_product_attention(
                q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
                attn_mask=mask, scale=1.0,
            )
            out = grouped_attention(q, k, v, window)
            torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
            errors.append((out - ref).abs().max().item())
    print("attention", len(errors), "max_abs", max(errors), flush=True)


def check_model(device):
    cfg = Gemma4TextConfig(
        vocab_size=512, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, global_head_dim=64, max_position_embeddings=128,
        vocab_size_per_layer_input=512, hidden_size_per_layer_input=16,
        sliding_window=8, layer_types=["sliding_attention", "full_attention"] * 2,
        attn_implementation="eager",
    )
    model = Gemma4ForCausalLM(cfg).eval().to(device)
    ids = torch.randint(3, cfg.vocab_size, (1, 20), device=device)
    text = model.model
    dim = cfg.hidden_size_per_layer_input
    identity = F.embedding(ids, text.embed_tokens_per_layer.weight) * math.sqrt(dim)
    identity = identity.reshape(1, 20, cfg.num_hidden_layers, dim)
    expected = text.get_per_layer_inputs(ids)
    torch.testing.assert_close(identity, expected)
    print("PLE lookup", list(expected.shape), "OK", flush=True)

    # Compare the same prefix with and without incremental KV state.
    name = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    output = model(ids[:, :7], use_cache=True)
    errors = []
    for n in range(8, 21):
        cache = getattr(output, name, None)
        if cache is None:
            raise RuntimeError("missing KV cache")
        output = model(ids[:, n-1:n], use_cache=True, **{name: cache})
        new = output.logits[:, -1]
        full = model(ids[:, :n], use_cache=False).logits[:, -1]
        if new.device != device or full.device != device or not torch.isfinite(new).all():
            raise RuntimeError("invalid logits or device")
        torch.testing.assert_close(new, full, atol=1e-3, rtol=1e-3)
        errors.append((new - full).abs().max().item())
    return {"cached_steps": len(errors), "max_abs": max(errors), "weights": "tiny-random"}


@torch.inference_mode()
def main():
    if not torch.cuda.is_available() or "C550" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("This test requires a MetaX C550")
    # Distinct GEMM shapes can round differently with the image's default "high".
    # Use full float32 for the parity checks, keeping BF16 as its own test.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    print(torch.cuda.get_device_name(0), torch.__version__, transformers.__version__, flush=True)
    print("float32 matmul", torch.get_float32_matmul_precision(), flush=True)
    mat = torch.ones((256, 256), device=device, dtype=torch.bfloat16)
    torch.testing.assert_close(mat @ mat, torch.full_like(mat, 256), atol=0, rtol=0)
    print("BF16 matmul OK", flush=True)
    check_attention(device)
    print(json.dumps(check_model(device)))


if __name__ == "__main__":
    main()
