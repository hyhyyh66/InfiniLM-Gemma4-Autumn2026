"""Check that synthetic image and audio signals reach the text head on C550."""

import torch
from transformers import (
    Gemma4AudioConfig,
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Gemma4VisionConfig,
)


def tiny_config():
    text = Gemma4TextConfig(
        vocab_size=512, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, global_head_dim=64, max_position_embeddings=128,
        vocab_size_per_layer_input=512, hidden_size_per_layer_input=16,
        sliding_window=8, layer_types=["sliding_attention", "full_attention"] * 2,
    )
    vision = Gemma4VisionConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, head_dim=16,
        patch_size=4, pooling_kernel_size=2, position_embedding_size=128,
        use_clipped_linears=False,
    )
    audio = Gemma4AudioConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        subsampling_conv_channels=[16, 8], conv_kernel_size=3,
        attention_chunk_size=4, attention_context_left=5,
        attention_context_right=0, output_proj_dims=32, use_clipped_linears=False,
    )
    return Gemma4Config(
        text_config=text, vision_config=vision, audio_config=audio,
        image_token_id=4, boi_token_id=5, eoi_token_id=6, audio_token_id=7,
        boa_token_id=8, eoa_token_index=9, video_token_id=10,
        attn_implementation="eager",
    )


def check(model, ids, key, **inputs):
    # Two forwards with identical text and positions. Only the signal changes.
    def forward():
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       use_cache=False, **inputs)
        last = output.logits[:, -1]
        if last.shape != (1, 512) or last.device != ids.device or not last.isfinite().all():
            raise RuntimeError(f"{key}: invalid text logits")
        return last.clone()

    original = forward()
    torch.testing.assert_close(original, forward(), atol=1e-5, rtol=1e-5)
    inputs[key] = torch.zeros_like(inputs[key])
    delta = (original - forward()).abs().max().item()
    if delta <= 1e-5:
        raise AssertionError(f"{key}: no measurable signal")
    print(key, "repeat OK, max change vs zero", delta, flush=True)


@torch.inference_mode()
def main():
    if not torch.cuda.is_available() or "C550" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("This test requires a MetaX C550")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    model = Gemma4ForConditionalGeneration(tiny_config()).eval().to(device)
    coords = torch.arange(4, device=device)
    xy = torch.stack((coords.repeat(4), coords.repeat_interleave(4)), dim=-1)
    ids = torch.tensor([[2, 5, 4, 4, 4, 4, 6, 25, 26]], device=device)
    check(model, ids, "pixel_values",
          pixel_values=torch.rand(1, 16, 48, device=device),
          image_position_ids=xy[None], mm_token_type_ids=(ids == 4).long())
    ids = torch.tensor([[2, 8] + [7] * 8 + [9, 25, 26]], device=device)
    check(model, ids, "input_features",
          input_features=torch.randn(1, 32, 16, device=device),
          input_features_mask=torch.ones(1, 32, device=device, dtype=torch.bool))


if __name__ == "__main__":
    main()
