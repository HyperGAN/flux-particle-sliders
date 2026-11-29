import pytest
import torch
from particle_slider_merging.task import merge
from safetensors.torch import load_file, save_file


def test_distinct_dev_lora_provider_and_base_gate(tmp_path):
    target = "transformer.transformer_blocks.0.attn.to_q"
    down, up = target + ".lora_A.weight", target + ".lora_B.weight"
    generator = torch.Generator().manual_seed(16)
    sources = []
    for index, rank in enumerate((2, 4)):
        state = {
            down: torch.randn(rank, 3072, generator=generator),
            up: torch.randn(3072, rank, generator=generator),
        }
        file = tmp_path / f"adapter-{index}.safetensors"
        save_file(state, file, metadata={"base_model": "black-forest-labs/FLUX.1-dev"})
        sources.append((file, 0.75 if index == 0 else -0.25))
    merged = tmp_path / "union.safetensors"
    report = merge("flux-1-dev", sources, merged)
    assert report["scores"]["projections"] == 1
    assert load_file(merged)[down].shape == (6, 3072)
    other = tmp_path / "schnell.safetensors"
    save_file(state, other, metadata={"base_model": "black-forest-labs/FLUX.1-schnell"})
    with pytest.raises(ValueError, match="differs"):
        merge("flux-1-dev", [sources[0], (other, 1)], tmp_path / "invalid.safetensors")
