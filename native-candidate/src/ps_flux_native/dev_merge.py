"""Compose ordinary FLUX.1 Dev LoRAs on the targets its Diffusers loader serves."""

from functools import cache
import json
from pathlib import Path

MODEL = "flux-1-dev"
BASE = "black-forest-labs/FLUX.1-dev"

# These original NTC exports predate embedded base-model metadata. Their
# immutable Hub model cards declare the Dev base and their LFS hashes bind it.
_LEGACY = {
    "98cf9e9223144711f532792b1175cb864b1b227f7683aa2772833ed2a382fb03",  # Happy
    "e2c416ff4a75b7a95fcb1d24f7ebaafeb428d62b25386c2fc2ac0f372e84e06e",  # Edgy Fashionista
    "a6d41dbee99315e2c86284c38ee886f8f7d883ac94c95f24324dc6233bfce1cc",  # Bokeh
}


@cache
def _target_shapes():
    import torch
    from diffusers import FluxTransformer2DModel
    from transformers import CLIPTextConfig, CLIPTextModel

    # Build only the frozen Dev architecture on meta to check native target
    # paths/widths. No base tensors are allocated and no Hub access occurs.
    with torch.device("meta"):
        transformer = FluxTransformer2DModel(guidance_embeds=True)
        clip = CLIPTextModel(
            CLIPTextConfig(
                hidden_size=768,
                intermediate_size=3072,
                num_hidden_layers=12,
                num_attention_heads=12,
                projection_dim=768,
            )
        )
    return {
        f"{component}.{name}": (layer.in_features, layer.out_features)
        for component, model in [("transformer", transformer), ("text_encoder", clip)]
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear)
    }


def _validate(source, declaration):
    from safetensors import safe_open

    path = Path(source["path"])
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        assertions = [
            meta[key]
            for key in (
                "particle_slider_model",
                "base_model",
                "base_model_name_or_path",
            )
            if meta.get(key)
        ]
        sidecar = path.with_name("adapter_config.json")
        if path.name == "adapter_model.safetensors" and sidecar.is_file():
            value = json.loads(sidecar.read_text()).get("base_model_name_or_path")
            if value:
                assertions.append(value)
        if declaration:
            assertions.append(declaration)
        if (
            any(v not in {MODEL, BASE} for v in assertions)
            or "schnell" in meta.get("ss_sd_model_name", "").lower()
        ):
            raise ValueError("The declared LoRA base differs from FLUX.1 Dev")
        if not assertions and source["sha256"] not in _LEGACY:
            raise ValueError(
                "Supply options.base_model for a FLUX.1 Dev LoRA without base metadata"
            )
        shapes = _target_shapes()
        for key in handle.keys():
            if key.endswith(".alpha"):
                continue
            prefix, sep, suffix = key.rpartition(".lora_")
            if (
                not sep
                or prefix not in shapes
                or suffix
                not in ("A.weight", "B.weight", "A.default.weight", "B.default.weight")
            ):
                raise ValueError(f"Unsupported FLUX.1 Dev projection or tensor {key}")
            shape = handle.get_slice(key).get_shape()
            if (
                len(shape) != 2
                or (shape[1] if suffix.startswith("A.") else shape[0])
                != shapes[prefix][0 if suffix.startswith("A.") else 1]
            ):
                raise ValueError(f"FLUX.1 Dev projection dimensions differ for {key}")


def merge(request):
    from particle_slider_merging.lora import merge as merge_lora

    if request["model"] != MODEL:
        raise ValueError("Expected flux-1-dev")
    for source in request["sources"]:
        _validate(source, request.get("options", {}).get("base_model"))
    return merge_lora(request)
