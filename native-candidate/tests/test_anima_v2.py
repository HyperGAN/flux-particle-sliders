"""The released native Transformer geometry with small random CPU weights."""
from types import SimpleNamespace
import json

from diffusers import FluxPipeline, FluxTransformer2DModel
from particle_sliders.backends import ResponseRow
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.inference import open_inference
from ps_flux_native import anima_v2, joint2, paired
from ps_flux_native.formulation import BACKEND, CYCLE28_BACKEND, HISTORICAL, JOINT2_BACKEND, training_config
from ps_flux_native import open_training
from ps_flux_native.cache import CONDITION_POLICY, write_row
from ps_flux_native.contracts import PROTOCOL, file_hash, geometry
import torch
import pytest


def test_archived_policy_requires_resume():
    fresh = {"backend": HISTORICAL, "options": {}}
    assert training_config(fresh)["backend"] == BACKEND == JOINT2_BACKEND
    archived_paired = {"backend": CYCLE28_BACKEND, "options": {}}
    assert training_config(archived_paired, resuming=True) == archived_paired
    archived = dict(fresh, options={"pg_version": "0.16.0"})
    with pytest.raises(ValueError, match="resume an archived training checkpoint"):
        training_config(archived)
    assert training_config(archived, resuming=True) == archived


def runtime():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(4)
        transformer = FluxTransformer2DModel(in_channels=64, out_channels=64,
            num_layers=1, num_single_layers=1, attention_head_dim=8, num_attention_heads=2,
            joint_attention_dim=12, pooled_projection_dim=8, guidance_embeds=False,
            axes_dims_rope=(2, 2, 4)).requires_grad_(False).eval()
    return SimpleNamespace(close=lambda: None, helper=FluxPipeline, transformer=transformer, device=torch.device("cpu"), dtype=torch.float32,
                           identity={"qualification": "tiny random native FLUX.1 fixture"})


@pytest.mark.parametrize("product", [joint2, anima_v2], ids=["joint2", "archived-anima-2b-v2"])
@pytest.mark.parametrize("size", [64, 192], ids=["small", "large-penalty"])
def test_paired_transformer_train_restore(tmp_path, monkeypatch, size, product):
    shape = geometry(dict(height=size, width=size, text_tokens=3))
    rt = runtime()
    adapter, backend = product.attach(rt, shape, training=False)
    cache = tmp_path / "cache"
    cache.mkdir()
    rows = []
    generator = torch.Generator().manual_seed(29)
    try:
        for i in range(2):
            embeds = torch.randn(1, 3, 12, generator=generator)
            condition = dict(embeds=embeds, pooled=torch.randn(1, 8, generator=generator), text_ids=torch.zeros(3, 3),
                image_ids=FluxPipeline._prepare_latent_image_ids(1,size//16,size//16,"cpu",torch.float32), guidance=None)
            row = ResponseRow(condition, dict(condition, embeds=embeds+.35), condition,
                              torch.randn(1, shape["image_tokens"], 64, generator=generator), timestep=torch.tensor(350.+i*200))
            rows.append(write_row(cache, i, backend.prepare(row)))
    finally:
        adapter.close()
    index = cache / "index.json"
    index.write_text(json.dumps(dict(protocol=PROTOCOL, model=rt.identity, geometry=shape,
        condition_policy=CONDITION_POLICY, response_shape=[1,shape["image_tokens"],64], rows=rows)))
    lock = tmp_path / "flux-model.lock.json"
    lock.write_text('{"qualification":"tiny fixture"}')
    # A fresh config names the historical backend and is routed to joint2; archived
    # anima-2b-v2 configs name their own backend.
    config = SessionConfig(HISTORICAL if product is joint2 else product.NAME, "tiny-native-flux-paired",
        model_dir=str(tmp_path), model_lock_sha256=file_hash(lock), cache_dir=str(cache),
        cache_index_sha256=file_hash(index), device="cpu", base_precision="float32", steps=2,
        height=size, width=size, text_tokens=3)
    with open_training(config, runtime=runtime()) as first:
        if size == 192:
            assert first.game.rows[0].target.shape == (1, 144, 64)
        first.train(stop_after=1)
        packet = first.checkpoint()
        first.train()
        expected = first.export_inference()
    with open_training(config, runtime=runtime(), resume=packet) as replay:
        replay.train()
        raw = replay.export_inference()
        expected_off = replay.evaluate(0, strength=0)
        expected_on = replay.evaluate(0, strength=1)
        native_row = replay.game.rows[0].row
    assert not torch.equal(expected_off, expected_on)
    assert raw["sha256"] == expected["sha256"]
    assert packet["payload"]["game"]["config"]["pg_version"] == "0.18.1"
    assert packet["payload"]["game"]["config"]["backend"]["fresh_initialization"]["formulation"] == product.PROFILE
    assert raw["specification"]["configuration"]["architecture"]["formulation"] == product.PROFILE
    monkeypatch.setattr(paired, "load_runtime", lambda _: runtime())
    if product is joint2 and size == 64:
        from particle_sliders.export_v2 import verify_receipt
        from particle_sliders.execution.session_worker import export_policy
        from ps_flux_native.cli import main
        path = tmp_path / "session.json"
        path.write_text(json.dumps(config.as_dict()))
        train = ["train", "--config", str(path)]
        main([*train, "--output", str(tmp_path / "first"), "--stop-after", "1"])
        full = tmp_path / "first/FULL-000001.pt"
        assert export_policy(None, full) == "paired-up-v2"
        assert verify_receipt(tmp_path / "first/RAW.pt")["training_sha256"] == file_hash(full)
        main([*train, "--output", str(tmp_path / "second"), "--resume", str(full)])
        assert verify_receipt(tmp_path / "second/RAW.pt")["policy"] == "paired-up-v2"
        assert torch.load(tmp_path / "second/FULL-000002.pt", weights_only=True)["payload"]["game"]["completed_steps"] == 2
    with open_inference(raw, backend=product.NATIVE_BACKEND, operation="response",
                        options={"model_dir":str(tmp_path), "model_lock_sha256":file_hash(lock)}) as session:
        request = dict(latent=native_row.latent, condition=native_row.neutral, timestep=native_row.timestep)
        torch.testing.assert_close(session.response(strength=0, **request), expected_off)
        torch.testing.assert_close(session.response(strength=1, **request), expected_on)
