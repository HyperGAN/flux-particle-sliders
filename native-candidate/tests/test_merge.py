import torch
from particle_slider_merging.task import merge
from particle_sliders.inference import open_inference
from ps_flux_native import lifecycle
from ps_flux_native.merge import merge as provider
from test_native_cpu import FixtureRuntime, configuration


def test_native_union_on_packed_flux(tmp_path, monkeypatch):
    runtime = FixtureRuntime(tmp_path)
    config = configuration(tmp_path, runtime)
    paths = [tmp_path / name for name in ("first.pt", "second.pt")]
    weights = (0.7, -0.25)
    with lifecycle.open_training(config, runtime=runtime) as train:
        for step, path in enumerate(paths, 1):
            train.train(stop_after=step)
            train.export_inference(path)
    output = tmp_path / "union.safetensors"
    merge("flux-1-schnell", list(zip(paths, weights)), output)
    monkeypatch.setattr(
        lifecycle, "NativeRuntime", lambda *a, **kw: FixtureRuntime(tmp_path)
    )
    options = {
        k: config.options[k]
        for k in ("model_dir", "model_lock_sha256", "device", "base_precision")
    }

    def projections(session):
        branches = session.binding.network.branches
        return [
            branch(
                torch.ones(2, branch.tokens, branch.graph["down"].weight.shape[1])
            ).detach()
            for branch in branches
        ]

    contributions = []
    for path in paths:
        with open_inference(path, options=options, operation="response") as session:
            contributions.append(projections(session))
    with provider.open_inference(
        output, options=options, operation="response"
    ) as merged:
        for actual, a, b in zip(projections(merged), *contributions, strict=True):
            torch.testing.assert_close(
                actual, a * weights[0] + b * weights[1], rtol=0, atol=0
            )
    from ps_flux_native.merge import render_pair

    receipt = render_pair(
        artifact=output,
        model_dir=tmp_path,
        model_lock_sha256=options["model_lock_sha256"],
        output=tmp_path / "images",
        prompt="a x",
        steps=1,
        seed=7,
        strength=0.5,
        device="cpu",
        precision="float32",
    )
    assert receipt["status"] == "complete" and (tmp_path / "images/ON.png").is_file()
