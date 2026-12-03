"""Checkpoint finished pairs around the source-pinned native renderer."""
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .render import RENDER_PROTOCOL, _record, validate_render_request

PUBLICATION_PROTOCOL = "flux-native-render-pair-publication-v1"


def _commit(path, write):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
            parent = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            temporary.unlink(missing_ok=True)


def _committed_images(receipt, expected, pairs, output):
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("saved pair belongs to a different RAW, sampler or render request")
    images = receipt["images"]
    status = receipt["status"]
    if (status not in ("running", "failed", "complete") or len(images) > len(pairs)
            or (status == "complete" and len(images) != len(pairs))):
        raise ValueError("invalid saved pair state")
    if status == "running" and receipt.get("publication_protocol") != PUBLICATION_PROTOCOL:
        raise ValueError("the legacy running pair has no ownership record; use a fresh output directory")
    for row, (label, strength) in zip(images, pairs):
        path = output / f"{label}.png"
        if (row["label"] != label or row["strength"] != strength or not path.is_file()
                or row["output"] != _record(path)):
            raise ValueError(f"saved {label} image differs from its render receipt")
    return images


def render_pair(*, artifact, model_dir, model_lock_sha256, output, prompt, steps=4, seed=7,
                strength=1., device="cpu", precision="bfloat16", resume=False):
    import fcntl
    import torch
    from particle_sliders.inference import open_inference
    from .lifecycle import NATIVE_BACKEND

    output = Path(output).absolute()
    receipt_path = output / "render-receipt.json"
    if resume and not receipt_path.is_file():
        raise ValueError("resume requires the saved render-receipt.json")
    if not resume and output.exists():
        raise FileExistsError("use a fresh native render output directory or pass --resume")
    raw = Path(artifact).read_bytes()
    artifact_record = _record(artifact, raw)
    packet = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    del raw
    if not isinstance(packet, dict) or packet.get("selection") != "raw":
        raise ValueError("original RAW current weights required")
    geometry = packet["specification"]["configuration"]["geometry"]
    validate_render_request(geometry=geometry, prompt=prompt, steps=steps, seed=seed, strength=strength)
    native = dict(prompt=prompt, height=geometry["height"], width=geometry["width"], steps=steps)
    options = dict(model_dir=str(Path(model_dir).absolute()), model_lock_sha256=model_lock_sha256,
                   device=device, base_precision=precision)
    expected = dict(protocol=RENDER_PROTOCOL, artifact=artifact_record,
                    original_artifact_internal_sha256=packet["sha256"], origin=packet["origin"],
                    specification=packet["specification"], selection="raw", ema_decay=None,
                    request=dict(native, seed=seed, ON_strength=strength), options=options,
                    geometry=geometry, matched_OFF_strength=0., native_guidance_scale=0.,
                    true_cfg_scale=1., training_updates=0, teacher_cache_used=False,
                    native_qualification=None)
    expected = json.loads(json.dumps(expected, allow_nan=False))
    pairs = (("OFF", 0.), ("ON", strength))
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        images = []
        if resume:
            saved = json.loads(receipt_path.read_text())
            images = _committed_images(saved, expected, pairs, output)
            if (saved["status"] == "complete"
                    and saved.get("publication_protocol") == PUBLICATION_PROTOCOL):
                return saved
        receipt = dict(expected, publication_protocol=PUBLICATION_PROTOCOL, status="running", images=images)

        def commit_receipt():
            data = (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode()
            _commit(receipt_path, lambda stream: stream.write(data))

        commit_receipt()
        try:
            with open_inference(packet, backend=NATIVE_BACKEND, operation="render", strength=strength,
                                options=options, output_type="pil", native_request=native) as session:
                for label, scale in pairs[len(images):]:
                    image = session.render(strength=scale, seed=seed, output_type="pil", **native)
                    path = output / f"{label}.png"
                    _commit(path, lambda stream: image.save(stream, format="PNG"))
                    images.append(dict(label=label, strength=scale, output=_record(path),
                                       width=image.width, height=image.height, mode=image.mode))
                    commit_receipt()
        except BaseException as error:
            receipt.update(status="failed", error=repr(error), completed_outputs_retained=True)
            commit_receipt()
            raise
        receipt["status"] = "complete"
        commit_receipt()
        return receipt
