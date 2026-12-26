"""Explicit local entry points; --help/check never imports Torch or loads models."""
import argparse
import json
from pathlib import Path
from .contracts import BACKEND_NAME, PROTOCOL


def main(argv=None):
    parser = argparse.ArgumentParser(description="New native Flux packed RAW/noEMA cohort; no pretrained qualification claimed")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="allocation-free installed package/profile description")
    cache = sub.add_parser("cache", help="explicit frozen full native positive-response preparation")
    for name in ("model-dir", "model-lock-sha256", "pairs", "output"):
        cache.add_argument("--" + name, required=True)
    cache.add_argument("--device", default="cpu", choices=("cpu", "cuda:0", "cuda:1"))
    cache.add_argument("--base-precision", default="bfloat16", choices=("float32", "bfloat16"))
    cache.add_argument("--height", type=int, default=512); cache.add_argument("--width", type=int, default=512)
    cache.add_argument("--text-tokens", type=int, default=256); cache.add_argument("--steps", type=int, default=4)
    cache.add_argument("--seeds", type=int, nargs="+", default=[7, 19])
    train = sub.add_parser("train", help="exact common config and new owned output; fixed total update budget")
    train.add_argument("--config", required=True); train.add_argument("--output", required=True)
    train.add_argument("--resume"); train.add_argument("--stop-after", type=int)
    train.add_argument("--export-policy", choices=("paired-up-v2", "raw"),
                       help="fresh delivery defaults to paired-up-v2, unmarked resumes keep raw")
    render = sub.add_parser("render-pair", help="RAW-only true native matched OFF/ON PNGs")
    for name in ("artifact", "model-dir", "model-lock-sha256", "output", "prompt"):
        render.add_argument("--" + name, required=True)
    render.add_argument("--device", default="cpu", choices=("cpu", "cuda:0", "cuda:1"))
    render.add_argument("--precision", default="bfloat16", choices=("float32", "bfloat16"))
    render.add_argument("--steps", type=int, default=4); render.add_argument("--seed", type=int, default=7)
    render.add_argument("--strength", type=float, default=1.)
    render.add_argument("--resume", action="store_true", help="continue a saved native RAW pair with the same request")
    args = parser.parse_args(argv)
    if args.command == "check":
        print(json.dumps({"backend": BACKEND_NAME + "_joint2", "protocol": PROTOCOL, "source_profile": "particle-joint2-r16-v1",
            "initialization_policy": "joint2-fresh-downU-sqrt5-bankR2std1-otherKEEP-v1", "selection": "raw", "ema_decay": None,
            "generator_arm": "routed_particle_gan", "particle_bank": [256, 4], "native_pretrained_qualified": False,
            "status": "new implementation Source; actual matching native checks pending"}, indent=2))
    elif args.command == "cache":
        from .contracts import geometry, validate_cache_plan
        pairs = json.loads(Path(args.pairs).read_text())
        validate_cache_plan(pairs, args.seeds, args.steps)
        import torch
        from .native import NativeRuntime
        from .adapter import FluxLoRA
        from .cache import prepare_cache
        shape = geometry(vars(args))
        runtime, adapter = None, None
        try:
            runtime = NativeRuntime(args.model_dir, model_lock_sha256=args.model_lock_sha256,
                device=args.device, precision=args.base_precision, encoder=True)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(0)
                adapter = FluxLoRA(runtime.transformer, image_tokens=shape["image_tokens"],
                                   text_tokens=shape["text_tokens"]).to(runtime.device).attach()
            print(prepare_cache(runtime, adapter, pairs, args.output,
                                geometry=shape, seeds=args.seeds, steps=args.steps))
        finally:
            from particle_sliders.restoration import _restore_all
            _restore_all([*([] if adapter is None else [adapter.close]), *([] if runtime is None else [runtime.close])])
    elif args.command == "train":
        from particle_sliders.execution.session_worker import deliver_native, export_policy, save_checkpoint
        from particle_sliders.lifecycle import SessionConfig
        from . import open_training
        from .formulation import training_config
        raw = training_config(json.loads(Path(args.config).read_text()), resuming=args.resume is not None)
        config = SessionConfig.from_dict(raw)
        policy = export_policy(args.export_policy, args.resume)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        with open_training(config, resume=args.resume) as session:
            def saved(metrics):
                save_checkpoint(session, output / f"FULL-{metrics['step']:06d}.pt", policy)
            stop = session.game.recipe.total_steps if args.stop_after is None else args.stop_after
            if args.resume is not None and session.game.completed_steps == stop > 0:
                saved({"step": stop})
            else:
                session.train(stop_after=args.stop_after, on_step=saved)
            deliver_native(session, output / "RAW.pt", checkpoint=output / f"FULL-{stop:06d}.pt",
                           policy=policy, selection="raw")
    else:
        request = {key: value for key, value in vars(args).items() if key != "command"}
        if args.artifact.endswith(".safetensors"):
            if request.pop("resume"):
                parser.error("render-pair --resume requires an original native RAW checkpoint")
            from .merge import render_pair
        else:
            from .pair_execution import render_pair
        receipt = render_pair(**request)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
