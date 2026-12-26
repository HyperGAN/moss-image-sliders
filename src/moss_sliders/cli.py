"""Explicit small smoke tests and opt-in real model execution."""

import argparse
import json
import math
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(description="MOSS-Image signed LoRA concept sliders")
    commands = root.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="CPU, tiny real architecture, no downloads")
    smoke.add_argument("--steps", type=int, default=4)
    smoke.add_argument("--receipt", type=Path)
    commands.add_parser("doctor", help="Report CUDA and NVMe availability; makes no changes")
    cached = commands.add_parser("train-campaign", help="Train GAN-only from a verified frozen cache")
    cached.add_argument("--cache", type=Path, required=True)
    cached.add_argument("--output", type=Path, required=True)
    cached.add_argument("--device", default="cuda:0")
    cached.add_argument("--steps", type=int, default=3840)
    cached.add_argument("--batch-size", type=int, default=8)
    cached.add_argument("--resume", type=Path)
    cached.add_argument("--checkpoint-every", type=int, default=80)
    for name in ("train", "infer", "ui"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--download", action="store_true", help="Allow pinned model downloads (~28 GB)")
        if name == "train":
            cmd.add_argument("--config", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--resume", type=Path, help="Full GAN checkpoint; never an MSE optimizer/export")
            cmd.add_argument("--checkpoint-every", type=int, default=10)
            cmd.add_argument("--lr", type=float, help="Override configured PG generator/base LR")
            cmd.add_argument("--d-lr-mult", type=float,
                             help="Critic LR multiplier; default is the PG preset's 1.5")
        else:
            cmd.add_argument("--adapter", type=Path, required=True)
            cmd.add_argument("--offload", action="store_true")
            if name == "infer":
                cmd.add_argument("--prompt", required=True)
                cmd.add_argument("--scales", type=float, nargs="+", default=[-1, 0, 1])
                cmd.add_argument("--seed", type=int, default=42)
                cmd.add_argument("--width", type=int, default=1024)
                cmd.add_argument("--height", type=int, default=1024)
                cmd.add_argument("--steps", type=int, default=50)
                cmd.add_argument("--guidance", type=float, default=3)
                cmd.add_argument("--output", type=Path, required=True)
    return root


def validate_config(config, *, pg_version="0.11.0", fixture=False):
    required = {"neutral", "positive", "negative", "steps", "rank", "lr", "resolution",
                "rollout_steps", "strength", "seed", "max_sequence_length", "objective",
                "pg_version", "preset", "batch_size"}
    optional = {"d_lr_mult"}
    if not required <= set(config) or set(config) - required - optional:
        raise ValueError(f"Expected config keys: {sorted(required)}")
    from .learning_rates import recipe_overrides
    recipe_overrides(config)
    if (config["objective"], config["pg_version"], config["preset"]) != (
            "engine_gan_only", pg_version, "bispf_optimized"):
        raise ValueError("Training requires the ParticleGAN GAN-only objective with the public bispf_optimized preset")
    for key in ("neutral", "positive", "negative"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be nonempty text")
    for key, lower, upper in [("steps", 1, 10000), ("rank", 1, 128),
                              ("rollout_steps", 2, 50), ("resolution", 16 if fixture else 256, 2048),
                              ("max_sequence_length", 1, 4096), ("seed", 0, 2**32 - 1),
                              ("batch_size", 2, 512)]:
        if type(config[key]) is not int or not lower <= config[key] <= upper:
            raise ValueError(f"{key} must be an integer in [{lower}, {upper}]")
    if config["resolution"] % 16:
        raise ValueError("resolution must be a multiple of 16")
    for key, upper in [("strength", 10), ("lr", 0.1)]:
        if not math.isfinite(config[key]) or not 0 < config[key] <= upper:
            raise ValueError(f"{key} must be positive and <= {upper}")
    return config


# The paired native runtime: fresh joint2 winner first, archived cycle28 recipes second.
PAIRED_PROFILES = ("particle-joint2-r16-v1", "anima-2b-v2")


def main(argv=None, *, runtime_profile=None):
    args = parser().parse_args(argv)
    if runtime_profile is None:
        runtime_profile = PAIRED_PROFILES[0]
        # A missing config keeps the default here; train still reports an output
        # collision before it reads the config below.
        if args.command == "train" and args.config.is_file():
            recipe = json.loads(args.config.read_text())
            if "profile" not in recipe and recipe.get("preset") == "bispf_optimized":
                runtime_profile = "hypergan-hndl-engine"
    pg_version = "0.11.0" if runtime_profile == "hypergan-hndl-engine" else "0.9.1"
    if runtime_profile == "hypergan-hndl-engine":
        from .native_hndl import verify_runtime
        if args.command in ("train", "smoke"):
            verify_runtime()
        pg_version = "0.11.0"
        if args.command in ("train-campaign", "ui"):
            raise RuntimeError("Current MOSS does not qualify legacy cached campaigns or UI; see docs/pg094-current.md")
    if runtime_profile in PAIRED_PROFILES and args.command == "train-campaign":
        raise RuntimeError("Run legacy cached campaigns in their original pinned profile")
    if args.command == "doctor":
        import os
        import shutil
        import torch
        report = {"cuda_available": torch.cuda.is_available(), "devices": []}
        if report["cuda_available"]:
            for index in range(torch.cuda.device_count()):
                report["devices"].append({"name": torch.cuda.get_device_name(index),
                                          "free_total_bytes": torch.cuda.mem_get_info(index)})
        if Path("/mnt/nvme").exists():
            report["nvme"] = {"free_bytes": shutil.disk_usage("/mnt/nvme").free,
                              "read_only": bool(os.statvfs("/mnt/nvme").f_flag & os.ST_RDONLY)}
        print(json.dumps(report, indent=2))
        return
    if args.command == "smoke":
        if not 1 <= args.steps <= 20:
            raise ValueError("Smoke tests are bounded to 1..20 steps")
        if runtime_profile in PAIRED_PROFILES:
            from .paired_smoke import smoke
            result = smoke(args.steps)
        else:
            from .smoke import run_smoke
            result = run_smoke(args.steps, runtime_profile=runtime_profile)
        receipt = json.dumps(result, indent=2)
        if args.receipt:
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            args.receipt.write_text(receipt + "\n")
        print(receipt)
        return
    # Fail on output collisions and invalid settings before loading large components.
    if hasattr(args, "output") and args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if args.command == "train":
        config = json.loads(args.config.read_text())
        for key in ("lr", "d_lr_mult"):
            value = getattr(args, key)
            if value is not None:
                config[key] = value
        if runtime_profile in PAIRED_PROFILES:
            from .paired_joint2 import PROFILE, module_for
            paired = module_for(config.get("profile", PROFILE))
            config = paired.validate(config)
            paired.verify_runtime()
        else:
            config = validate_config(config, pg_version=pg_version)
    elif args.command == "train-campaign":
        if not 1 <= args.steps <= 3840 or not 2 <= args.batch_size <= 512:
            raise ValueError("Invalid campaign steps or batch size")
    elif args.command == "infer":
        if any(not math.isfinite(s) or abs(s) > 3 for s in args.scales):
            raise ValueError("Scales must be finite and in [-3, 3]")
        if args.width <= 0 or args.height <= 0 or args.width % 16 or args.height % 16:
            raise ValueError("Dimensions must be positive multiples of 16")
        if args.steps < 1 or not math.isfinite(args.guidance) or args.guidance < 0:
            raise ValueError("Invalid steps or guidance")
    if args.command in ("train", "train-campaign") and args.checkpoint_every < 1:
        raise ValueError("checkpoint-every must be positive")
    if args.command in ("train", "train-campaign") and args.resume is not None:
        if not (args.resume / "checkpoint.json").is_file() or not (args.resume / "training.pt").is_file():
            raise FileNotFoundError("A complete full GAN checkpoint is required for resume")
    if args.command == "train-campaign":
        from .backend import load_transformer
        from .gan import build_cached_run, prepare_cached_rows, train_to_budget
        provider = prepare_cached_rows(args.cache)
        transformer = load_transformer(device=args.device, local_files_only=True)
        run = build_cached_run(transformer, args.cache, total_steps=args.steps,
                               batch_size=args.batch_size, provider=provider)
        train_to_budget(run, args.output, {"cache": str(args.cache), "steps": args.steps,
                                          "batch_size": args.batch_size},
                        resume=args.resume, checkpoint_every=args.checkpoint_every)
        return
    # Resolve the actual shared dependency before loading any large components.
    if args.command == "train":
        if runtime_profile in PAIRED_PROFILES:
            from .paired_joint2 import module_for
            paired = module_for(config["profile"])
            from .paired_raw import train_to_budget
            build_run = paired.build_run
        else:
            from .gan import build_run, train_to_budget
    else:
        from .sampling import render
    from .backend import load_pipeline
    pipe = load_pipeline(device=args.device, local_files_only=not args.download,
                         training=args.command == "train", offload=getattr(args, "offload", False))
    if args.command == "train":
        from .backend import encode_training_prompts
        contexts = encode_training_prompts(
            pipe, [config[key] for key in ("neutral", "positive", "negative")], args.device,
            config["max_sequence_length"])
        options = {} if runtime_profile in PAIRED_PROFILES else {"runtime_profile": runtime_profile}
        run = build_run(pipe, contexts, config, **options)
        try:
            train_to_budget(run, args.output, config, resume=args.resume, checkpoint_every=args.checkpoint_every)
        finally:
            run.slider.detach()
    else:
        from .artifacts import load_slider
        slider = load_slider(pipe.transformer, args.adapter)
        slider.to(args.device)
        if args.command == "ui":
            from .ui import launch
            launch(pipe, slider)
        else:
            args.output.mkdir(parents=True, exist_ok=False)
            for index, scale in enumerate(args.scales):
                image = render(pipe, slider, args.prompt, scale=scale, seed=args.seed,
                               width=args.width, height=args.height, steps=args.steps,
                               guidance=args.guidance)
                image.save(args.output / f"{index:02d}_scale_{scale:+g}.png")
            (args.output / "generation.json").write_text(json.dumps(
                {key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
