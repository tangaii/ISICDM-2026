"""Train one audited 2.5D synthesis stage using an explicit training profile."""

import argparse
import logging
from pathlib import Path

from .cta_data import split_cases
from .cta_models import SliceGenerator
from .runtime import atomic_json, read_json, sha256
from .train_cta import early_stop, load_checkpoint, setup_cuda, train_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    cli = parser.parse_args()
    config = read_json(cli.profile)
    args = argparse.Namespace(**config)
    if args.recipe not in ("v1", "v2", "v3", "v4"):
        parser.error("unknown generator recipe")
    if args.recipe == "v2" and cli.init:
        parser.error("the V2 recipe uses random initialization")
    if args.recipe in ("v3", "v4") and not config.get("initialization_source"):
        parser.error("this adaptation requires the initialization details from the original run")
    if cli.workers < 0:
        parser.error("workers cannot be negative")
    args.generator_init = cli.init
    args.workers = cli.workers
    args.data_run = cli.data_run
    args.run = cli.run
    args.run.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fit, tune, _ = split_cases(args.data_run)
    if cli.smoke:
        if (args.run / "generator_last.pt").exists():
            raise FileExistsError("use a fresh smoke-test output directory")
        fit, tune = fit[:1], tune[:1]
        args.epochs, args.min_epochs, args.patience, args.batch, args.slices = 1, 1, 0, 4, 4
    setup_cuda(args.seed)
    train_generator(args, fit, tune)
    last = load_checkpoint(args.run / "generator_last.pt")
    best_path = args.run / "generator_best.pt"
    best = load_checkpoint(best_path)
    SliceGenerator().load_state_dict(best["model"], strict=True)
    stopping_rule_met = last["epoch"] == args.epochs or early_stop(args, args.recipe, last["epoch"], best["epoch"])
    if not stopping_rule_met:
        raise RuntimeError("generator exited before its configured stopping rule")
    atomic_json(args.run / "training.json", {
        "status": "SMOKE_PASS" if cli.smoke else "COMPLETE",
        "recipe": args.recipe, "epochs": last["epoch"], "best_epoch": best["epoch"],
        "strict_reload": True,
        "best_score": best["best_score"], "weight_sha256": sha256(best_path),
        "profile_sha256": sha256(cli.profile),
        "data_manifest_sha256": sha256(args.data_run / "data_manifest.json"),
        "initialization_source": config.get("initialization_source"),
        "initialization_sha256": None if cli.init is None else sha256(cli.init),
        "best_validation": best["history"][-1],
    })


if __name__ == "__main__":
    main()
