"""Train the synthesis lineage using authenticated adaptation run profiles."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from infer import CONFIG_PATH, declared_generation
from .cta_data import split_cases
from .robust_cta import choose_generator as choose_robust
from .runtime import PACKAGE_ROOT, atomic_json, read_json, sha256
from .structure_cta import choose_generator as choose_structure
from .train_cta import load_checkpoint, save_checkpoint, setup_cuda


def digest_tensors(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checked_profile(path, digest, recipe):
    if sha256(path) != digest:
        raise ValueError(f"{recipe} training profile SHA256 mismatch")
    profile = read_json(path)
    integers = ("epochs", "batch", "slices", "seed", "patience", "min_epochs")
    if (profile["recipe"] != recipe or any(type(profile[k]) is not int for k in integers)
            or min(profile[k] for k in ("epochs", "batch", "slices")) < 1
            or not 0 <= profile["min_epochs"] <= profile["epochs"]
            or profile["patience"] < 0 or profile["precision"] not in ("bf16", "fp32")
            or type(profile["channels_last"]) is not bool or not profile["initialization_source"]):
        raise ValueError(f"incomplete original {recipe} training configuration")
    return profile


def replace_weight(config, role, path):
    item = next(weight for weight in config["weights"] if weight["role"] == role)
    item.update(path=str(path.resolve(strict=True)), size=path.stat().st_size, sha256=sha256(path))


def fit_global(args, profile, run, workers, initial=None):
    command = [sys.executable, "-m", "generation.fit_global", "--data-run", str(args.data_run),
               "--run", str(run), "--profile", str(profile), "--workers", str(workers)]
    if initial is not None:
        command += ["--init", str(initial)]
    subprocess.run(command, check=True)
    return run / "generator_best.pt"


def lock_blend(run, field, fraction, data_hash):
    path = run / "generator_blend.pt"
    state = load_checkpoint(path)
    selection = read_json(run / "generator_selection.json")
    if state[field] != fraction:
        state[field] = fraction
        save_checkpoint(path, state)
    atomic_json(run / "blend.json", {"status": "COMPLETE", "weight_sha256": sha256(path),
                                    "data_manifest_sha256": data_hash, "inference_fraction": fraction,
                                    "tuning_best_fraction": selection[field], "candidates": state["signature"]})
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--adaptation-plan", type=Path,
                        help="Private manifest backed by the original V3/V4 fitting records")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--reference-contexts", type=Path)
    reference.add_argument("--reference-masks", type=Path)
    parser.add_argument("--v2-only", action="store_true")
    args = parser.parse_args()
    data_hash = sha256(args.data_run / "data_manifest.json")
    fit, tune, val = split_cases(args.data_run)
    if (len(fit), len(tune), len(val)) != (128, 32, 40):
        parser.error("expected the original synthesis data split of 128/32/40")
    args.run.mkdir(parents=True, exist_ok=True)
    v2 = fit_global(args, PACKAGE_ROOT / "configs/generation/v2.json", args.run / "v2", 6)
    if args.v2_only:
        return
    if args.adaptation_plan is None:
        parser.error("V3 and V4 require the original fit profiles and initialization provenance")
    if args.reference_contexts is None and args.reference_masks is None:
        parser.error("V5 training requires the authorized fixed validation ROI contexts or masks")
    cfg = read_json(CONFIG_PATH)
    declared = declared_generation(cfg)
    frozen_v4 = declared["v4"]
    if sha256(frozen_v4["path"]) != frozen_v4["sha256"]:
        raise ValueError("the frozen V1 anchor bundle checksum differs")
    frozen = load_checkpoint(frozen_v4["path"])
    anchor = frozen["previous"]["anchor"]
    forbidden = {digest_tensors(frozen["previous"]["adapted"]), digest_tensors(frozen["adapted"])}
    v1 = args.run / "v1_anchor.pt"
    if v1.is_file():
        if digest_tensors(load_checkpoint(v1)["model"]) != digest_tensors(anchor):
            raise ValueError("extracted V1 anchor changed")
    else:
        save_checkpoint(v1, {"model": anchor, "source_sha256": frozen_v4["sha256"],
                             "source_field": "previous.anchor", "tensor_sha256": digest_tensors(anchor)})
    del frozen, anchor
    plan = read_json(args.adaptation_plan)
    plan_root = args.adaptation_plan.resolve().parent
    lineage_path = args.run / "adaptation_inputs.json"
    lineage = {"plan_sha256": sha256(args.adaptation_plan), "data_manifest_sha256": data_hash,
               "v1_anchor_sha256": sha256(v1), "v2_sha256": sha256(v2)}
    if lineage_path.is_file() and read_json(lineage_path) != lineage:
        raise ValueError("V3/V4 adaptation run binding changed")
    atomic_json(lineage_path, lineage)

    initializations = {"v1_anchor": v1, "v2": v2, "random": None}
    for stage in ("v3", "v4"):
        entry = plan[stage]
        profile_path = plan_root / entry["profile"]
        profile = checked_profile(profile_path, entry["profile_sha256"], stage)
        workers = entry["workers"]
        selection_batch = entry["selection_batch"]
        if type(workers) is not int or workers < 0 or type(selection_batch) is not int or selection_batch < 1:
            raise ValueError(f"invalid loader and selection budget for {stage}")
        source = entry["initialization"]
        if source == "external":
            initial = plan_root / entry["initialization_path"]
            if sha256(initial) != entry["initialization_sha256"]:
                raise ValueError(f"{stage} initialization does not match the original checkpoint")
        else:
            initial = initializations[source]
        if initial is not None and digest_tensors(load_checkpoint(initial)["model"]) in forbidden:
            raise ValueError("a frozen adapted model cannot initialize its own reproduction")
        run = args.run / stage
        initializations[stage] = fit_global(args, profile_path, run, workers, initial)
        setup_cuda(profile["seed"])
        if stage == "v3":
            choose_robust(run, args.data_run, v1, tune, selection_batch, workers)
            lock_blend(run, "v3_fraction", 0.75, data_hash)
        else:
            choose_structure(SimpleNamespace(run=run, prior=args.run / "v3",
                                             batch=selection_batch, workers=workers),
                             args.data_run, tune)
            v4 = lock_blend(run, "fraction", 0.25, data_hash)

    reference_flag = "--reference-contexts" if args.reference_contexts else "--reference-masks"
    subprocess.run([sys.executable, "-m", "generation.fit_refiner", "--data-run", str(args.data_run),
                    "--run", str(args.run / "v5"), "--v2", str(v2), "--v4", str(v4), reference_flag,
                    str(args.reference_contexts or args.reference_masks)], check=True)
    cfg["status"] = "RETRAINED"
    for role, path in (("generator_v2", v2), ("generator_v4", v4),
                       ("generator_v5_refiner", args.run / "v5/refiner_best.pt")):
        replace_weight(cfg, role, path)
    atomic_json(args.run / "generation_system.json", cfg)


if __name__ == "__main__":
    main()
