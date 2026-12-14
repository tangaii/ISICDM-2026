"""Prepare the V5 training patches and fit the aortic residual refiner."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import resource
import time

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.aorta_roi import context_from_mask, load_resampled, native_data, read_reference_context
from infer import CONFIG_PATH, declared_generation, inspect_input
from .aorta_v5 import (CaseBatches, PatchDataset, RECIPE, Refiner, SCALES,
                       bounds, correct, loss_function, monitor_case)
from .cta_data import SEED, source_signature, split_cases
from .generation_v5 import V5Pipeline, atomic_npz, inputs_for
from .runtime import PACKAGE_ROOT, atomic_json, drop, read_json, sha256
from .train_cta import load_checkpoint, save_checkpoint, setup_cuda

PROFILE = PACKAGE_ROOT / "configs/generation/v5.json"


class TrainingSynthesis(V5Pipeline):
    def prior(self, *args, **kwargs):
        try:
            return super().prior(*args, **kwargs)
        except ValueError as exc:
            if not str(exc).startswith("aortic prior is empty or too small ("):
                raise
            empty = np.empty((0, 0, 0), dtype=bool)
            return (empty.astype(np.float32), empty, np.eye(4)), None


def reference_for(case, root, mode):
    if mode == "context":
        return root / f"{case.key}.npz"
    directory = root / case.key
    if read_json(directory / "qc.json")["qc_status"] != "PASS":
        raise ValueError("CTA reference has a pending ROI review")
    return directory / "aorta.nii.gz"


def prepare_case(case, pipeline, run, reference_path, reference_mode):
    path = run / "patches" / case.split / f"{case.key}.npz"
    side = path.with_suffix(".json")
    source = Path(case.plain)
    cta = Path(case.enhance)
    identity = inspect_input(source)
    token = {"source": identity["sha256"], "target": sha256(cta),
             "reference": sha256(reference_path) if reference_path else None}
    if path.is_file() and side.is_file():
        saved = read_json(side)
        if saved["inputs"] != token or saved["sha256"] != sha256(path):
            raise ValueError("V5 patch source or cache changed")
        return path
    source_record = {k: identity[k] for k in ("filename", "size", "sha256")}
    base, local, _ = pipeline.components(source, source_record, case_id=case.key)
    values = {"empty": local is None}
    if local is not None:
        values.update(inputs=inputs_for(local), base=local["base"], affine=local["affine"])
    if reference_path is None:
        if local is not None:
            target = load_resampled(nib.as_closest_canonical(native_data(cta)),
                                    local["mask"].shape, local["affine"], order=1)
            values.update(target=target, near=local["near"].astype(np.float32), anchors=local["anchors"])
    else:
        image, target_image = nib.load(source, mmap=True), native_data(cta)
        if reference_mode == "context":
            truth, roi, eval_aff = read_reference_context(reference_path, source, cta, image, target_image)
        else:
            truth, roi, eval_aff = context_from_mask(image, target_image, nib.load(reference_path))
        eval_base = load_resampled(nib.as_closest_canonical(base), roi.shape, eval_aff, order=1)
        values.update(truth=truth, roi=roi, eval_aff=eval_aff, eval_base=eval_base)
        if local is not None:
            box, affine = bounds(local["mask"].shape, local["affine"], base.shape, base.affine)
            values.update(old_native=np.asanyarray(base.dataobj)[box].copy(), native_affine=affine)
    atomic_npz(path, **values)
    atomic_json(side, {"inputs": token, "sha256": sha256(path)})
    drop(cta)
    return path


def projection(path):
    with np.load(path, allow_pickle=False) as data:
        roi, truth, eval_aff, base = (data[k] for k in ("roi", "truth", "eval_aff", "eval_base"))
        if bool(data["empty"]):
            return truth[roi], base[roi], None, None, None, None
        old, native_aff, affine = (data[k] for k in ("old_native", "native_affine", "affine"))
    native = nib.affines.apply_affine(np.linalg.solve(native_aff, eval_aff), np.argwhere(roi))
    valid = np.flatnonzero(((native >= 0) & (native <= np.asarray(old.shape) - 1)).all(axis=1))
    native = native[valid]
    lower = np.floor(native).astype(np.int32)
    fraction = native - lower
    to_correction = np.linalg.solve(affine, native_aff)
    old_values, points, weights = [], [], []
    for corner in product((0, 1), repeat=3):
        indices = np.minimum(lower + corner, np.asarray(old.shape) - 1)
        old_values.append(old[tuple(indices.T)])
        points.append(nib.affines.apply_affine(to_correction, indices).T)
        weights.append(np.prod(np.where(corner, fraction, 1.0 - fraction), axis=1))
    return (truth[roi], base[roi], valid, np.asarray(old_values, dtype=np.float32),
            np.concatenate(points, axis=1), np.asarray(weights, dtype=np.float64))


def monitor(model, held, projections, device):
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = []
        for path in held:
            with np.load(path, allow_pickle=False) as data:
                correction = None if bool(data["empty"]) else correct(model, data["inputs"], device=device)
            futures.append(pool.submit(monitor_case, projections[path], correction))
    return np.asarray([item.result() for item in futures]).mean(axis=0)


def fit(args, config, training, held):
    profile = config["profile"]
    device = torch.device(args.device)
    setup_cuda(SEED, device=device)
    data = PatchDataset(training, profile["patches_per_case"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        projections = dict(zip(held, pool.map(projection, held), strict=True))
    loader = DataLoader(data, batch_sampler=CaseBatches(data, profile["batch"]),
                        num_workers=profile["workers"], pin_memory=True,
                        persistent_workers=profile["workers"] > 0)
    model = Refiner().to(device, memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=profile["learning_rate"],
                                  weight_decay=profile["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=profile["epochs"], eta_min=profile["minimum_learning_rate"])
    latest, selected = (args.run / f"refiner_{suffix}.pt" for suffix in ("last", "best"))
    history, best, best_epoch = [], float("inf"), 0
    if latest.is_file():
        state = load_checkpoint(latest)
        if state["recipe"] != RECIPE or state["config"] != config:
            raise ValueError("V5 recovery requires the same training inputs")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        history, best, best_epoch = (state[k] for k in ("history", "best", "best_epoch"))
    torch.cuda.reset_peak_memory_stats(device)
    needs_stop = len(history) >= profile["min_epochs"] and len(history) - best_epoch >= profile["patience"]
    epochs = range(len(history) + 1, profile["epochs"] + 1) if not needs_stop else ()
    for epoch in epochs:
        started = time.monotonic()
        model.train()
        accum = torch.zeros((), device=device)
        for inputs, goals in loader:
            inputs = inputs.to(device, non_blocking=True, memory_format=torch.channels_last_3d)
            goals = goals.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                correction = model(inputs)
            loss = loss_function(correction, goals)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            accum += loss.detach()
        scheduler.step()
        model.eval()
        scores = monitor(model, held, projections, device)
        best_index = int(np.argmin(scores))
        score, gain = float(scores[best_index]), SCALES[best_index]
        improved = score < best - profile["minimum_improvement_hu"]
        if improved:
            best, best_epoch = score, epoch
        entry = {"epoch": epoch, "train_loss": float(accum / len(loader)), "val_roi_mae_hu": score,
                 "gains": dict(zip(map(str, SCALES), map(float, scores), strict=True)), "selected_gain": gain,
                 "best_epoch": best_epoch, "seconds": time.monotonic() - started,
                 "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 1024**3}
        if not np.isfinite(scores).all() or not np.isfinite(entry["train_loss"]):
            raise RuntimeError("V5 training produced nonfinite metrics")
        history.append(entry)
        state = {"recipe": RECIPE, "config": config, "model": model.state_dict(), "history": history,
                 "best": best, "best_epoch": best_epoch, "gain": gain}
        if improved:
            save_checkpoint(selected, state)
        save_checkpoint(latest, {**state, "scheduler": scheduler.state_dict(),
                                 "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state()})
        atomic_json(args.run / "history.json", history)
        print(f"V5 epoch {epoch}/{profile['epochs']} loss {entry['train_loss']:.5f} ROI MAE {score:.4f} HU",
              flush=True)
        if epoch >= profile["min_epochs"] and epoch - best_epoch >= profile["patience"]:
            break

    weights = load_checkpoint(selected)
    model = Refiner().to(device, memory_format=torch.channels_last_3d).eval()
    model.load_state_dict(weights["model"], strict=True)
    if not torch.count_nonzero(model.head.weight):
        raise RuntimeError("the residual head has no learned update")
    reloaded = monitor(model, held, projections, device)
    chosen = SCALES.index(weights["gain"])
    if float(reloaded[chosen]) != best:
        raise RuntimeError("strictly reloaded V5 validation score changed")
    atomic_json(args.run / "training.json", {
        "status": "SMOKE_PASS" if args.smoke else "COMPLETE", "epochs": len(history),
        "steps": len(history) * len(loader), "training_cases": len(data.paths),
        "excluded_empty_priors": len(data.empty_priors), "validation_cases": len(held),
        "best_epoch": best_epoch, "roi_mae_hu": best, "gain": weights["gain"], "strict_reload": True,
        "weight_sha256": sha256(selected), "initialization": config["generation_inputs"],
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "peak_gpu_gib": max(row["peak_gpu_gib"] for row in history),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--v2", required=True, type=Path)
    parser.add_argument("--v4", required=True, type=Path)
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--reference-contexts", type=Path)
    ref.add_argument("--reference-masks", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    manifest = read_json(args.data_run / "data_manifest.json")
    fitting, tuning, val = split_cases(args.data_run)
    train = sorted((*fitting, *tuning), key=lambda c: c.key)
    if len(train) != 160 or len(val) != 40:
        raise ValueError("V5 requires the original 160/40 paired development cohort")
    references = args.reference_contexts or args.reference_masks
    mode = "context" if args.reference_contexts else "mask"
    profile = read_json(PROFILE)
    if args.smoke:
        profile.update(epochs=1, min_epochs=1, patches_per_case=1, batch=1, workers=0)
        train, val = train[:1], val[:1]

    declarations = declared_generation(read_json(CONFIG_PATH))
    for name, weight in (("v2", args.v2), ("v4", args.v4)):
        actual = sha256(weight)
        if not args.smoke:
            record = read_json(weight.parent / ("training.json" if name == "v2" else "blend.json"))
            if (actual == declarations[name]["sha256"] or record["status"] != "COMPLETE"
                    or record["weight_sha256"] != actual
                    or record["data_manifest_sha256"] != sha256(args.data_run / "data_manifest.json")):
                raise ValueError(f"V5 training requires a completed and corresponding {name} checkpoint")
        declarations[name] = {"path": weight.resolve(), "size": weight.stat().st_size, "sha256": actual}
    config = {"profile": profile, "recipe": RECIPE, "mode": mode, "smoke": args.smoke,
              "profile_sha256": sha256(PROFILE), "data_sha256": sha256(args.data_run / "data_manifest.json"),
              "generation_inputs": {k: v["sha256"] for k, v in declarations.items() if k != "v5_refiner"}}
    used_references = {case.key: reference_for(case, references, mode) for case in val}
    for case in (*train, *val):
        if manifest["source_signature"][case.key] != source_signature(case):
            raise ValueError("paired training sources changed since preparation")
    config["reference_sha256"] = {k: sha256(p) for k, p in used_references.items()}
    binding = args.run / "config.json"
    if binding.is_file() and read_json(binding) != config:
        raise ValueError("V5 run inputs changed")
    atomic_json(binding, config)
    done = args.run / "training.json"
    if done.is_file():
        if read_json(done)["weight_sha256"] != sha256(args.run / "refiner_best.pt"):
            raise ValueError("completed V5 checkpoint checksum differs")
        return
    pipeline = TrainingSynthesis(args.device, declarations, args.run / "priors", with_refiner=False)
    paths = {"train": [], "val": []}
    for i, case in enumerate((*train, *val), 1):
        paths[case.split].append(prepare_case(case, pipeline, args.run, used_references.get(case.key), mode))
        print(f"Prepared V5 input {i}/{len(train) + len(val)}", flush=True)
    del pipeline
    torch.cuda.empty_cache()
    fit(args, config, paths["train"], paths["val"])


if __name__ == "__main__":
    main()
