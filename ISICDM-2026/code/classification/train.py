"""Fit and strictly reload the global and aorta-residual classifiers."""

import argparse
import csv
from functools import partial
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
from safetensors.torch import load_file
from scipy.special import expit
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .delta_fusion import DeltaFusionClassifier, FLEXICT
from .preprocess import prepare as prepare_local
from .rdelta_fusion import RDeltaFusion
from .views import as_slices, prepare_pair
from evaluation.classification_metrics import metrics, score
from generation.runtime import PACKAGE_ROOT, atomic_json, drop, read_json, sha256

PROFILE = PACKAGE_ROOT / "configs/classification/training.json"
INIT_SHA = "973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47"


def save(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)
    drop(path)


def save_predictions(path, rows):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case_id", "label", "logit", "probability"))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def validate_folds(train, folds):
    if [row["fold"] for row in folds] != list(range(1, 6)):
        raise ValueError("the fold file must contain five ordered partitions")
    index = {row["case_id"]: row for row in train}
    expected = set(index)
    all_held = []
    for item in folds:
        fit, held = item["train_ids"], item["held_ids"]
        if (fit != sorted(set(fit)) or held != sorted(set(held)) or set(fit) | set(held) != expected
                or set(fit) & set(held)):
            raise ValueError("outer fold does not partition the ordered training cohort")
        groups = [{index[key]["patient_group"] for key in ids} for ids in (fit, held)]
        if groups[0] & groups[1] or {index[key]["label"] for key in held} != {0, 1}:
            raise ValueError("outer fold violates participant isolation or has one held-out class")
        all_held.extend(held)
    if set(all_held) != expected or len(all_held) != len(expected):
        raise ValueError("a patient is missing or repeated across held-out folds")


def cohort(manifest, folds_file, fold, smoke):
    data = read_json(manifest)
    if bool(data["lineage"]["smoke"]) != smoke:
        raise ValueError("smoke and full manifests are distinct")
    if not smoke and data["lineage"]["generation_status"] != "RETRAINED":
        raise ValueError("full classifier training requires corresponding retrained synthesis views")
    index = {}
    for case in data["cases"]:
        if case["case_id"] in index or case["split"] not in ("train", "val"):
            raise ValueError("invalid development sample list")
        for key, relative in case["files"].items():
            if sha256(manifest.parent / relative) != case["cache_sha256"][key]:
                raise ValueError("classifier view checksum differs from its cache manifest")
        index[case["case_id"]] = case
    train = sorted((c for c in index.values() if c["split"] == "train"), key=lambda row: row["case_id"])
    val = sorted((c for c in index.values() if c["split"] == "val"), key=lambda row: row["case_id"])
    if smoke:
        return train[:1], train[:1]
    if len(train) != 158 or len(val) != 40:
        raise ValueError("classifier cohort sizes differ from the original protocol")
    if fold is None:
        return train, val
    folds = read_json(folds_file)["folds"]
    validate_folds(train, folds)
    part = folds[fold - 1]
    return [index[c] for c in part["train_ids"]], [index[c] for c in part["held_ids"]]


def input_for(case, cache_dir, local, device, seed=None):
    arrays = {k: np.load(cache_dir / case["files"][k], mmap_mode="r", allow_pickle=False)
              for k in ("ncct", "scta")}
    bounds = case["bounds_dhw"]
    spacing = case["source_spacing_z"]
    if local:
        cropped = np.stack([a[as_slices(bounds)] for a in arrays.values()])
        weights = np.load(cache_dir / case["files"]["weights"], allow_pickle=False)
        result = prepare_local(cropped, bounds, weights, device, spacing_z=spacing, seed=seed)
    else:
        result = (prepare_pair(arrays["ncct"], arrays["scta"], bounds, device,
                               seed=seed, source_spacing_z=spacing), None)
    for key in arrays:
        drop(cache_dir / case["files"][key])
    return result


def model_for(local, initialization=None):
    model = RDeltaFusion(["aorta"]) if local else DeltaFusionClassifier()
    if initialization is not None:
        tensors = load_file(str(initialization), device="cpu")
        params = {k.removeprefix("backbone."): v for k, v in tensors.items() if k.startswith("backbone.")}
        model.backbone.load_state_dict(params, strict=True)
    return model


def forward(model, inputs, local, weights=None, local_seed=None, training=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if local:
            evidence = model.evidence(*inputs, weights)
            return model.logits(evidence, dropout=training, local_seed=local_seed)[0]
        return model(*inputs).float()


@torch.inference_mode()
def predict(model, samples, read_input, local):
    model.eval()
    rows = []
    for row in samples:
        inputs, weights = read_input(row)
        value = float(forward(model, [a[None] for a in inputs], local,
                              None if weights is None else weights[None], training=False).item())
        if not np.isfinite(value):
            raise ValueError("classifier produced a nonfinite logit")
        rows.append({"case_id": row["case_id"], "label": row["label"],
                     "logit": value, "probability": float(expit(np.float64(value)))})
    return rows


def evaluate(rows):
    return metrics([row["label"] for row in rows], [row["probability"] for row in rows])


def train(args):
    started = time.monotonic()
    local = args.branch == "residual_aorta"
    if args.fold is not None and args.folds is None:
        raise ValueError("outer-fold training requires the external frozen folds")
    hparams = read_json(PROFILE)
    branch = hparams[args.branch]
    if args.seed not in branch["seeds"]:
        raise ValueError("seed is outside the audited recipe")
    if sha256(args.pretrained) != INIT_SHA:
        raise ValueError("FlexiCT initialization SHA256 differs")
    fit, held = cohort(args.cache, args.folds, args.fold, args.smoke)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    epochs = 1 if args.smoke else (branch["fold_epochs"][str(args.seed)]
                                   if args.fold is not None and not local else branch["epochs"])
    batch_size = 1 if args.smoke else hparams["effective_batch"]
    micro = min(batch_size, branch["microbatch"])
    expected_updates = epochs * math.ceil(len(fit) / batch_size)
    config = {"branch": args.branch, "seed": args.seed, "fold": args.fold, "epochs": epochs,
              "updates": expected_updates, "microbatch": micro, "effective_batch": batch_size,
              "features": branch.get("features", []), "pretrained_sha256": INIT_SHA,
              "cache_manifest_sha256": sha256(args.cache), "training_profile_sha256": sha256(PROFILE),
              "folds_sha256": sha256(args.folds) if args.folds else None, "smoke": args.smoke}
    config_path = output / "config.json"
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError("classifier resume configuration differs")
    atomic_json(config_path, config)
    final = output / "training.json"
    best_path = output / "best.pt"
    if final.is_file():
        previous = read_json(final)
        if previous["weight_sha256"] != sha256(best_path):
            raise ValueError("completed classifier checkpoint checksum differs")
        return

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("the classifier training protocol requires BF16")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if local:
        torch.cuda.manual_seed(args.seed)
    resume_path = output / "latest.pt"
    model = model_for(local, None if resume_path.is_file() else args.pretrained).to(device)
    heads = ([p for k, p in model.named_parameters() if not k.startswith("backbone.")] if local else
             [*model.head.parameters(), *model.delta_projection.parameters(), *model.delta_gate.parameters()])
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": hparams["backbone_lr"]},
                                   {"params": heads, "lr": hparams["head_lr"]}],
                                  weight_decay=hparams["weight_decay"])

    def probe():
        params = [model.backbone.blocks[0].attn.qkv.weight]
        if local:
            params.extend((model.ncct_roi[0].weight, model.scta_roi[0].weight, model.local_head[-1].weight))
        return [p.detach().flatten()[::max(1, p.numel() // 128)].float().cpu().clone() for p in params]

    initial = probe()
    read_input = partial(input_for, cache_dir=args.cache.parent, local=local, device=device)
    first_epoch, position, step, running_loss, history, best, validation = 1, 0, 0, 0., [], None, {}
    if resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != config:
            raise ValueError("classifier recovery metadata differs")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, position, step, running_loss, history, best, validation, initial = [
            state[k] for k in ("epoch", "position", "step", "running_loss", "history",
                               "best", "validation", "initial")]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["device_rng"], device)
        del state

    stop_requested = False

    def stop(*_args):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def recover(epoch, next_position, running_loss):
        save(resume_path, {
            "config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "step": step, "epoch": epoch, "position": next_position, "history": history,
            "running_loss": running_loss, "initial": initial, "best": best, "validation": validation,
            "cpu_rng": torch.get_rng_state(), "device_rng": torch.cuda.get_rng_state(device),
        })

    for epoch in range(first_epoch, epochs + 1):
        model.train()
        epoch_seed = args.seed + 100003 * epoch
        order = np.random.default_rng(epoch_seed).permutation(len(fit)).tolist()
        if local:
            order.extend(order[:(-len(order)) % batch_size])
        for start in range(position if epoch == first_epoch else 0, len(order), batch_size):
            if stop_requested:
                recover(epoch, start, running_loss)
                raise SystemExit(75)
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(batch), micro):
                indices = batch[offset:offset + micro]
                cases = [read_input(fit[i], seed=epoch_seed + i) for i in indices]
                labels = torch.tensor([fit[i]["label"] for i in indices], dtype=torch.float32, device=device)
                if local:
                    images = torch.stack([a for a, _ in cases]).unbind(1)
                    weights = torch.stack([w for _, w in cases])
                else:
                    images = torch.stack([a for a, _ in cases], dim=1).unbind(0)
                    weights = None
                logits = forward(model, images, local, weights, args.seed + (step + 1) * 29 + offset)
                loss = binary_cross_entropy_with_logits(logits.float(), labels, reduction="sum") / len(batch)
                loss.backward()
                running_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), hparams["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % 20 == 0:
                print(f"{args.branch} seed {args.seed} epoch {epoch}/{epochs} update {step}/{expected_updates}",
                      flush=True)
            if local and args.fold is None and step in branch["monitor_steps"] and step < expected_updates:
                validation[str(step)] = evaluate(predict(model, held, read_input, local))
                model.train()
        entry = {"epoch": epoch, "steps": step, "loss": running_loss / max(1, len(order) // batch_size)}
        if not local and args.fold is None and epoch in branch["validation_epochs"] and not args.smoke:
            val_metrics = evaluate(predict(model, held, read_input, local))
            entry["validation"] = val_metrics
            if best is None or score(val_metrics) > best["score"]:
                best = {"epoch": epoch, "steps": step, "score": score(val_metrics), "metrics": val_metrics}
                save(best_path, {"model": model.state_dict(), "signature": config, "best": best})
        history.append(entry)
        running_loss = 0.
        if epoch % 5 == 0 or epoch == epochs:
            recover(epoch + 1, 0, running_loss)
        atomic_json(output / "epoch_metrics.json", history)

    if step != expected_updates or len(history) != epochs:
        raise RuntimeError("classifier training budget was not completed")
    drift = [float((p - q).norm()) for p, q in zip(probe(), initial, strict=True)]
    if drift[0] <= 0 or not np.isfinite(drift).all() or (local and not args.smoke and min(drift) <= 0):
        raise RuntimeError("expected classifier parameter changes were not observed")
    if local or args.fold is not None or args.smoke:
        best = {"epoch": epochs, "steps": step, "selection": "fixed_final_epoch"}
        save(best_path, {"model": model.state_dict(), "config": config, "step": step, "best": best})
    candidate = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    del optimizer, model, heads
    torch.cuda.empty_cache()
    model = model_for(local)
    model.load_state_dict(candidate["model"], strict=True)
    del candidate
    model = model.to(device).eval()
    rows = predict(model, held, read_input, local)
    val_metrics = evaluate(rows)
    validation[str(best["steps"])] = val_metrics
    save_predictions(output / "predictions.csv", rows)
    atomic_json(final, {"status": "SMOKE_PASS" if args.smoke else "COMPLETE", "epochs": epochs,
                        "steps": step, "selected": best, "reloaded_metrics": val_metrics, "strict_reload": True,
                        "weight_sha256": sha256(best_path), "probed_parameter_change_l2": drift,
                        "validation": validation, "peak_allocated_bytes": peak_allocated,
                        "peak_reserved_bytes": peak_reserved, "seconds": time.monotonic() - started})
    resume_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("system_c", "residual_aorta"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--pretrained", type=Path, default=FLEXICT)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--folds", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
