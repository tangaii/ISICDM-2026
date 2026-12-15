"""Build synthesis views, fit final members and evaluate classifier-only outer folds."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

import infer
from datasets.classification_data import derive_cohort
from evaluation.classification_metrics import metrics
from generation.runtime import atomic_json, read_json, sha256
from generation.train import replace_weight
from .train import validate_folds

MEMBERS = {"C-503": ("system_c", 503), "C-1208": ("system_c", 1208),
           "C-2026": ("system_c", 2026), "R-503": ("residual_aorta", 503),
           "R-1208": ("residual_aorta", 1208)}


def read_predictions(root):
    tables = {}
    for member in MEMBERS:
        path = root / member / "predictions.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len({row["case_id"] for row in rows}):
            raise ValueError("member evaluation contains duplicate case IDs")
        tables[member] = {row["case_id"]: row for row in rows}
    return tables


def ensemble(root):
    members = read_predictions(root)
    index = members["C-503"]
    if not all(table.keys() == index.keys() for table in members.values()):
        raise ValueError("members were evaluated on different case sets")
    result = []
    for case in sorted(index):
        label = int(index[case]["label"])
        if not all(int(table[case]["label"]) == label for table in members.values()):
            raise ValueError("member development targets disagree")
        z_c, z_r = {}, {}
        for member, table in members.items():
            (z_c if member.startswith("C-") else z_r)[member] = float(table[case]["logit"])
        result.append({"case_id": case, "label": label, **infer.fuse_logits(z_c, z_r)})
    return result


def summarize(rows):
    if len(rows) != len({row["case_id"] for row in rows}):
        raise ValueError("evaluation repeated a held participant")
    labels = [row["label"] for row in rows]
    return {key: metrics(labels, [row[key] for row in rows]) for key in ("p_c", "p_r", "p_final")}


def run_members(args, manifest, root, fold=None):
    for member, (branch, seed) in MEMBERS.items():
        if args.branch and args.branch != branch:
            continue
        output = root / member
        command = [sys.executable, "-m", "classification.train", "--branch", branch,
                   "--seed", str(seed), "--cache", str(manifest), "--output", str(output),
                   "--device", args.device]
        if args.pretrained:
            command += ["--pretrained", str(args.pretrained)]
        if fold is not None:
            command += ["--fold", str(fold), "--folds", str(args.folds)]
        subprocess.run(command, check=True)
        report = read_json(output / "training.json")
        if report["status"] != "COMPLETE" or not report["strict_reload"]:
            raise ValueError("a classifier member did not complete training and strict reload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", required=True, type=Path)
    parser.add_argument("--generation-config", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cross-validate", action="store_true")
    parser.add_argument("--folds", type=Path, help="Private original classifier fold manifest")
    parser.add_argument("--branch", choices=("system_c", "residual_aorta"))
    args = parser.parse_args()
    if args.cross_validate and (args.folds is None or args.branch):
        parser.error("outer-fold evaluation requires the original fold manifest and both branches")
    if args.cross_validate:
        training, _, _ = derive_cohort(args.data_run)
        validate_folds([{"case_id": case.key, "patient_group": case.patient_group, "label": case.label}
                        for case in training], read_json(args.folds)["folds"])
    generation = read_json(args.generation_config)
    if not args.prepare_only and generation.get("status") != "RETRAINED":
        parser.error("full classification fitting requires the corresponding retrained synthesizers")
    cache = args.run / "cache"
    manifest = cache / "manifest.json"
    subprocess.run([sys.executable, "-m", "datasets.classification_data", "--data-run", str(args.data_run),
                    "--generation-config", str(args.generation_config), "--output-dir", str(cache),
                    "--device", args.device], check=True)
    if args.prepare_only:
        return
    if args.cross_validate:
        rows, partitions = [], {}
        for fold in range(1, 6):
            root = args.run / "cross_validation" / f"fold-{fold}"
            run_members(args, manifest, root, fold)
            predictions = ensemble(root)
            partitions[str(fold)] = summarize(predictions)
            rows.extend(predictions)
        if len(rows) != 158:
            raise ValueError("outer-fold predictions do not cover the audited cohort")
        atomic_json(args.run / "cross_validation" / "summary.json",
                    {"status": "COMPLETE", "scope": "classifier-only outer folds with fixed synthesis",
                     "folds_sha256": sha256(args.folds), "generation_config_sha256": sha256(args.generation_config),
                     "metrics": summarize(rows), "fold_metrics": partitions})
        return
    final = args.run / "members"
    run_members(args, manifest, final)
    if not args.branch:
        for name in MEMBERS:
            replace_weight(generation, name, final / name / "best.pt")
        destination = args.run / "retrained_system.json"
        atomic_json(destination, generation)
        infer.load_config(destination)
        atomic_json(args.run / "development_metrics.json",
                    {"status": "COMPLETE", "scope": "held-out development validation",
                     "inference_config_sha256": sha256(destination), "metrics": summarize(ensemble(final))})


if __name__ == "__main__":
    main()
