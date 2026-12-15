"""Verify the model files and independently validate single or sharded inference output."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

import infer
from evaluation.aorta_roi import native_data
from generation.runtime import drop

COLUMNS = ("case_id", "predicted_label", "probability")


def weight_checks(config, include_initialization=False):
    root = infer.PACKAGE_ROOT / "weights"
    manifest = infer.read_json(root / "manifest.json")["files"]
    declared = {item["role"]: item for item in manifest}
    if len(declared) != len(manifest):
        raise ValueError("weight manifest contains duplicate roles")
    auxiliary = [entry for entry in manifest if entry["kind"] == "segmentation_config"
                 or (include_initialization and entry["kind"] == "training_initialization")]
    verified = 0
    total_bytes = 0

    def check(entry, path):
        nonlocal verified, total_bytes
        if path.stat().st_size != entry["size"] or infer.sha256(path) != entry["sha256"]:
            raise ValueError(f"weight manifest check failed for {entry['role']}")
        drop(path)
        verified += 1
        total_bytes += entry["size"]

    for entry in auxiliary:
        path = (root / entry["path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("auxiliary weight path escaped the package")
        check(entry, path)
    frozen_count = 0
    for entry in config["weights"]:
        if config["status"] == "FROZEN" or entry["role"].startswith("TotalSegmentator"):
            model = declared[entry["role"]]
            if any(model[k] != entry[k] for k in ("size", "sha256")) or "weights/" + model["path"] != entry["path"]:
                raise ValueError("model declaration differs from verified frozen manifests")
            frozen_count += 1
        check(entry, infer.PACKAGE_ROOT / entry["path"])
    return {"frozen_weights": frozen_count, "retrained_weights": len(config["weights"]) - frozen_count,
            "training_initializations": sum(row["kind"] == "training_initialization" for row in auxiliary),
            "verified_bytes": total_bytes, "verified_files": verified}


def portable(row):
    return {k: v for k, v in row.items() if k not in ("path", "mtime_ns")}


def verify_csv(path, receipts):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("unexpected prediction CSV header")
        rows = list(reader)
    expected = [{"case_id": r["case_id"], "predicted_label": str(r["predicted_label"]),
                 "probability": format(r["p_final"], ".17g")} for r in receipts]
    if rows != expected:
        raise ValueError("prediction CSV differs from the case receipts")


def check_run(args, weight_report, config, config_hash):
    protocol = infer.sha256(infer.PROTOCOL_PATH)
    code = infer.source_snapshot_sha256()
    inputs = ([infer.inspect_input(args.input_file)] if args.input_file else
              infer.discover_inputs(args.input_dir, args.case_list, formal=args.formal))
    if args.formal:
        if config["status"] != "FROZEN" or args.case_list or args.input_file:
            raise ValueError("formal verification requires the frozen model and full input directory")
        infer.formal_inputs(inputs, args.input_manifest, config_hash, protocol)
    run = args.run_dir.resolve(strict=True)
    shard_count = args.merge_shards or 1
    if not 1 <= shard_count <= len(inputs):
        raise ValueError("invalid number of inference shards")
    summaries, output = [], []
    minimum, maximum = None, None
    for i in range(shard_count):
        shard = f"gpu{i}" if shard_count > 1 else None
        name = f"input_records_{shard or 'single'}.json"
        queue = infer.read_json(run / name)
        expected = inputs[i::shard_count]
        if queue["config_sha256"] != config_hash or queue["records"] != list(map(portable, expected)):
            raise ValueError("saved inference queue differs from the requested inputs")
        shard_receipts = []
        for record in expected:
            case = record["case_id"]
            image = run / "scta" / f"{case}_enhance.nii.gz"
            receipt = infer.read_json(run / "cases" / f"{case}.json")
            infer.validate_completed_case(receipt, record, run, config, config_hash, protocol,
                                          generated_path=image, code_hash=code)
            volume = np.asarray(native_data(image).dataobj)
            low, high = int(volume.min()), int(volume.max())
            if low == high:
                raise ValueError("sCTA output is a constant volume")
            minimum = low if minimum is None else min(minimum, low)
            maximum = high if maximum is None else max(maximum, high)
            drop(image)
            if args.require_components:
                traced = infer.read_json(run / "cases" / f"{case}.generation.json")["component_hashes"]
                if (not isinstance(traced, dict) or set(traced) != {"v2_int16_sha256", "v4_int16_sha256"}
                        or not all(re.fullmatch(r"[a-f0-9]{64}", v) for v in traced.values())):
                    raise ValueError("native V2 and V4 trace is absent")
            shard_receipts.append(receipt)
        output.extend(shard_receipts)
        summary = infer.read_json(run / ("shards/" + shard + "_summary.json" if shard else "run_summary.json"))
        counts = ("new_member_forwards", "new_member_predictions", "reused_member_predictions")
        expected_members = len(expected) * 5
        if (summary["status"] != "COMPLETE" or summary["shard_id"] != shard
                or any(summary.get(k + "_sha256") != v for k, v in (
                    ("config", config_hash), ("protocol", protocol), ("source_snapshot", code)))
                or summary["cases"] != len(expected)
                or summary["completed_case_ids"] != [row["case_id"] for row in expected]
                or summary["final_member_predictions"] != expected_members
                or any(type(summary[k]) is not int or summary[k] < 0 for k in counts)
                or summary[counts[0]] < summary[counts[1]]
                or summary[counts[1]] + summary[counts[2]] != expected_members):
            raise ValueError("inference summary differs from the validated queue")
        verify_csv(run / ("shards/" + shard + "_predictions.csv" if shard else "predictions.csv"),
                   shard_receipts)
        summaries.append(summary)
    new = sum(item["new_member_forwards"] for item in summaries)
    reused = sum(item["reused_member_predictions"] for item in summaries)
    if args.merge_shards:
        infer.write_summary(output, run, new_member_forwards=new, reused_member_predictions=reused,
                            config_hash=config_hash, protocol_hash=protocol, code_hash=code)
        verify_csv(run / "predictions.csv", sorted(output, key=lambda r: r["case_id"]))
    return {"status": "PASS", "mode": config["status"], "cases": len(output), "shards": shard_count,
            "members": 5 * len(output), "new_member_forwards": new, "reused_member_predictions": reused,
            "observed_scta_hu": [minimum, maximum], "weights": weight_report,
            "config_sha256": config_hash, "protocol_sha256": protocol, "source_snapshot_sha256": code}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input-dir", type=Path)
    inputs.add_argument("--input-file", type=Path)
    parser.add_argument("--case-list", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--config", type=Path, default=infer.CONFIG_PATH)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--merge-shards", type=int, choices=range(2, 33))
    parser.add_argument("--require-components", action="store_true")
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--training-weights", action="store_true", help="Also verify the FlexiCT initialization")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    cfg, config_hash = infer.load_config(args.config)
    if not args.weights_only and not (args.run_dir and (args.input_file or args.input_dir)):
        parser.error("choose --weights-only or supply --run-dir and the inference inputs")
    report = {"status": "PASS", **weight_checks(cfg, include_initialization=args.training_weights)}
    if not args.weights_only:
        report = check_run(args, report, cfg, config_hash)
    if args.report:
        infer.atomic_json(args.report, report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
