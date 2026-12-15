"""Build the deduplicated classification cohort and regenerate its NCCT/sCTA cache."""

import argparse
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from classification.views import VERSION, save_view
from generation.cta_data import split_cases
from generation.generation_v5 import V5Pipeline, verify_native
from generation.runtime import atomic_json, read_json, sha256
from infer import (CONFIG_PATH, classifier_inputs, declared_generation,
                   inspect_input, source_snapshot_sha256)


def derive_cohort(data_run):
    fit, tune, val = split_cases(data_run)
    groups = defaultdict(list)
    for case in (*fit, *tune, *val):
        paths = (Path(case.plain), Path(case.enhance))
        groups[tuple(p.stat().st_size for p in paths)].append((case, paths))
    excluded = set()
    for group in groups.values():
        if len(group) < 2:
            continue
        same_bytes = defaultdict(list)
        for case, paths in group:
            same_bytes[tuple(sha256(p) for p in paths)].append(case)
        for duplicates in same_bytes.values():
            if len(duplicates) < 2:
                continue
            if any(case.split != "train" for case in duplicates):
                raise ValueError("byte-identical image pair occurs in validation")
            excluded.update(case.key for case in duplicates)
    train = sorted((c for c in (*fit, *tune) if c.key not in excluded), key=lambda c: c.key)
    val = sorted(val, key=lambda c: c.key)
    if len(train) != 158 or len(val) != 40 or len(excluded) != 2:
        raise ValueError("development case counts differ from the audited classifier protocol")
    for cohort in (train, val):
        if len({c.patient_group for c in cohort}) != len(cohort):
            raise ValueError("duplicate participant groups remain in a classifier split")
    if {c.patient_group for c in train} & {c.patient_group for c in val}:
        raise ValueError("classifier train and validation groups overlap")
    return train, val, sorted(excluded)


def read_generation_config(path):
    config = read_json(path)
    frozen = read_json(CONFIG_PATH)
    declarations = declared_generation(config)
    if set(declarations) != {"v2", "v4", "v5_refiner", "totalseg_fast", "totalseg_crop"}:
        raise ValueError("complete V5 and TotalSegmentator weight declarations are required")
    original = declared_generation(frozen)
    if config["status"] == "FROZEN":
        if declarations != original:
            raise ValueError("the frozen generation weights differ from the formal manifest")
    elif config["status"] == "RETRAINED":
        for name in declarations:
            if name.startswith("totalseg_"):
                if declarations[name] != original[name]:
                    raise ValueError("segmentation identity changed")
            elif declarations[name]["sha256"] == original[name]["sha256"]:
                raise ValueError("the retrained synthesis config refers to a frozen generator")
    else:
        raise ValueError("select a frozen or retrained generation configuration")
    return config, declarations


def prepare_case(case, pipeline, output, lineage):
    stem = output / "views" / case.split / case.key
    sidecar = stem.with_suffix(".json")
    source = Path(case.plain)
    image_record = inspect_input(source)
    context = {"view_protocol": VERSION, "lineage": lineage, "case_id": case.key,
               "patient_group": case.patient_group, "split": case.split, "label": case.label,
               "source_sha256": image_record["sha256"]}
    paths = {k: stem.with_suffix(f".{k}.npy") for k in ("ncct", "scta", "weights")}
    if sidecar.is_file():
        saved = read_json(sidecar)
        if (all(saved.get(k) == v for k, v in context.items())
                and all(p.is_file() and sha256(p) == saved["cache_sha256"][k] for k, p in paths.items())):
            return saved
        raise ValueError("classifier cache identity changed, choose a new cache directory")
    source_identity = {k: image_record[k] for k in ("filename", "size", "sha256")}
    base, local, prior = pipeline.components(source, source_identity, case_id=case.key)
    if local is None:
        raise ValueError("no usable aortic prior for classifier cache")
    scta = output / "scta" / f"{case.key}_enhance.nii.gz"
    scta.parent.mkdir(parents=True, exist_ok=True)
    pipeline.save(scta, pipeline.synthesis(base, local))
    verify_native(nib.load(source, mmap=True), nib.load(scta, mmap=True))
    left, right, bounds, _, _, weights, _ = classifier_inputs(source, scta, prior, output, pipeline.device)
    for k, a in (("ncct", left), ("scta", right), ("weights", weights)):
        save_view(paths[k], a)
    item = {**context, "bounds_dhw": bounds, "source_spacing_z": image_record["spacing"][2],
            "scta_sha256": sha256(scta), "prior_record": prior,
            "files": {k: p.relative_to(output).as_posix() for k, p in paths.items()},
            "cache_sha256": {k: sha256(p) for k, p in paths.items()}}
    atomic_json(sidecar, item)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generation-config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train, val, excluded = derive_cohort(args.data_run)
    cfg, weight_declarations = read_generation_config(args.generation_config)
    output = args.output_dir.resolve()
    reference = {"data_manifest_sha256": sha256(args.data_run / "data_manifest.json"),
                 "generation_status": cfg["status"], "generation_config_sha256": sha256(args.generation_config),
                 "generation_weights": {k: v["sha256"] for k, v in weight_declarations.items()},
                 "inference_code_sha256": source_snapshot_sha256(), "smoke": args.smoke}
    if args.smoke:
        train, val = train[:1], []
    reference_path = output / "lineage.json"
    if reference_path.is_file() and reference != read_json(reference_path):
        raise ValueError("classifier cache run binding changed")
    atomic_json(reference_path, reference)
    pipeline = V5Pipeline(torch.device(args.device), weight_declarations, output / "priors")
    rows = []
    for index, case in enumerate((*train, *val), 1):
        rows.append(prepare_case(case, pipeline, output, reference))
        print(f"Prepared classifier input {index}/{len(train) + len(val)}", flush=True)
    atomic_json(output / "manifest.json", {"lineage": reference, "exclusions": excluded, "cases": rows})


if __name__ == "__main__":
    main()
