"""Build fixed CTA-derived validation reference masks with the original ROI QC."""

import argparse
import csv
import os
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
from scipy import ndimage

from generation.cta_data import split_cases
from generation.generation_v5 import V5Pipeline
from generation.runtime import atomic_json, drop, read_json, sha256
from infer import CONFIG_PATH, declared_generation


def check_mask(mask_file, image_file, annotated_span):
    mask = nib.as_closest_canonical(nib.load(mask_file, mmap=True))
    image = nib.as_closest_canonical(nib.load(image_file, mmap=True))
    if mask.shape != image.shape or not np.allclose(mask.affine, image.affine, atol=1e-4):
        raise ValueError("aortic reference and paired CTA geometries differ")
    foreground = np.asarray(mask.dataobj) > 0.5
    occupied = [np.flatnonzero(foreground.any(axis=tuple(k for k in range(3) if k != i)))
                for i in range(3)]
    if any(not len(ids) for ids in occupied):
        raise ValueError("validation reference aorta is empty")
    bounding_box = tuple(slice(int(ids[0]), int(ids[-1]) + 1) for ids in occupied)
    labels, count = ndimage.label(foreground[bounding_box], structure=np.ones((3, 3, 3), dtype=np.uint8))
    sizes = np.bincount(labels.ravel())[1:]
    spacing = float(mask.header.get_zooms()[2])
    z = occupied[2]
    voxels = int(sizes.sum())
    depth = int(z[-1] - z[0] + 1)
    fraction = float(sizes.max() / voxels)
    span = spacing * depth
    coverage = len(z) / depth
    passed = (fraction >= 0.5 and coverage >= 0.75
              and abs(span - annotated_span) <= max(50.0, 0.15 * annotated_span))
    return {"qc_status": "PASS" if passed else "REVIEW", "voxels": voxels,
            "components_26_connected": count, "largest_component_fraction": fraction,
            "z_presence_within_span": coverage, "measured_z_span_mm": span,
            "annotated_z_span_mm": annotated_span}


def build(case, span, run, pipeline):
    source = Path(case.enhance)
    root = run / case.key
    root.mkdir(parents=True, exist_ok=True)
    mask, qc = root / "aorta.nii.gz", root / "qc.json"
    source_hash = sha256(source)
    protocol = {"task": "total", "roi_subset": ["aorta"], "fast": True, "no_derived_masks": True,
                "version": "2.11.0",
                "weights": {name: pipeline.weights[name]["sha256"] for name in ("totalseg_fast", "totalseg_crop")}}
    if mask.is_file() and qc.is_file():
        saved = read_json(qc)
        if (saved["source_sha256"] != source_hash or saved["mask_sha256"] != sha256(mask)
                or saved["annotated_z_span_mm"] != span or saved["protocol"] != protocol):
            raise ValueError("validation reference binding changed")
        return saved
    with tempfile.TemporaryDirectory(prefix="reference-", dir=root) as directory:
        pipeline.segment(input=source, output=Path(directory), task="total", roi_subset=["aorta"],
                         fast=True, nr_thr_resamp=1, nr_thr_saving=1,
                         device=f"gpu:{pipeline.device.index}", quiet=True, no_derived_masks=True)
        generated = Path(directory) / "aorta.nii.gz"
        outcome = check_mask(generated, source, span)
        os.replace(generated, mask)
    outcome.update(source_sha256=source_hash, mask_sha256=sha256(mask), protocol=protocol)
    atomic_json(qc, outcome)
    drop(source)
    drop(mask)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--spans", required=True, type=Path, help="Private CSV with case_id,aorta_z_span_mm")
    parser.add_argument("--case-list", type=Path, help="Optional private subset of development validation IDs")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with args.spans.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    spans = {row["case_id"]: float(row["aorta_z_span_mm"]) for row in rows}
    if len(spans) != len(rows) or any(not np.isfinite(v) or v <= 0 for v in spans.values()):
        parser.error("expected unique case IDs and positive finite aortic spans")
    _, _, val = split_cases(args.data_run)
    if args.case_list:
        keys = set(args.case_list.read_text().split())
        val = [case for case in val if case.key in keys]
        if keys != {case.key for case in val}:
            parser.error("the requested cases must belong to the development validation split")
    if not val or any(case.key not in spans for case in val):
        parser.error("missing validation QC spans")
    cfg = read_json(CONFIG_PATH)
    pipeline = V5Pipeline(args.device, declared_generation(cfg), args.output_dir / "temporary", with_refiner=False)
    pipeline.initialize_segmenter()
    complete = 0
    for i, case in enumerate(val, 1):
        record = build(case, spans[case.key], args.output_dir, pipeline)
        complete += record["qc_status"] == "PASS"
        print(f"Reference mask {i}/{len(val)} {record['qc_status']}", flush=True)
    atomic_json(args.output_dir / "summary.json", {"cases": len(val), "passed": complete,
                                                   "status": "PASS" if complete == len(val) else "REVIEW"})
    if complete != len(val):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
