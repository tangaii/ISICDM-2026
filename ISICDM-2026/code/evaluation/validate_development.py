"""Evaluate held-out development synthesis and diagnosis with authorized references."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from evaluation.aorta_roi import context_from_mask, load_resampled, native_data, read_reference_context
from evaluation.classification_metrics import metrics
from evaluation.generation_metrics import generation_metrics_roi_chunked
from generation.cta_data import split_cases
from generation.generation_v5 import verify_native
from generation.runtime import atomic_json, drop, read_json


def evaluate(case, inference, contexts, masks):
    source, enhanced = Path(case.plain), Path(case.enhance)
    synthetic = inference / "scta" / f"{case.key}_enhance.nii.gz"
    ncct = nib.load(source, mmap=True)
    verify_native(ncct, nib.load(synthetic, mmap=True))
    cta, scta = native_data(enhanced), native_data(synthetic)
    if contexts:
        target, roi, affine = read_reference_context(contexts / f"{case.key}.npz",
                                                     source, enhanced, ncct, cta)
    else:
        roi_dir = masks / case.key
        mask = nib.load(roi_dir / "aorta.nii.gz", mmap=True)
        if read_json(roi_dir / "qc.json")["qc_status"] != "PASS":
            raise ValueError("CTA reference has a pending ROI review")
        target, roi, affine = context_from_mask(ncct, cta, mask)
    generated = load_resampled(nib.as_closest_canonical(scta), roi.shape, affine, order=1)
    measures = generation_metrics_roi_chunked(target, generated, roi)
    prediction = read_json(inference / "cases" / f"{case.key}.json")
    if prediction["status"] != "COMPLETE":
        raise ValueError("development inference is incomplete")
    drop(enhanced)
    drop(synthetic)
    return {"case_id": case.key, "label": case.label, "roi": measures,
            **{key: prediction[key] for key in ("p_c", "p_r", "p_final")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--case-metrics", type=Path, help="Optional private case-level output")
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--reference-contexts", type=Path)
    ref.add_argument("--reference-masks", type=Path)
    args = parser.parse_args()
    _, _, val = split_cases(args.data_run)
    rows = [evaluate(case, args.run_dir, args.reference_contexts, args.reference_masks) for case in val]
    report = {"status": "PASS", "cases": len(rows), "scope": "held-out development validation",
              "synthesis_case_mean": {k: float(np.mean([row["roi"][k] for row in rows])) for k in (
                  "roi_mae_hu", "roi_psnr_db", "roi_ssim_local_3d")},
              "diagnosis": {k: metrics([row["label"] for row in rows], [row[k] for row in rows])
                            for k in ("p_c", "p_r", "p_final")}}
    if args.case_metrics:
        atomic_json(args.case_metrics, rows)
    atomic_json(args.report, report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
