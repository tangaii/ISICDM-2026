"""Measure voxel, spatial, prior and classification differences on paired inference runs."""

import argparse
import hashlib
import json
from pathlib import Path

from isal import igzip
import numpy as np
from scipy import ndimage

from evaluation.aorta_roi import native_data
from evaluation.classification_metrics import metrics
from generation.aorta_v5 import soft_prior
from generation.runtime import atomic_json, drop, read_json, sha256


def scale(path):
    import nibabel as nib

    image = nib.load(path, mmap=True)
    return image.get_data_dtype().str, image.dataobj.slope, image.dataobj.inter


def payload_sha(path):
    digest = hashlib.sha256()
    with igzip.open(path, "rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def image_differences(left, right, uncompressed_sha=False):
    l, r = native_data(left), native_data(right)
    exact = {"shape": l.shape == r.shape, "affine": np.array_equal(l.affine, r.affine),
             "dtype_and_scaling": scale(left) == scale(right)}
    for name in ("qform", "sform"):
        la, lc = getattr(l, f"get_{name}")(coded=True)
        ra, rc = getattr(r, f"get_{name}")(coded=True)
        exact[name] = bool(lc == rc and np.array_equal(la, ra))
    if not exact["shape"]:
        raise ValueError("cannot compare voxels for images of different dimensions")
    a, b = np.asarray(l.dataobj), np.asarray(r.dataobj)
    max_hu, different, sum_hu = 0., 0, 0.
    for i in range(0, l.shape[-1], 24):
        difference = abs(a[..., i:i + 24].astype(np.float32) - b[..., i:i + 24])
        max_hu = max(max_hu, float(difference.max()))
        different += int(np.count_nonzero(difference))
        sum_hu += float(difference.sum(dtype=np.float64))
    result = {"identical": exact, "voxels": int(a.size), "different_voxels": different,
              "max_abs_hu": max_hu, "sum_abs_hu": sum_hu, "compressed_bytes_equal": sha256(left) == sha256(right)}
    if uncompressed_sha:
        result["uncompressed_bytes_equal"] = payload_sha(left) == payload_sha(right)
    drop(left)
    drop(right)
    return result


def prior_differences(left, right):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        exact = {k: np.array_equal(a[k], b[k]) for k in ("plain", "mask", "affine")}
        exact["soft"] = exact["mask"]
        if not exact["mask"] and a["mask"].shape == b["mask"].shape:
            soft = [soft_prior(ndimage.distance_transform_edt(~x["mask"])) for x in (a, b)]
            exact["soft"] = np.array_equal(*soft)
        return exact


def classifier_differences(left, right):
    return {key: max(abs(left[key][name] - right[key][name]) for name in left[key])
            if isinstance(left[key], dict) else abs(left[key] - right[key])
            for key in ("z_c", "z_r", "p_c_members", "p_r_members", "p_c", "p_r", "p_final", "predicted_label")
            if key in right}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--case-list", type=Path)
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--reference-scta", type=Path)
    parser.add_argument("--reference-priors", type=Path)
    parser.add_argument("--reference-probabilities", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if not args.reference_run and not args.reference_scta:
        parser.error("provide a reference run or an archived synthesis directory")
    ids = (args.case_list.read_text().split() if args.case_list else
           read_json(args.run_dir / "run_summary.json")["completed_case_ids"])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("comparison case list must contain unique IDs")
    probabilities = read_json(args.reference_probabilities) if args.reference_probabilities else None
    images, priors, predictions, components, observed = [], [], [], [], []
    for case in ids:
        receipt = read_json(args.run_dir / "cases" / f"{case}.json")
        alt_receipt = None
        if args.reference_run:
            alt_receipt = read_json(args.reference_run / "cases" / f"{case}.json")
            if receipt["input_sha256"] != alt_receipt["input_sha256"]:
                raise ValueError("reference run used different NCCT data")
            trace = args.reference_run / "component_hashes" / f"{case}.json"
            if trace.exists():
                expected = read_json(trace)
            else:
                expected = read_json(args.reference_run / "cases" / f"{case}.generation.json")["component_hashes"]
            actual = read_json(args.run_dir / "cases" / f"{case}.generation.json")["component_hashes"]
            if expected and actual:
                components.append({k: expected[k] == actual[k] for k in expected})
        origin = args.reference_scta if args.reference_scta else args.reference_run / "scta"
        name = f"{case}_enhance.nii.gz"
        images.append(image_differences(args.run_dir / "scta" / name, origin / name,
                                       uncompressed_sha=bool(args.reference_run)))
        if alt_receipt:
            priors.append(prior_differences(args.run_dir / receipt["prior"]["cache"]["path"],
                                            args.reference_run / alt_receipt["prior"]["cache"]["path"]))
        elif args.reference_priors:
            priors.append(prior_differences(args.run_dir / receipt["prior"]["cache"]["path"],
                                            args.reference_priors / f"{case}_plain_0000.npz"))
        if probabilities:
            alt_receipt = probabilities[case]
            observed.append((alt_receipt["label"], receipt["p_final"]))
        if alt_receipt:
            predictions.append(classifier_differences(receipt, alt_receipt))
    total = sum(row["voxels"] for row in images)
    report = {
        "cases": len(ids), "equal_geometry_counts": {k: sum(row["identical"][k] for row in images)
                                                    for k in images[0]["identical"]},
        "identical_voxel_cases": sum(not row["different_voxels"] for row in images),
        "different_voxels": sum(row["different_voxels"] for row in images), "compared_voxels": total,
        "volume_max_abs_hu": max(row["max_abs_hu"] for row in images),
        "volume_mean_abs_hu": sum(row["sum_abs_hu"] for row in images) / total,
        "compressed_sha256_matches": sum(row["compressed_bytes_equal"] for row in images),
    }
    if args.reference_run:
        report["uncompressed_sha256_matches"] = sum(row["uncompressed_bytes_equal"] for row in images)
    if priors:
        report["identical_prior_counts"] = {k: sum(row[k] for row in priors) for k in priors[0]}
    if components:
        report["identical_component_counts"] = {k: sum(row[k] for row in components) for k in components[0]}
    if predictions:
        report["prediction_max_abs_difference"] = {k: max(row[k] for row in predictions) for k in predictions[0]}
        report["class_changes"] = sum(row.get("predicted_label", 0) != 0 for row in predictions)
    if observed:
        report["validation_metrics"] = metrics(*zip(*observed))
    atomic_json(args.report, report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
