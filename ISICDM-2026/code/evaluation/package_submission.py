"""Package verified formal outputs into the challenge ZIP64 and CSV layout."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import infer
from evaluation.verify import verify_csv, weight_checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--submission-dir", type=Path, required=True)
    args = parser.parse_args()
    destination = args.submission_dir.resolve()
    if destination.exists():
        raise FileExistsError("use a new submission output directory")
    cfg, config_sha = infer.load_config()
    protocol_sha = infer.sha256(infer.PROTOCOL_PATH)
    code_sha = infer.source_snapshot_sha256()
    weight_checks(cfg)
    queue = infer.discover_inputs(args.input_dir, formal=True)
    infer.formal_inputs(queue, args.input_manifest, config_sha, protocol_sha)
    receipts = []
    for entry in queue:
        case = entry["case_id"]
        receipt = infer.read_json(args.run_dir / "cases" / f"{case}.json")
        path = args.run_dir / "scta" / f"{case}_enhance.nii.gz"
        infer.validate_completed_case(receipt, entry, args.run_dir, cfg, config_sha, protocol_sha,
                                      generated_path=path, code_hash=code_sha)
        receipts.append(receipt)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="submission-", dir=destination.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        csv_path = stage / "predictions.csv"
        shutil.copyfile(args.run_dir / "predictions.csv", csv_path)
        verify_csv(csv_path, receipts)
        with zipfile.ZipFile(stage / "synthetic_CTA.zip", "w", compression=zipfile.ZIP_STORED,
                             allowZip64=True) as archive:
            for row in receipts:
                path = args.run_dir / row["scta_relative_path"]
                archive.write(path, arcname=path.name)
        os.rename(stage, destination)
    print(json.dumps({"status": "PACKAGED", "cases": len(receipts)}))


if __name__ == "__main__":
    main()
