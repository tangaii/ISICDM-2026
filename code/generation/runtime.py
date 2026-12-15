"""Package-local runtime services for the frozen V5 generator."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
GENERATION_ROOT = PACKAGE_ROOT / "code/generation"
WEIGHT_ROOT = PACKAGE_ROOT / "weights"
VENDOR = WEIGHT_ROOT / "generation"
WEIGHTS = {
    "v2": VENDOR / "generator_v2.pt",
    "v4": VENDOR / "generator_v4.pt",
    "v5_refiner": VENDOR / "refiner_v5.pt",
    "totalseg_fast": WEIGHT_ROOT / "totalsegmentator/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth",
    "totalseg_crop": WEIGHT_ROOT / "totalsegmentator/Dataset298_TotalSegmentator_total_6mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth",
}
PRIOR_WEIGHTS = {"totalseg_fast": WEIGHTS["totalseg_fast"], "totalseg_crop": WEIGHTS["totalseg_crop"]}
EXPECTED = {
    "v2": "35e6a60597f5e318cfd6c5b3595a07ef96890b7161953c65be7573218ff273ce",
    "v4": "a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233",
    "v5_refiner": "fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263",
    "totalseg_fast": "1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac",
    "totalseg_crop": "3489323a4b759506ab46b489eb78b72142f2143aea6e6d828604d754bd7a9270",
}

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def drop(path):
    try:
        with Path(path).open("rb") as stream:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass

def checked_weights(roles, declared=None):
    result = {}
    for role in roles:
        item = (declared or {}).get(role, {})
        path = Path(item.get("path", WEIGHTS[role])).resolve(strict=True)
        value = sha256(path)
        expected = item.get("sha256", EXPECTED.get(role))
        if (item.get("size") is not None and path.stat().st_size != item["size"]
                or expected and value != expected):
            raise ValueError(f"weight SHA256 mismatch for {role}: {path}")
        result[role] = {"path": str(path), "sha256": value}
    return result
