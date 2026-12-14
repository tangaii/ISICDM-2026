#!/usr/bin/env python3
"""Recreate the two defense figures from four authorized, anonymized examples."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

import nibabel as nib
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from evaluation.aorta_roi import context_from_mask, load_resampled, read_reference_context
from evaluation.generation_metrics import HU_MIN, HU_MAX, generation_metrics_roi_chunked


WW, WL = 800.0, 200.0
HU_LOW, HU_HIGH = WL - WW / 2.0, WL + WW / 2.0
ERROR_MAX = 419.9474560546873

INK = "#202523"
MUTED = "#626d67"
GREEN = "#3f7561"
GREEN_DARK = "#174b3c"
GREEN_LIGHT = "#9bb4a7"
ERROR = "#ad615b"
TRACK = "#edf1ee"
GRID = "#dce2de"

ENGLISH = "Liberation Serif"


def crop_for_slice(mask_slice: np.ndarray, spacing_xy: tuple[float, float], side_mm: float,
                   margin_mm: float = 0.0) -> tuple[slice, slice, tuple[int, int, int, int]]:
    points = np.argwhere(mask_slice)
    if points.size == 0:
        raise ValueError("Selected E07 slice has no reference aortic ROI")
    low = points.min(axis=0)
    high = points.max(axis=0) + 1
    center = (low + high - 1) / 2
    size_x = max(8, int(math.ceil(side_mm / spacing_xy[0])))
    size_y = max(8, int(math.ceil(side_mm / spacing_xy[1])))
    if margin_mm:
        size_x = max(size_x, int(math.ceil((high[0] - low[0]) * 1.5 + margin_mm / spacing_xy[0])))
        size_y = max(size_y, int(math.ceil((high[1] - low[1]) * 1.5 + margin_mm / spacing_xy[1])))
    x0 = max(0, int(round(center[0] - size_x / 2)))
    x1 = min(mask_slice.shape[0], x0 + size_x)
    y0 = max(0, int(round(center[1] - size_y / 2)))
    y1 = min(mask_slice.shape[1], y0 + size_y)
    x0, x1 = max(0, x1 - size_x), min(mask_slice.shape[0], x0 + size_x)
    y0, y1 = max(0, y1 - size_y), min(mask_slice.shape[1], y0 + size_y)
    return slice(x0, x1), slice(y0, y1), (int(low[0]), int(low[1]), int(high[0]), int(high[1]))


def draw_image(ax, record: dict, z: int, column: str, crop: tuple[slice, slice]):
    x_slice, y_slice = crop
    if column == "error":
        ax.imshow(record["real"][x_slice, y_slice, z].T, origin="lower", cmap="gray",
                  vmin=HU_LOW, vmax=HU_HIGH, interpolation="bilinear", aspect="equal")
        error = record["error"][x_slice, y_slice, z].T.copy()
        error[~record["eval_roi"][x_slice, y_slice, z].T] = np.nan
        result = ax.imshow(error, origin="lower", cmap="inferno", vmin=0.0, vmax=ERROR_MAX,
                           interpolation="nearest", aspect="equal", alpha=0.88)
        ax.set_axis_off()
        return result

    volume = record["ncct"] if column == "ncct" else record["real"] if column == "real" else record["generated"]
    ax.imshow(volume[x_slice, y_slice, z].T, origin="lower", cmap="gray",
              vmin=HU_LOW, vmax=HU_HIGH, interpolation="bilinear", aspect="equal")
    if column == "ncct":
        prior = record["prior_e07"][x_slice, y_slice, z].T.astype(float)
        if prior.any():
            ax.contour(prior, levels=[0.5], colors=[GREEN_LIGHT], linewidths=1.15,
                       origin="lower", alpha=0.98)
    ax.set_axis_off()
    return None


def probability_panel(ax, row: pd.Series) -> None:
    labels = ["全局诊断分支", "局部增强诊断分支", "最终融合"]
    probabilities = [float(row.p_global), float(row.p_local_aorta), float(row.p_final)]
    correctness = [bool(row.global_correct), bool(row.local_correct), bool(row.correct)]
    y_positions = [2, 1, 0]
    ax.set_xlim(-1.15, 1.28)
    ax.set_ylim(-0.72, 2.72)
    ax.axvline(0.5, color="#49564f", linestyle=(0, (4, 3)), linewidth=1.35, zorder=0)
    for label, probability, correct, y in zip(labels, probabilities, correctness, y_positions):
        color = GREEN_DARK if label == "最终融合" else GREEN if correct else ERROR
        ax.barh(y, 1.0, height=0.52, color=TRACK, edgecolor="none", zorder=0)
        ax.barh(y, probability, height=0.52, color=color, edgecolor="none", zorder=1)
        ax.text(-0.25, y, label, ha="right", va="center", color=INK,
                fontsize=13.5, fontproperties=FONT_CJK)
        ax.text(-0.20, y, "正确" if correct else "错误", ha="left", va="center",
                color=GREEN_DARK if correct else ERROR, fontsize=10.8,
                fontproperties=FONT_CJK_BOLD)
        value_x = probability + 0.035 if probability < 0.91 else 1.025
        ax.text(value_x, y, f"{probability:.4f}", ha="left", va="center",
                color=INK, fontsize=13.0, fontfamily=ENGLISH)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1.0"], fontsize=12.5, fontfamily=ENGLISH)
    ax.tick_params(axis="x", length=3.5, width=0.8, color=MUTED, pad=5)
    ax.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(0.8)


def case_information(ax, row: pd.Series) -> None:
    ax.set_axis_off()
    true_label = "主动脉夹层" if int(row.true_label) == 1 else "非主动脉夹层"
    prediction = "主动脉夹层" if int(row.predicted_label) == 1 else "非主动脉夹层"
    ax.text(0.00, 0.90, row.case_id, transform=ax.transAxes, ha="left", va="top",
            fontsize=24, color=GREEN_DARK, fontfamily=ENGLISH, fontweight="bold")
    ax.text(0.00, 0.70, f"真实类别\n{true_label}\n预测类别\n{prediction}",
            transform=ax.transAxes, ha="left", va="top", fontsize=11.5,
            color=INK, fontproperties=FONT_CJK, linespacing=1.25)
    ax.text(0.00, 0.24,
            f"MAE   {float(row.roi_mae_hu):.2f} HU\nPSNR  {float(row.roi_psnr_db):.2f} dB\nSSIM  {float(row.roi_ssim):.4f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=13.0,
            color=INK, fontfamily=ENGLISH, linespacing=1.65)


def render_page(selected: pd.DataFrame, case_records: dict[str, dict], destination: Path) -> None:
    headers = ["病例与指标", "平扫CT", "真实CTA", "生成CTA", "绝对误差", "夹层阳性概率"]
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor="white")
    grid = fig.add_gridspec(
        2, 6, left=0.026, right=0.986, top=0.905, bottom=0.115,
        hspace=0.17, wspace=0.065,
        width_ratios=[1.72, 2.45, 2.45, 2.45, 2.45, 4.25],
    )
    _, _, col_lefts, col_rights = grid.get_grid_positions(fig)
    for index, label in enumerate(headers):
        fig.text((col_lefts[index] + col_rights[index]) / 2.0, 0.932, label,
                 ha="center", va="center", fontsize=17.0, color=INK,
                 fontproperties=FONT_CJK_BOLD)

    error_artist = None
    error_axis = None
    for row_index, row in enumerate(selected.itertuples(index=False)):
        record = case_records[row.case_id]
        z = int(row.mechanism_e07_slice if row.case_id in {"F01", "F02"} else row.representative_e07_slice)
        roi_slice = record["eval_roi"][:, :, z]
        spacing = tuple(float(np.linalg.norm(record["local_affine"][:3, index])) for index in range(2))
        x_slice, y_slice, _ = crop_for_slice(roi_slice, spacing, side_mm=92.0)
        axes = [fig.add_subplot(grid[row_index, column]) for column in range(6)]
        for ax in axes:
            ax.set_facecolor("white")
        case_information(axes[0], row)
        draw_image(axes[1], record, z, "ncct", (x_slice, y_slice))
        draw_image(axes[2], record, z, "real", (x_slice, y_slice))
        draw_image(axes[3], record, z, "generated", (x_slice, y_slice))
        error_artist = draw_image(axes[4], record, z, "error", (x_slice, y_slice))
        error_axis = axes[4]
        probability_panel(axes[5], row)

    if error_artist is not None and error_axis is not None:
        box = error_axis.get_position()
        colorbar_ax = fig.add_axes([box.x0 + box.width * 0.13, 0.052, box.width * 0.72, 0.012])
        colorbar = fig.colorbar(error_artist, cax=colorbar_ax, orientation="horizontal",
                                ticks=[0, 100, 200, 300, ERROR_MAX])
        colorbar.ax.set_xticklabels(["0", "100", "200", "300", f"{ERROR_MAX:.2f}"])
        colorbar.ax.tick_params(labelsize=10.5, length=2.5, width=0.7, pad=3)
        colorbar.set_label("HU", fontsize=11.5, labelpad=1, fontfamily=ENGLISH)

    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=240)
    plt.close(fig)


def load_case(spec, manifest_dir):
    def path(key):
        return (manifest_dir / spec[key]).resolve(strict=True)

    ncct, cta, synthetic = (
        nib.as_closest_canonical(nib.load(path(key), mmap=True))
        for key in ("ncct", "cta", "scta")
    )
    for volume in (cta, synthetic):
        if volume.shape != ncct.shape or not np.allclose(volume.affine, ncct.affine, atol=1e-5, rtol=0):
            raise ValueError(f"native image geometries differ for {spec['case_id']}")
    if "reference_context" in spec:
        target, roi, affine = read_reference_context(path("reference_context"), path("ncct"), path("cta"),
                                                     ncct, cta)
    else:
        target, roi, affine = context_from_mask(ncct, cta, nib.load(path("reference_mask"), mmap=True))
    generated = load_resampled(synthetic, roi.shape, affine, order=1)
    record = {
        "ncct": np.clip(load_resampled(ncct, roi.shape, affine, order=1), HU_MIN, HU_MAX),
        "real": np.clip(target, HU_MIN, HU_MAX),
        "generated": np.clip(generated, HU_MIN, HU_MAX),
        "local_affine": affine,
        "eval_roi": roi,
    }
    record["error"] = np.abs(record["generated"] - record["real"])
    if not np.isfinite(record["error"]).all():
        raise ValueError("nonfinite pixels in displayed images")
    if path("prior").name.endswith(".npz"):
        with np.load(path("prior"), allow_pickle=False) as previous:
            hard_mask, hard_affine = previous["mask"], previous["affine"]
    else:
        prior = nib.load(path("prior"), mmap=True)
        hard_mask, hard_affine = np.asanyarray(prior.dataobj) > 0, prior.affine
    transform = np.linalg.solve(hard_affine, affine)
    record["prior_e07"] = ndimage.affine_transform(
        hard_mask.astype(np.uint8, copy=False), transform[:3, :3], transform[:3, 3],
        output_shape=roi.shape, order=0, mode="constant", cval=0, prefilter=False).astype(bool)
    return record


def derive_row(spec, record):
    roi = record["eval_roi"]
    count = roi.sum(axis=(0, 1))
    candidates = np.flatnonzero(count >= 100)
    if not len(candidates):
        candidates = np.flatnonzero(count)
    error = record["error"]
    mae = np.array([float(error[:, :, z][roi[:, :, z]].mean()) for z in candidates])
    slices = {"representative_e07_slice": int(candidates[np.argmin(np.abs(mae - np.median(mae)))]),
              "mechanism_e07_slice": int(candidates[np.argmax(mae)])}
    measures = generation_metrics_roi_chunked(record["real"], record["generated"], roi)
    metrics = {"roi_mae_hu": measures["roi_mae_hu"], "roi_psnr_db": measures["roi_psnr_db"],
               "roi_ssim": measures["roi_ssim_local_3d"]}
    # Cross-check the supplied, frozen figure inputs against the authorized images.
    for field, actual in {**slices, **metrics}.items():
        if field in spec and not np.isclose(spec[field], actual, atol=1e-6, rtol=0):
            raise ValueError(f"supplied {field} differs for {spec['case_id']}")
    label = int(spec["true_label"])
    pg, pl, pf = (float(spec[k]) for k in ("p_global", "p_local_aorta", "p_final"))
    if label not in (0, 1) or not all(0 <= p <= 1 for p in (pg, pl, pf)):
        raise ValueError("invalid supplied label or probability")
    # The archived presentation probabilities were exported with decimal rounding.
    if abs(pf - (0.5 * pg + 0.5 * pl)) > 1e-10:
        raise ValueError("the provided probabilities violate the frozen fusion rule")
    return {**metrics, **slices, "case_id": spec["case_id"], "true_label": label,
            "predicted_label": int(pf >= .5), "p_global": pg, "p_local_aorta": pl, "p_final": pf,
            "global_correct": int(pg >= .5) == label, "local_correct": int(pl >= .5) == label,
            "correct": int(pf >= .5) == label}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--font", required=True, type=Path, help="Noto Sans CJK SC Regular font file")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    artist_font = args.font.resolve(strict=True)
    font_manager.fontManager.addfont(str(artist_font))
    global FONT_CJK, FONT_CJK_BOLD
    FONT_CJK = font_manager.FontProperties(fname=str(artist_font))
    FONT_CJK_BOLD = font_manager.FontProperties(fname=str(artist_font), weight="bold")
    plt.rcParams.update({
        "font.family": FONT_CJK.get_name(), "axes.unicode_minus": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none",
    })
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))["cases"]
    pages = {"困难病例分析.png": ["F01", "F02"], "全局—局部协同诊断的优势.png": ["S03", "F03"]}
    specs = {spec["case_id"]: spec for spec in cases}
    if set(specs) != {case for page in pages.values() for case in page} or len(cases) != 4:
        raise ValueError("manifest must supply the four presentation aliases exactly once")
    records = {key: load_case(spec, args.manifest.resolve().parent) for key, spec in specs.items()}
    rows = {key: derive_row(spec, records[key]) for key, spec in specs.items()}
    for filename, aliases in pages.items():
        render_page(pd.DataFrame([rows[key] for key in aliases]), records, args.output_dir / filename)
        print(f"Rendered {filename} (3840 × 2160)")


if __name__ == "__main__":
    main()
