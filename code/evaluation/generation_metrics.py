"""HU protocol with bounded-memory 3-D volume metrics."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


HU_MIN = -1000.0
HU_MAX = 3000.0
HU_RANGE = HU_MAX - HU_MIN
SSIM_WINDOW = 7


def local_ssim_3d_chunked(target: np.ndarray, prediction: np.ndarray, chunk_depth: int = 24) -> float:
    """Match the historic 7x7x7 SSIM map using z chunks with a three-voxel halo."""
    if target.shape != prediction.shape or target.ndim != 3:
        raise ValueError("SSIM requires equal-shape 3-D arrays")
    pad = SSIM_WINDOW // 2
    depth = target.shape[2]
    if depth <= 2 * pad:
        raise ValueError("SSIM volume depth is smaller than its window")
    sample_count = SSIM_WINDOW ** 3
    covariance_scale = sample_count / (sample_count - 1)
    c1 = (0.01 * HU_RANGE) ** 2
    c2 = (0.03 * HU_RANGE) ** 2
    total_ssim = 0.0
    total_voxels = 0
    for z_start in range(pad, depth - pad, chunk_depth):
        z_end = min(depth - pad, z_start + chunk_depth)
        source_start = z_start - pad
        source_end = z_end + pad
        target_chunk = np.clip(np.asarray(target[:, :, source_start:source_end], dtype=np.float32), HU_MIN, HU_MAX)
        prediction_chunk = np.clip(np.asarray(prediction[:, :, source_start:source_end], dtype=np.float32), HU_MIN, HU_MAX)
        target_mean = uniform_filter(target_chunk, size=SSIM_WINDOW)
        prediction_mean = uniform_filter(prediction_chunk, size=SSIM_WINDOW)
        target_square_mean = uniform_filter(target_chunk * target_chunk, size=SSIM_WINDOW)
        prediction_square_mean = uniform_filter(prediction_chunk * prediction_chunk, size=SSIM_WINDOW)
        cross_mean = uniform_filter(target_chunk * prediction_chunk, size=SSIM_WINDOW)
        target_variance = covariance_scale * (target_square_mean - target_mean * target_mean)
        prediction_variance = covariance_scale * (prediction_square_mean - prediction_mean * prediction_mean)
        covariance = covariance_scale * (cross_mean - target_mean * prediction_mean)
        numerator = (2.0 * target_mean * prediction_mean + c1) * (2.0 * covariance + c2)
        denominator = (target_mean * target_mean + prediction_mean * prediction_mean + c1) * (
            target_variance + prediction_variance + c2
        )
        local_ssim = numerator / denominator
        core = local_ssim[pad:-pad, pad:-pad, pad:pad + z_end - z_start]
        total_ssim += float(core.sum(dtype=np.float64))
        total_voxels += core.size
    return total_ssim / total_voxels


def generation_metrics_chunked(target: np.ndarray, prediction: np.ndarray, chunk_depth: int = 24) -> dict[str, float]:
    if target.shape != prediction.shape or target.ndim != 3:
        raise ValueError("generation metrics require equal-shape 3-D volumes")
    if min(target.shape) < SSIM_WINDOW:
        raise ValueError("volume is smaller than the 3-D SSIM window")
    absolute_sum = 0.0
    square_sum = 0.0
    count = 0
    for z_start in range(0, target.shape[2], chunk_depth):
        z_end = min(target.shape[2], z_start + chunk_depth)
        target_chunk = np.clip(np.asarray(target[:, :, z_start:z_end], dtype=np.float32), HU_MIN, HU_MAX)
        prediction_chunk = np.clip(np.asarray(prediction[:, :, z_start:z_end], dtype=np.float32), HU_MIN, HU_MAX)
        difference = prediction_chunk - target_chunk
        absolute_sum += float(np.abs(difference).sum(dtype=np.float64))
        square_sum += float(np.square(difference, dtype=np.float32).sum(dtype=np.float64))
        count += difference.size
    mae = absolute_sum / count
    mse = square_sum / count
    psnr = 20.0 * np.log10(HU_RANGE) - 10.0 * np.log10(max(mse, 1e-12))
    ssim = local_ssim_3d_chunked(target, prediction, chunk_depth)
    return {"mae_hu": mae, "psnr_db": float(psnr), "ssim_local_3d": ssim}


def generation_metrics_roi_chunked(target: np.ndarray, prediction: np.ndarray, roi: np.ndarray,
                                   chunk_depth: int = 24) -> dict[str, float]:
    """Measure voxel errors in ROI and SSIM at valid ROI-centred 3-D windows.

    The ROI selects SSIM window centres. Intensities outside the ROI remain
    available to each local window and are never replaced by zero.
    """
    if target.shape != prediction.shape or target.shape != roi.shape or target.ndim != 3:
        raise ValueError("ROI generation metrics require equal-shape 3-D arrays")
    if min(target.shape) < SSIM_WINDOW:
        raise ValueError("volume is smaller than the 3-D SSIM window")
    roi = np.asarray(roi, dtype=bool)
    if not roi.any():
        raise ValueError("reference ROI is empty")

    absolute_sum = 0.0
    square_sum = 0.0
    voxel_count = 0
    for z_start in range(0, target.shape[2], chunk_depth):
        z_end = min(target.shape[2], z_start + chunk_depth)
        target_chunk = np.clip(np.asarray(target[:, :, z_start:z_end], dtype=np.float32), HU_MIN, HU_MAX)
        prediction_chunk = np.clip(np.asarray(prediction[:, :, z_start:z_end], dtype=np.float32), HU_MIN, HU_MAX)
        mask_chunk = roi[:, :, z_start:z_end]
        if not mask_chunk.any():
            continue
        difference = prediction_chunk - target_chunk
        absolute_sum += float(np.abs(difference[mask_chunk]).sum(dtype=np.float64))
        square_sum += float(np.square(difference[mask_chunk], dtype=np.float32).sum(dtype=np.float64))
        voxel_count += int(mask_chunk.sum())
    if voxel_count == 0:
        raise ValueError("reference ROI contains no voxels")

    pad = SSIM_WINDOW // 2
    sample_count = SSIM_WINDOW ** 3
    covariance_scale = sample_count / (sample_count - 1)
    c1 = (0.01 * HU_RANGE) ** 2
    c2 = (0.03 * HU_RANGE) ** 2
    ssim_sum = 0.0
    ssim_center_count = 0
    depth = target.shape[2]
    for z_start in range(pad, depth - pad, chunk_depth):
        z_end = min(depth - pad, z_start + chunk_depth)
        source_start, source_end = z_start - pad, z_end + pad
        target_chunk = np.clip(np.asarray(target[:, :, source_start:source_end], dtype=np.float32), HU_MIN, HU_MAX)
        prediction_chunk = np.clip(np.asarray(prediction[:, :, source_start:source_end], dtype=np.float32), HU_MIN, HU_MAX)
        target_mean = uniform_filter(target_chunk, size=SSIM_WINDOW)
        prediction_mean = uniform_filter(prediction_chunk, size=SSIM_WINDOW)
        target_square_mean = uniform_filter(target_chunk * target_chunk, size=SSIM_WINDOW)
        prediction_square_mean = uniform_filter(prediction_chunk * prediction_chunk, size=SSIM_WINDOW)
        cross_mean = uniform_filter(target_chunk * prediction_chunk, size=SSIM_WINDOW)
        target_variance = covariance_scale * (target_square_mean - target_mean * target_mean)
        prediction_variance = covariance_scale * (prediction_square_mean - prediction_mean * prediction_mean)
        covariance = covariance_scale * (cross_mean - target_mean * prediction_mean)
        numerator = (2.0 * target_mean * prediction_mean + c1) * (2.0 * covariance + c2)
        denominator = (target_mean * target_mean + prediction_mean * prediction_mean + c1) * (
            target_variance + prediction_variance + c2
        )
        local_ssim = numerator / denominator
        core = local_ssim[pad:-pad, pad:-pad, pad:pad + z_end - z_start]
        center_mask = roi[pad:-pad, pad:-pad, z_start:z_end]
        if center_mask.any():
            ssim_sum += float(core[center_mask].sum(dtype=np.float64))
            ssim_center_count += int(center_mask.sum())
        del target_chunk, prediction_chunk, target_mean, prediction_mean
        del target_square_mean, prediction_square_mean, cross_mean, local_ssim, core, center_mask
    if ssim_center_count == 0:
        raise ValueError("reference ROI has no valid SSIM window centres")
    mse = square_sum / voxel_count
    return {
        "roi_voxel_count": voxel_count,
        "roi_ssim_window_centres": ssim_center_count,
        "roi_mae_hu": absolute_sum / voxel_count,
        "roi_psnr_db": float(20.0 * np.log10(HU_RANGE) - 10.0 * np.log10(max(mse, 1e-12))),
        "roi_ssim_local_3d": ssim_sum / ssim_center_count,
    }


def unclipped_mae(target: np.ndarray, prediction: np.ndarray, chunk_depth: int = 24) -> float:
    total, count = 0.0, 0
    for z_start in range(0, target.shape[2], chunk_depth):
        z_end = min(target.shape[2], z_start + chunk_depth)
        target_chunk = np.asarray(target[:, :, z_start:z_end], dtype=np.float32)
        prediction_chunk = np.asarray(prediction[:, :, z_start:z_end], dtype=np.float32)
        total += float(np.abs(prediction_chunk - target_chunk).sum(dtype=np.float64))
        count += target_chunk.size
    return total / max(count, 1)
