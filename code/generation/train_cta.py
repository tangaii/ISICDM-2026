'''Training and inference of the 2.5D synthesis members.'''
import logging
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .cta_data import HU_MAX, HU_MIN, HU_SCALE, pair_cache, write_json
from .cta_models import SliceGenerator, slice_context
from .runtime import sha256

DEVICE = torch.device("cuda:0")
LOGGER = logging.getLogger(__name__)


def setup_cuda(seed, report=None, *, device=DEVICE):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA-compatible GPU")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision("high")
    gpu = torch.cuda.get_device_properties(device)
    fraction = min(1.0, 80 * 1024**3 / gpu.total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    device_info = f"Accelerator: {gpu.name}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}"
    if report is None:
        print(device_info, flush=True)
    else:
        report(device_info)


def amp(precision):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16")


def save_checkpoint(path, payload):
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def write_history(run, name, history):
    write_json(run / (name + "_history.json"), history)


def remaining_seconds(history, epochs):
    recent_epochs = history[1:][-5:] or history
    seconds_per_epoch = np.median([epoch["seconds"] for epoch in recent_epochs])
    return float(seconds_per_epoch * (epochs - len(history)))


def training_config(args, **parameters):
    config = {"epochs": args.epochs, "batch": args.batch, "precision": args.precision,
              "channels_last": args.channels_last, "seed": args.seed, **parameters}
    if args.recipe != "v1" or args.patience:
        config.update(recipe=args.recipe, patience=args.patience, min_epochs=args.min_epochs)
    return config


def early_stop(args, name, epoch, best_epoch):
    if args.patience and epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
        LOGGER.info("Early stopped %s at epoch %d, selected epoch %d", name, epoch, best_epoch)
        return True
    return False


class PairedSlices(Dataset):
    def __init__(self, run, cases, samples, training, acquisition="native"):
        self.data = [np.load(pair_cache(run, case), mmap_mode="r") for case in cases]
        self.samples = samples
        self.training = training
        self.acquisition = acquisition

    def __len__(self):
        return len(self.data) * self.samples

    def __getitem__(self, index):
        case_index, slot = divmod(index, self.samples)
        grid = self.data[case_index]
        depth = grid.shape[1]
        low, high = slot * depth // self.samples, (slot + 1) * depth // self.samples
        high = max(low + 1, high)
        center = np.random.randint(low, high) if self.training else (low + high - 1) // 2
        coarse = self.acquisition == "coarse" or (self.acquisition == "mixed" and np.random.random() < 0.4)
        spacing = 2 if coarse else 1
        adjacent = (center + np.arange(-2, 3) * spacing).clip(0, depth - 1)
        image = grid[0, adjacent]
        if coarse:
            filtered = 2 * image.astype(np.int32)
            filtered += grid[0, np.maximum(adjacent - 1, 0)]
            filtered += grid[0, np.minimum(adjacent + 1, depth - 1)]
            image = ((filtered + 2) // 4).astype(np.int16)
        return image, grid[1, center:center + 1].copy()


def loader(dataset, batch, workers, shuffle):
    return DataLoader(
        dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )


def synthesis_loss(predicted, target, plain):
    soft = (plain > -0.4) & (plain < 0.6)
    enhanced = soft & (target > 0.18) & (target - plain > 0.07)
    difference = predicted - target
    reconstruction = (difference.abs() * (1.0 + 0.6 * soft + 1.6 * enhanced)).mean()
    horizontal = (difference[..., 1:] - difference[..., :-1]).abs().mean()
    vertical = (difference[..., 1:, :] - difference[..., :-1, :]).abs().mean()
    return reconstruction + 0.075 * (horizontal + vertical)


def augment_slices(image, target):
    batch = len(image)
    angle = (torch.rand(batch, device=DEVICE) - 0.5) * 0.16
    scale = 0.96 + 0.08 * torch.rand(batch, device=DEVICE)
    cosine, sine = angle.cos() * scale, angle.sin() * scale
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=1).reshape(batch, 2, 2)
    offset = 0.10 * torch.rand((batch, 2, 1), device=DEVICE) - 0.05
    pair = torch.cat((image, target), dim=1)
    grid = F.affine_grid(torch.cat((rotation, offset), dim=2), pair.shape, align_corners=False)
    transformed = F.grid_sample(pair, grid, padding_mode="border", align_corners=False)
    plain, contrast = transformed[:, :5], transformed[:, 5:]
    jitter = 0.04 * torch.rand((batch, 1, 1, 1), device=DEVICE) - 0.02
    return (plain + jitter).clamp_(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE), contrast


def robust_synthesis_loss(predicted, target, plain):
    soft = (plain > -0.4) & (plain < 0.6)
    enhanced = soft & (target > 0.18) & (target - plain > 0.07)
    difference = predicted - target
    reconstruction = (difference.abs() * (1.0 + 0.5 * soft + 1.25 * enhanced)).mean()
    coarse = F.avg_pool2d(difference, kernel_size=4).abs().mean()
    residual = predicted - plain
    smooth = (residual[..., 1:] - residual[..., :-1]).abs().mean()
    smooth += (residual[..., 1:, :] - residual[..., :-1, :]).abs().mean()
    return reconstruction + 0.18 * coarse + 0.045 * smooth


def local_ssim(predicted, target, data_range, window=5):
    """Average local SSIM on a single-channel 2D image batch."""
    moments = F.avg_pool2d(torch.cat((predicted, target, predicted.square(), target.square(),
                                     predicted * target), dim=1), window, stride=2)
    left, right, left_sq, right_sq, cross = moments.split(1, dim=1)
    numerator = (2 * left * right + (0.01 * data_range) ** 2)
    numerator = numerator * (2 * (cross - left * right) + (0.03 * data_range) ** 2)
    denominator = (left.square() + right.square() + (0.01 * data_range) ** 2)
    variance = (left_sq - left.square()).clamp_min(0) + (right_sq - right.square()).clamp_min(0)
    return (numerator / (denominator * (variance + (0.03 * data_range) ** 2))).mean()


def detail_synthesis_loss(predicted, target, plain):
    predicted = predicted.float()
    error = predicted - target
    tissue = (target > -0.35) & (target < 1.2)
    contrast = tissue & (target - plain > 0.08)
    mae = (error.abs() * (1.0 + 0.45 * tissue + 0.65 * contrast)).mean()
    edges_x = error.diff(dim=-1).abs() * (1 + 2 * (tissue[..., 1:] & tissue[..., :-1]))
    edges_y = error.diff(dim=-2).abs() * (1 + 2 * (tissue[..., 1:, :] & tissue[..., :-1, :]))
    soft_prediction = (predicted.clamp(-0.24, 0.8) + 0.24) / 1.04
    soft_target = (target.clamp(-0.24, 0.8) + 0.24) / 1.04
    structure = sum(1 - local_ssim(F.avg_pool2d(soft_prediction, scale),
                                  F.avg_pool2d(soft_target, scale), 1.0) for scale in (2, 4)) / 2
    return mae + 0.055 * (edges_x.mean() + edges_y.mean()) + 0.14 * structure


def augment_reconstruction(image):
    shape = (len(image), 1, 1, 1)
    strength = torch.rand(shape, device=image.device) * 0.55 - 0.14
    smooth = F.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
    noise = torch.rand(shape, device=image.device) * 0.035 * torch.randn_like(image)
    return (image + strength * (smooth - image) + noise).clamp_(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)


@torch.inference_mode()
def tune_generator(model, batches, precision, fmt, include_structure=False):
    model.eval()
    sums = torch.zeros(5, device=DEVICE, dtype=torch.float64)
    ssim_total = torch.zeros((), device=DEVICE)
    for image, target in batches:
        image = image.to(DEVICE, non_blocking=True).float().div_(HU_SCALE).contiguous(memory_format=fmt)
        target = target.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
        with amp(precision):
            prediction = model(image).clamp(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)
        plain = image[:, 2:3]
        error = (prediction - target).abs()
        soft = (plain > -0.4) & (plain < 0.6)
        sums += torch.stack((error.sum(), (error * soft).sum(), soft.sum(),
                             (plain - target).abs().sum(), error.new_tensor(error.numel())))
        if include_structure:
            source = F.avg_pool2d((prediction.float() - HU_MIN / HU_SCALE), 2)
            reference = F.avg_pool2d((target - HU_MIN / HU_SCALE), 2)
            ssim_total += len(image) * local_ssim(source, reference, (HU_MAX - HU_MIN) / HU_SCALE)
    total, soft_total, soft_pixels, baseline, count = sums.tolist()
    metrics = {
        "mae_hu": HU_SCALE * total / count,
        "soft_tissue_mae_hu": HU_SCALE * soft_total / max(soft_pixels, 1),
        "identity_mae_hu": HU_SCALE * baseline / count,
    }
    if include_structure:
        metrics["compact_ssim"] = ssim_total.item() / len(batches.dataset)
    return metrics


def generator_tune_score(result, include_structure):
    score = 0.7 * result["mae_hu"] + 0.3 * result["soft_tissue_mae_hu"]
    if include_structure:
        score += 65 * (1 - result["compact_ssim"])
    return score


def initialize_fit(model, optimizer, scheduler, run, name, config):
    path = run / (name + "_last.pt")
    if not path.exists():
        return 0, [], None, 0
    state = load_checkpoint(path)
    if state["config"] != config:
        raise ValueError(f"Training configuration differs from {path.name}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    best_epoch = state.get("best_epoch")
    if best_epoch is None:
        best_epoch = load_checkpoint(run / (name + "_best.pt"))["epoch"]
    return state["epoch"], state["history"], state["best_score"], best_epoch


def commit_epoch(run, name, model, optimizer, scheduler, config, history, best_score, improved, **extra):
    state = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "config": config,
        "epoch": len(history), "history": history, "best_score": best_score, **extra,
    }
    if improved:
        save_checkpoint(run / (name + "_best.pt"), state)
    save_checkpoint(run / (name + "_last.pt"), state)
    write_history(run, name, history)


def train_generator(args, fit, tune):
    fmt = torch.channels_last if args.channels_last else torch.contiguous_format
    improved_recipe = args.recipe != "v1"
    structure = args.recipe == "v4"
    robust_acquisition = args.recipe in ("v3", "v4")
    config = training_config(args, slices_per_case=args.slices,
                             data_manifest_sha256=sha256(args.data_run / "data_manifest.json"))
    model = SliceGenerator().to(device=DEVICE, memory_format=fmt)
    if args.generator_init:
        config["initial_generator_sha256"] = sha256(args.generator_init)
        model.load_state_dict(load_checkpoint(args.generator_init)["model"])
    learning_rate = 9e-5 if args.generator_init else (4e-4 if improved_recipe else 3e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=3e-4 if improved_recipe else 1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                          eta_min=1e-5 if args.generator_init else 3e-5)
    start, history, best, best_epoch = initialize_fit(model, optimizer, scheduler, args.run, "generator", config)
    LOGGER.info("Generator configuration %s, completed epochs %d/%d", config, start, args.epochs)
    if early_stop(args, "generator", start, best_epoch):
        return
    acquisition = "mixed" if robust_acquisition else "native"
    training = loader(PairedSlices(args.data_run, fit, args.slices, True, acquisition), args.batch, args.workers, True)
    tuning = loader(PairedSlices(args.data_run, tune, 24 if improved_recipe else 16, False), args.batch, args.workers, False)
    if robust_acquisition:
        coarse_tuning = loader(PairedSlices(args.data_run, tune, 24, False, "coarse"), args.batch, args.workers, False)
    loss_fn = detail_synthesis_loss if structure else robust_synthesis_loss if improved_recipe else synthesis_loss
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for epoch in range(start, args.epochs):
        began = time.monotonic()
        model.train()
        loss_sum = torch.zeros((), device=DEVICE)
        for step, (image, target) in enumerate(training, 1):
            image = image.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            target = target.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            if improved_recipe:
                image, target = augment_slices(image, target)
            if structure:
                image = augment_reconstruction(image)
            image = image.contiguous(memory_format=fmt)
            optimizer.zero_grad(set_to_none=True)
            with amp(args.precision):
                prediction = model(image)
                loss = loss_fn(prediction, target, image[:, 2:3])
                if args.recipe == "v3":
                    loss = 0.6 * loss + 0.4 * synthesis_loss(prediction, target, image[:, 2:3])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += loss.detach()
            if step % 50 == 0:
                LOGGER.info("Generator %d/%d batch %d/%d loss %.4f",
                            epoch + 1, args.epochs, step, len(training), loss.item())
        result = tune_generator(model, tuning, args.precision, fmt, structure)
        score = generator_tune_score(result, structure)
        if robust_acquisition:
            coarse = tune_generator(model, coarse_tuning, args.precision, fmt, structure)
            result["coarse_mae_hu"] = coarse["mae_hu"]
            result["coarse_soft_tissue_mae_hu"] = coarse["soft_tissue_mae_hu"]
            if structure:
                result["coarse_compact_ssim"] = coarse["compact_ssim"]
            score = 0.55 * score + 0.45 * generator_tune_score(coarse, structure)
        train_loss = loss_sum.item() / len(training)
        if not np.isfinite(score) or not np.isfinite(train_loss):
            raise RuntimeError("Non-finite generator training metrics")
        improved = best is None or score < best
        if improved:
            best = score
            best_epoch = epoch + 1
        scheduler.step()
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "tune_score": score,
                        **result, "peak_gpu_gib": torch.cuda.max_memory_allocated(DEVICE) / 1024**3,
                        "seconds": round(time.monotonic() - began, 2)})
        commit_epoch(args.run, "generator", model, optimizer, scheduler, config, history, best, improved,
                     best_epoch=best_epoch)
        LOGGER.info("Generator epoch %d/%d: loss %.4f, tune MAE %.2f HU (plain %.2f), %.1fs, best %d, max ETA ~%.0fs",
                    epoch + 1, args.epochs, train_loss, result["mae_hu"], result["identity_mae_hu"],
                    history[-1]["seconds"], best_epoch, remaining_seconds(history, args.epochs))
        if robust_acquisition:
            LOGGER.info("Acquisition tuning MAE %.2f HU, clean/coarse selection score %.2f",
                        result["coarse_mae_hu"], score)
        if early_stop(args, "generator", epoch + 1, best_epoch):
            break


def load_generator_weight(path, *, device=DEVICE):
    state = load_checkpoint(path)
    fmt = torch.channels_last if state["config"]["channels_last"] else torch.contiguous_format
    model = SliceGenerator().to(device=device, memory_format=fmt)
    model.load_state_dict(state["model"])
    return model.eval(), state["config"]["precision"], fmt


@torch.inference_mode()
def synthesize_grid(model, plain, precision, fmt, batch, *, device=DEVICE):
    image = torch.tensor(np.asarray(plain), device=device, dtype=torch.float32).div_(HU_SCALE)
    outputs = []
    for centers in torch.arange(len(image), device=device).split(batch):
        neighbors = image[slice_context(centers, len(image))].contiguous(memory_format=fmt)
        with amp(precision):
            predicted = model(neighbors)[:, 0]
        outputs.append((predicted * HU_SCALE).clamp_(HU_MIN, HU_MAX))
    return torch.cat(outputs)
