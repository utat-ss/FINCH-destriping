"""Controlled supervised training with fixed scene validation."""

# stdlib
import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path
from time import perf_counter

# external
import numpy as np
import torch

from .data.observed import observed_scale
from .restoration_metrics import metrics
from .supervised import (
    LEARNING_RATE,
    SEED,
    SPLITS,
    ResidualUNet,
    build_splits,
    check_weight,
    matched_pair,
    optimization_step,
)

N1_CONFIG = dict(
    normalization="N1",
    paired_target="observed patch minmax without target clipping",
    clean_control="standalone patch minmax",
)


def matched_update(model, optimizer, sample, clean_loss_weight=0.5):
    """Train on a single raw pair and log paired and N0 reference
    diagnostics."""
    observed, target, control, limits = matched_pair(
        sample["raw_clean"][0], sample["raw_observed"][0]
    )
    info = sample["normalization"]
    span = limits.high - limits.low
    reference = info["source_max"] - info["source_min"]
    stats = dict(
        low=limits.low,
        high=limits.high,
        span=span,
        scene_span=reference,
        weight_ratio=(reference / span) ** 2,
        target_below=int((target < -1).sum()),
        target_above=int((target > 1).sum()),
        target_min=target.min().item(),
        target_max=target.max().item(),
        residual_rms=(observed - target).double().square().mean().sqrt().item(),
        n0_rms=(sample["corrupted_input"] - sample["input"])
        .double()
        .square()
        .mean()
        .sqrt()
        .item(),
    )
    device = next(model.parameters()).device
    loss, grad = optimization_step(
        model,
        optimizer,
        observed[None, None].to(device),
        target[None, None].to(device),
        clean_loss_weight,
        clean_control=control[None, None].to(device),
        log=stats,
    )
    return dict(stats, loss=loss.item(), grad=grad.item())


def column_bias(observed):
    """Subtract positive column-mean excess above a local five-column median."""
    means = observed.mean(-2, keepdim=True)
    padded = torch.cat(
        (means[..., 1:3].flip(-1), means, means[..., -3:-1].flip(-1)), -1
    )
    background = padded.unfold(-1, 5, 1).median(-1).values
    return observed - (means - background).relu()


def record(sample):
    """Capture zero-based DHW starts and the exact integer stripe seed."""
    info = sample["normalization"]
    d, h, w = info["origin_dhw"]
    return dict(
        scene=sample["scene"],
        index=sample["patch_index"],
        d=d,
        h=h,
        w=w,
        stripe_seed=info["stripe_seed"],
        clipped=float(info["corrupted_clipped_fraction"]),
    )


def save_rows(path, rows):
    """Write a rectangular set of records."""
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    """Pool equal-sized patches and average patch SSIM and valid angles."""
    mse = np.mean([r["mse"] for r in rows])
    count = sum(1024 - r["sam_excluded"] for r in rows)
    angles = sum((r["sam_deg"] or 0) * (1024 - r["sam_excluded"]) for r in rows)
    return dict(
        method=rows[0]["method"],
        step=rows[0]["step"],
        mse=mse,
        rmse=np.sqrt(mse),
        raw_rmse=np.sqrt(np.mean([r["raw_rmse"] ** 2 for r in rows])),
        psnr_db=10 * np.log10(4 / mse) if mse else float("inf"),
        sam_deg=angles / count if count else None,
        ssim=np.mean([r["ssim"] for r in rows]),
        clean_rmse=np.sqrt(np.mean([r["clean_mse"] for r in rows])),
        outside_pct=100 * np.mean([r["out_of_range_fraction"] for r in rows]),
        improved_pct=100 * np.mean([r["gain"] > 0 for r in rows]),
    )


@torch.no_grad()
def validate(predict, fixed, method, step, folder):
    """Evaluate corrupted and clean patches separately at batch size one."""
    rows, images = [], []
    for i, (x, y, meta) in enumerate(fixed):
        z, control = predict(y), predict(x)
        if not torch.isfinite(control).all():
            raise FloatingPointError("Nonfinite clean control")
        scores = metrics(z, x, meta)
        identity = (y.double() - x.double()).square().mean().sqrt().item()
        rows.append(
            dict(
                method=method,
                step=step,
                index=i,
                **scores,
                clean_mse=(control.double() - x.double()).square().mean().item(),
                gain=identity - scores["rmse"],
            )
        )
        images.append(torch.cat((z, control), 1))
    np.save(folder / f"{method}_{step}.npy", torch.cat(images).cpu().numpy())
    return rows


def matched_validation_inputs(samples, device, archive=None):
    """Fit N1 independently to striped observations and standalone controls."""
    keys = ("raw_observed", "raw_clean")
    raw = torch.stack([torch.cat([s[k] for s in samples]) for k in keys])
    signed = torch.empty_like(raw)
    bounds = np.empty((*raw.shape[:2], 2), dtype=np.float64)
    for j, i in np.ndindex(raw.shape[:2]):
        signed[j, i], limits = observed_scale(raw[j, i])
        bounds[j, i] = limits.low, limits.high - limits.low
    if archive is not None:
        # D3.7 stored 384 calibration pairs followed by 64 validation pairs.
        for filename, values in (("raw.npy", raw), ("N1.npy", signed)):
            expected = np.load(archive / filename, mmap_mode="r")[:, 384:]
            np.testing.assert_array_equal(values.numpy(), expected)
    return signed.to(device), bounds, raw[1].double().numpy()


@torch.no_grad()
def validate_matched(predict, fixed, step, folder):
    """Decode each prediction using its own input span before pooling errors."""
    inputs, bounds, target = fixed
    predictions = torch.stack(
        [
            torch.cat([predict(patch[None, None]) for patch in batch])[:, 0]
            for batch in inputs
        ]
    )
    signed = predictions.cpu().numpy()
    low, span = bounds.transpose(2, 0, 1)[..., None, None, None]
    restored = low + (signed.astype(np.float64) + 1) * span / 2
    error = (restored - target) ** 2
    if not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite N1 validation error")
    raw, clean = np.sqrt(error.mean(axis=(1, 2, 3, 4)))
    np.save(folder / f"unet_{step}.npy", signed)
    rows = [
        dict(step=step, index=i, raw=y, clean=x)
        for i, (y, x) in enumerate(np.sqrt(error.mean(axis=(2, 3, 4))).T)
    ]
    return rows, dict(step=step, raw=raw, clean=clean)


def _update(model, optimizer, sample, weight, normalization):
    if normalization == "N1":
        stats = matched_update(model, optimizer, sample, weight)
        x, y = sample["raw_clean"], sample["raw_observed"]
        for key, tensor in (("x_hash", x), ("y_hash", y), ("stripe_hash", y - x)):
            stats[key] = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        return stats
    device = next(model.parameters()).device
    components = {}
    loss, grad = optimization_step(
        model,
        optimizer,
        sample["corrupted_input"][None].to(device),
        sample["input"][None].to(device),
        weight,
        log=components,
    )
    return dict(components, loss=loss.item(), grad=grad.item())


def check_space(folder):
    """Reserve headroom for Adam state and prediction archives."""
    if shutil.disk_usage(folder).free < 3 * 1024**3:
        raise OSError("Less than 3 GiB free")


def fingerprint(model):
    """Digest every initialized parameter in state dictionary order."""
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def verify_validation(samples, archive):
    """Require exact D3.4 coordinates, stripe seeds and signed arrays."""
    with (archive / "coordinates.csv").open(encoding="utf8") as stream:
        expected = list(csv.DictReader(stream))
    actual = [{k: str(v) for k, v in record(s).items()} for s in samples]
    if actual != expected:
        raise ValueError("Validation coordinates or seeds changed")
    pairs = np.load(archive / "identity_0.npy")
    for i, key in enumerate(("corrupted_input", "input")):
        np.testing.assert_array_equal(
            torch.cat([s[key] for s in samples]).numpy(), pairs[:, i]
        )


def checkpoint(model, step, config):
    """Keep inference weights and provenance without duplicate Adam moments."""
    return dict(step=step, model=model.state_dict(), config=config)


def run(
    paths,
    folder,
    steps=1000,
    *,
    clean_loss_weight=None,
    seed=SEED,
    archive=None,
    normalization="N0",
    device="cuda",
):
    """Start fresh and refuse to overwrite an existing run."""
    if normalization not in ("N0", "N1"):
        raise ValueError("Expected normalization N0 or N1")
    matched = normalization == "N1"
    if clean_loss_weight is None:
        clean_loss_weight = 0.5 if matched else 0.0
    check_weight(clean_loss_weight)
    if device not in ("cuda", "cpu"):
        raise ValueError("Expected device cuda or cpu")
    cuda = device == "cuda"
    if not 1 <= steps <= 1000 or steps % 100:
        raise ValueError("Use multiples of 100 up to 1000")
    folder.mkdir(exist_ok=False)
    check_space(folder)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    groups = {k: v for k, v in SPLITS.items() if k != "test"}
    paths = {name: str(paths[name]) for group in groups.values() for name in group}
    config = dict(
        seed=seed,
        validation_seed=SEED,
        clean_loss_weight=clean_loss_weight,
        steps=steps,
        paths=paths,
        splits=groups,
        lr=LEARNING_RATE,
        batch=1,
        patch=[32] * 3,
        optimizer="Adam",
        precision="float32",
        device=torch.cuda.get_device_name() if cuda else "cpu",
        torch=str(torch.__version__),
        validation_count=64,
        interval=100,
        training_epoch=1,
        stripes="D2.2 defaults",
        normalization="signed clean scene minmax",
    )
    splits = build_splits(
        paths,
        max(64, (steps + 2) // 3),
        seed,
        include_test=False,
        validation_seed=SEED,
        include_raw=matched,
    )
    train = splits["train"]
    train.set_epoch(1)
    samples = [splits["validation"][i] for i in range(64)]
    if matched:
        fixed = matched_validation_inputs(samples, device, archive)
        np.save(folder / "validation_bounds.npy", fixed[1])
        config.update(
            N1_CONFIG,
            best_metric="unet pooled raw RMSE",
            validation="observed patch minmax, separate clean controls",
        )
    else:
        if archive is not None:
            verify_validation(samples, archive)
        fixed = [
            (
                s["input"][None].to(device),
                s["corrupted_input"][None].to(device),
                s["normalization"],
            )
            for s in samples
        ]
        config["limits"] = [fixed[0][2][key] for key in ("source_min", "source_max")]
    save_rows(folder / "coordinates.csv", list(map(record, samples)))
    torch.manual_seed(seed)
    model = ResidualUNet()
    config["initial_sha256"] = fingerprint(model)
    model.to(device).float()
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history, patches, summary = [], [], []
    best = float("inf")
    train_time = val_time = 0.0
    for step in range(steps + 1):
        if step:
            tick = perf_counter()
            sample = train[step - 1]
            components = _update(
                model, optimizer, sample, clean_loss_weight, normalization
            )
            if cuda:
                torch.cuda.synchronize()
            duration = perf_counter() - tick
            train_time += duration
            history.append(
                dict(
                    step=step,
                    **record(sample),
                    **components,
                    seconds=duration,
                )
            )
            history[-1]["ma100"] = np.mean([r["loss"] for r in history[-100:]])
        if step % 100:
            continue
        model.eval()
        tick = perf_counter()
        if matched:
            rows, result = validate_matched(model.reconstruct, fixed, step, folder)
            patches.extend(rows)
            summary.append(result)
            score = result["raw"]
        else:
            methods = {"unet": model.reconstruct}
            if not step:
                methods = {"identity": lambda y: y, "column": column_bias, **methods}
            for name, predict in methods.items():
                rows = validate(predict, fixed, name, step, folder)
                patches.extend(rows)
                summary.append(summarize(rows))
            score = summary[-1]["rmse"]
        val_time += perf_counter() - tick
        if not np.isfinite(score):
            raise FloatingPointError("Invalid validation loss")
        check_space(folder)
        state = checkpoint(model, step, config)
        if score < best:
            best = score
            torch.save(state, folder / "best.pt")
        if step in (600, steps):
            torch.save(state, folder / f"step{step}.pt")
        if history:
            save_rows(folder / "training.csv", history)
        save_rows(folder / "patches.csv", patches)
        save_rows(folder / "validation.csv", summary)
        stats = dict(
            training_s=train_time,
            validation_s=val_time,
            total_s=perf_counter() - start,
            allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if cuda else 0,
        )
        (folder / "runtime.json").write_text(
            json.dumps(stats, indent=2), encoding="utf8"
        )
        print(step, score, stats, flush=True)


def main():
    """Read a JSON scene path mapping and run into a new output directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--normalization", choices=("N0", "N1"), default="N0")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--clean-loss-weight", type=float, help="Defaults to 0 for N0 and 0.5 for N1."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Verify validation replay against D3.4 (N0) or D3.7 (N1).",
    )
    args = parser.parse_args()
    if args.normalization == "N1":
        # Match the archived D3.8 CPU sampling and reduction settings.
        torch.set_num_threads(2)
    run(
        json.loads(args.paths.read_text(encoding="utf8"))["paths"],
        args.output,
        args.steps,
        seed=args.seed,
        clean_loss_weight=args.clean_loss_weight,
        archive=args.archive,
        normalization=args.normalization,
        device=args.device,
    )


if __name__ == "__main__":
    main()
