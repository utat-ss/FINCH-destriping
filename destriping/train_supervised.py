"""Controlled single-GPU supervised training with fixed scene validation."""

# stdlib
import argparse
import csv
import json
import random
import shutil
from pathlib import Path
from time import perf_counter

# external
import numpy as np
import torch

from .restoration_metrics import metrics
from .supervised import (
    LEARNING_RATE,
    SEED,
    SPLITS,
    ResidualUNet,
    build_splits,
    optimization_step,
)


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


def check_space(folder):
    """Reserve headroom for Adam state and prediction archives."""
    if shutil.disk_usage(folder).free < 3 * 1024**3:
        raise OSError("Less than 3 GiB free")


def run(paths, folder, steps=1000):
    """Start fresh and refuse to overwrite an existing run."""
    if not 1 <= steps <= 1000 or steps % 100:
        raise ValueError("Use multiples of 100 up to 1000")
    folder.mkdir(exist_ok=False)
    check_space(folder)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    config = dict(
        seed=SEED,
        steps=steps,
        paths=paths,
        splits=SPLITS,
        lr=LEARNING_RATE,
        batch=1,
        patch=[32] * 3,
        optimizer="Adam",
        precision="float32",
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        validation_count=64,
        interval=100,
        training_epoch=1,
        stripes="D2.2 defaults",
        normalization="signed clean scene minmax",
    )
    splits = build_splits(paths, max(64, (steps + 2) // 3))
    train = splits["train"]
    train.set_epoch(1)
    samples = [splits["validation"][i] for i in range(64)]
    save_rows(folder / "coordinates.csv", list(map(record, samples)))
    fixed = [
        (s["input"][None].cuda(), s["corrupted_input"][None].cuda(), s["normalization"])
        for s in samples
    ]
    config["limits"] = [fixed[0][2][key] for key in ("source_min", "source_max")]
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    model = ResidualUNet().cuda().float()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history, patches, summary = [], [], []
    best = float("inf")
    train_time = val_time = 0.0
    for step in range(steps + 1):
        if step:
            tick = perf_counter()
            sample = train[step - 1]
            loss, grad = optimization_step(
                model,
                optimizer,
                sample["corrupted_input"][None].cuda(),
                sample["input"][None].cuda(),
            )
            torch.cuda.synchronize()
            duration = perf_counter() - tick
            train_time += duration
            history.append(
                dict(
                    step=step,
                    **record(sample),
                    loss=loss.item(),
                    grad=grad.item(),
                    seconds=duration,
                )
            )
            history[-1]["ma100"] = np.mean([r["loss"] for r in history[-100:]])
        if step % 100:
            continue
        model.eval()
        tick = perf_counter()
        methods = {"unet": model.reconstruct}
        if not step:
            methods = {"identity": lambda y: y, "column": column_bias, **methods}
        for name, predict in methods.items():
            rows = validate(predict, fixed, name, step, folder)
            patches.extend(rows)
            summary.append(summarize(rows))
        val_time += perf_counter() - tick
        score = summary[-1]["rmse"]
        if not np.isfinite(score):
            raise FloatingPointError("Invalid validation loss")
        check_space(folder)
        state = dict(
            step=step,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            config=config,
        )
        if score < best:
            best = score
            torch.save(state, folder / "best.pt")
        if step in (100, steps):
            torch.save(state, folder / f"step{step}.pt")
        if history:
            save_rows(folder / "training.csv", history)
        save_rows(folder / "patches.csv", patches)
        save_rows(folder / "validation.csv", summary)
        stats = dict(
            training_s=train_time,
            validation_s=val_time,
            total_s=perf_counter() - start,
            allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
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
    args = parser.parse_args()
    run(
        json.loads(args.paths.read_text(encoding="utf8"))["paths"],
        args.output,
        args.steps,
    )


if __name__ == "__main__":
    main()
