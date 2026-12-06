"""对应 §3.2 的原分辨率谱尾干预。以 DELTA 作者预设训练 512×512×31 数据并保存末步状态，供下一个脚本固定网络后干预。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "辅助代码"))

import argparse
import csv
import json
import platform
from time import perf_counter

import numpy as np
import torch
from scipy.io import loadmat
from skimage.metrics import structural_similarity

from common import HANDOFF, ROOT, rmse, save_json, sha256

SOURCE = HANDOFF / "原论文代码/DELTA/TPAMI_demo_release"
sys.path.insert(0, str(SOURCE))
import demo_TC as demo


def delta_inputs():
    base = HANDOFF / "数据/Balloons"
    files = [base / f"balloons{suffix}.mat" for suffix in ("_gt", "_0.05_mask", "_0.05_input")]
    data = [loadmat(path)[key] for path, key in zip(files, ("Nhsi", "mask", "input"))]
    return files, data[0], data[1].astype(bool), data[2]


def metrics(image, gt, mask):
    error = image - gt
    dot = np.einsum("...i,...i->...", image, gt, dtype=np.float64)
    aa = np.einsum("...i,...i->...", image, image, dtype=np.float64)
    bb = np.einsum("...i,...i->...", gt, gt, dtype=np.float64)
    cosine = dot / (np.sqrt(aa * bb) + 1e-8 / 255**2)
    return {
        "psnr": float(np.mean(-10 * np.log10(np.mean(error ** 2, axis=(0, 1))))),
        "ssim": float(structural_similarity(gt, image, channel_axis=-1, data_range=1,
                                            gaussian_weights=True, sigma=1.5,
                                            use_sample_covariance=False)),
        "sam_deg": float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean()),
        "observed_rmse": rmse(error[mask]),
        "missing_rmse": rmse(error[~mask]),
    }


def make_model(initial, plan, device):
    width, bands = initial.shape[1:]
    model = demo.DELTAm(width, bands, demo.EXPAND * bands, demo.MULTIHEADNUM,
                        demo.ENCODER_NUM, demo.OPTIMIZER_LR, demo.STEP_SIZE, demo.SCHEDULER_GAMMA)
    model.init_train()
    model.to(device)
    x = torch.tensor(initial, dtype=torch.float32, device=device, requires_grad=True)
    model.init_optimizer([*model.parameters(), x])
    return model, x


def save_checkpoint(path, model, x, step, walltime, fingerprints):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save({"step": step, "model": model.state_dict(), "input": x.detach(),
                    "optimizer": model.optimizer.state_dict(), "scheduler": model.scheduler.state_dict(),
                    "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "elapsed_training_s": walltime, "fingerprints": fingerprints}, stream)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan = {'seed': 1,
     'device': 'cuda:0',
     'threads': 4,
     'smoke_steps': 8,
     'steps': 3100,
     'max_training_seconds': 5400,
     'log_every': 25,
     'checkpoint_every': 100,
     'shape': [512, 512, 31],
     'dataset': 'Balloons',
     'mask_label': '0.05',
     'weights': {'nuclear': 0.001, 'self_expression': 1.0},
     'initialization': 'Archived author interpolation, checked separately from the training',
     'stop_conditions': ['official budget reached',
                         '90 minutes training',
                         'nonfinite result or inability to advance within available memory']}
    assert plan["steps"] == demo.EPOCH_NUM and plan["mask_label"] == demo.SAMPLE_RATE
    assert (plan["weights"]["nuclear"], plan["weights"]["self_expression"]) == (demo.LAMBDA, demo.GAMMA)
    torch.set_num_threads(plan["threads"])
    torch.manual_seed(plan["seed"])
    np.random.seed(plan["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(plan["device"])
    label = "Balloons整图短跑" if args.smoke else "Balloons整图"
    out = ROOT / "复跑结果/第3章" / label
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "复跑结果/检查点" / (label + ".pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    files, gt, mask, initial = delta_inputs()
    assert list(gt.shape) == plan["shape"] and mask.shape == initial.shape == gt.shape
    observed = np.where(mask, gt, 0)
    device_mask = torch.tensor(mask, device=device)
    observed_t = torch.tensor(observed, dtype=torch.float32, device=device)
    model, x = make_model(initial, plan, device)
    files += [SOURCE / name for name in ("demo_TC.py", "utils.py", "interpolation.m", "interpolate.m")]
    fingerprints = {p.name: sha256(p) for p in files}
    static = {**plan, "actual_observed_fraction": float(mask.mean()), "tube_mask": bool((mask == mask[:, :, :1]).all()),
              "files_sha256": fingerprints, "parameters": sum(p.numel() for p in model.parameters()) + x.numel(),
              "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "torch_cuda": torch.version.cuda, "python": platform.python_version(),
              "tf32": False, "optimizer": "Adam", "lr": demo.OPTIMIZER_LR,
              "scheduler": [demo.STEP_SIZE, demo.SCHEDULER_GAMMA], "heads": demo.MULTIHEADNUM,
              "encoders": demo.ENCODER_NUM, "expansion": demo.EXPAND,
              "metric_snapshot": "after update", "smoke": args.smoke}
    previous = completed = 0
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu")
        assert state["fingerprints"] == fingerprints
        model.load_state_dict(state["model"], strict=True)
        with torch.no_grad():
            x.copy_(state["input"])
        model.optimizer.load_state_dict(state["optimizer"])
        model.scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        previous, completed = state["elapsed_training_s"], state["step"]
        del state
    elif checkpoint.exists():
        raise FileExistsError(f"Use --resume to continue {checkpoint.name}")
    save_json(out / "config.json", static)
    initial_metrics = metrics(initial, gt, mask)
    save_json(out / "initial_metrics.json", initial_metrics)
    target_steps = plan["smoke_steps"] if args.smoke else plan["steps"]
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    path = out / "training.csv"
    reason = "official budget reached" if not args.smoke else "smoke budget reached"
    # Mask only supplies the allowed observations. Full truth is used below for logging.
    data = {"mask": device_mask, "label": observed_t}
    mode = "w"
    if args.resume and path.exists():
        with path.open(encoding="utf-8", newline="") as old:
            reader = csv.DictReader(old)
            past_rows = [row for row in reader if int(row["step"]) <= completed]
        if past_rows:
            repaired = path.with_suffix(".tmp")
            with repaired.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(past_rows[0]))
                writer.writeheader()
                writer.writerows(past_rows)
            repaired.replace(path)
            mode = "a"
    try:
        with path.open(mode, newline="", encoding="utf-8") as file:
            for step in range(completed + 1, target_steps + 1):
                model.feed_data(x, data, demo.LAMBDA, demo.GAMMA, step)
                if not np.isfinite(model.current_loss):
                    raise FloatingPointError(f"nonfinite loss at step {step}")
                completed = step
                elapsed = previous + perf_counter() - started
                capped = elapsed >= plan["max_training_seconds"]
                if step == 1 or step % plan["log_every"] == 0 or step == target_steps or capped:
                    with torch.no_grad():
                        current = model(x)[-1].cpu().numpy()
                    row = {"step": step, "elapsed_s": elapsed, "loss_before_update": model.current_loss,
                           "lr_after_update": model.optimizer.param_groups[0]["lr"],
                           "max_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                           "max_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                           **metrics(current, gt, mask)}
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    if file.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    print(json.dumps(row, allow_nan=False), flush=True)
                if step % plan["checkpoint_every"] == 0 or step == target_steps or capped:
                    save_checkpoint(checkpoint, model, x, step, elapsed, fingerprints)
                if capped:
                    reason = "prespecified elapsed training limit reached"
                    break
    except (RuntimeError, FloatingPointError) as exc:
        failure = {"completed_steps": completed, "error": str(exc),
                   "checkpoint_exists": checkpoint.exists(), "elapsed_s": previous + perf_counter() - started,
                   "max_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                   "max_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
        save_json(ROOT / "复跑结果/中断" / (label + ".json"), failure)
        raise
    with torch.no_grad():
        prediction = model(x)[-1].cpu().numpy()
    result = {**metrics(prediction, gt, mask), "steps": completed, "stop_reason": reason,
              "elapsed_s": previous + perf_counter() - started,
              "max_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "max_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "initial": initial_metrics}
    np.savez(out / "reconstruction.npz", prediction=prediction, mask=mask,
             observed=observed.astype(np.float32), initial=initial.astype(np.float32),
             ground_truth=gt.astype(np.float32))
    save_json(out / "metrics.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
