"""对应 §3.2、附录 B 的 DELTA 运算。固定自表达层、掩码与整图插值初值，中心裁剪 64×64 仅改变核范数权重。保留原训练和评估。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch
from scipy.io import loadmat
from skimage.metrics import structural_similarity


def run(args):
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    import demo_TC as demo
    import utils

    def legacy_ssim(a, b, *, multichannel, **kwargs):
        return structural_similarity(a, b, channel_axis=-1 if multichannel else None, **kwargs)

    utils.structural_similarity = legacy_ssim
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    base = args.data.resolve()
    path_gt = base / f"{demo.DATA_NAME}_gt.mat"
    path_mask = base / f"{demo.DATA_NAME}_{demo.SAMPLE_RATE}_mask.mat"
    path_input = base / f"{demo.DATA_NAME}_{demo.SAMPLE_RATE}_input.mat"
    gt = np.asarray(loadmat(path_gt)["Nhsi"], dtype=np.float64)
    mask = loadmat(path_mask)["mask"].astype(bool)
    initial = loadmat(path_input)["input"]
    official_shape = list(gt.shape)
    if args.crop:
        y = (gt.shape[0] - args.crop) // 2
        x = (gt.shape[1] - args.crop) // 2
        cut = np.s_[y:y+args.crop, x:x+args.crop, :]
        gt, mask, initial = gt[cut], mask[cut], initial[cut]
    observed = gt * mask
    mask_t = torch.tensor(mask.copy(), dtype=torch.int, device=device)
    observed_t = torch.tensor(observed, dtype=torch.float32, device=device)
    x_in = torch.tensor(initial.copy(), dtype=torch.float32, device=device, requires_grad=True)
    _, n2, n3 = gt.shape
    model = demo.DELTAm(n2, n3, demo.EXPAND * n3, demo.MULTIHEADNUM,
                        demo.ENCODER_NUM, demo.OPTIMIZER_LR, demo.STEP_SIZE,
                        demo.SCHEDULER_GAMMA)
    model.init_train()
    model.to(device)
    model.init_optimizer([*model.parameters(), x_in])
    weight = demo.LAMBDA if args.nuclear_weight is None else args.nuclear_weight
    config = {
        "source": "Author DELTA split PyTorch demo", "dataset": demo.DATA_NAME,
        "shape": list(gt.shape), "official_shape": official_shape,
        "crop": args.crop or None, "seed": args.seed, "sampling_ratio_label": demo.SAMPLE_RATE,
        "actual_fraction": float(mask.mean()), "steps": args.steps, "log_every": args.log_every,
        "max_training_seconds": args.max_seconds,
        "lambda": weight, "gamma": demo.GAMMA, "encoder_layers": demo.ENCODER_NUM,
        "heads": demo.MULTIHEADNUM, "expansion": demo.EXPAND, "lr": demo.OPTIMIZER_LR,
        "scheduler_step": demo.STEP_SIZE, "scheduler_gamma": demo.SCHEDULER_GAMMA,
        "threads": args.threads, "device": str(device), "torch": torch.__version__,
        "numpy": np.__version__, "python": platform.python_version(),
        "model_and_data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (source/"demo_TC.py", path_gt, path_mask, path_input)},
        "trainable_params": sum(p.numel() for p in model.parameters()) + x_in.numel(),
        "benchmark": ("Center-crop mechanism run" if args.crop else
                      "Full image author benchmark") + f", {args.steps}/{demo.EPOCH_NUM} steps",
    }
    save_json(args.output / "config.json", config)
    print(json.dumps(config), flush=True)
    started = perf_counter()
    with (args.output / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["iteration", "elapsed_seconds", "loss", "psnr",
                                                  "missing_rmse", "learning_rate"])
        writer.writeheader()
        data = {"mask": mask_t, "label": observed_t}
        for i in range(1, args.steps + 1):
            prediction = model.feed_data(x_in, data, weight, demo.GAMMA, i)
            time_limit = args.max_seconds is not None and perf_counter() - started >= args.max_seconds
            if i == 1 or i % args.log_every == 0 or i == args.steps or time_limit:
                y = prediction.numpy()
                mse = ((y - gt) ** 2).mean(axis=(0, 1))
                row = {"iteration": i, "elapsed_seconds": perf_counter() - started,
                       "loss": float(model.current_loss),
                       "psnr": float(np.mean(-10 * np.log10(mse))),
                       "missing_rmse": float(np.sqrt(np.mean((y[~mask] - gt[~mask]) ** 2))),
                       "learning_rate": model.optimizer.param_groups[0]["lr"]}
                if not all(np.isfinite(item) for item in row.values()):
                    raise RuntimeError(f"Non-finite benchmark metric: {row}")
                writer.writerow(row)
                file.flush()
                print(json.dumps(row), flush=True)
            if time_limit:
                break
    psnr, ssim, sam = demo.qualify(y, gt)
    initial_error = initial - gt
    initial_psnr = np.mean(-10 * np.log10(np.mean(initial_error ** 2, axis=(0, 1))))
    metrics = {"psnr": float(psnr), "ssim": float(ssim), "sam_deg": float(sam),
               "missing_rmse": row["missing_rmse"], "elapsed_seconds": row["elapsed_seconds"],
               "initial_psnr": float(initial_psnr),
               "initial_missing_rmse": float(np.sqrt(np.mean(initial_error[~mask] ** 2))),
               "steps": i, "requested_steps": args.steps, "time_limit_reached": time_limit,
               "trainable_params": config["trainable_params"]}
    # The official feed_data returns the prediction evaluated before the last update.
    np.savez_compressed(args.output / "reconstruction.npz", prediction=y, ground_truth=gt,
                        mask=mask, observed=observed, initial=initial,
                        coefficients=model.express.detach().cpu().numpy())
    save_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")



if __name__ == "__main__":
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    for weight, name in ((0.001, "核范数权重0.001"), (0.0, "核范数权重0")):
        run(SimpleNamespace(
            source=root / "原论文代码/DELTA/TPAMI_demo_release",
            data=root / "数据/Balloons", output=root / "复跑结果/第3章" / name,
            crop=64, nuclear_weight=weight, steps=3100, seed=1, threads=2,
            device="cpu", log_every=100, max_seconds=None,
        ))
