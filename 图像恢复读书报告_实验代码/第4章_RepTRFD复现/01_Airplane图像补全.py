"""对应第 4 章的 Airplane 复现。调用原作者 RepTRFD 与 TV/SSTV，约 30% 观测。式 (4.1) 的张量环收缩和附录的固定基运算由作者模型实现。"""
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


def run(args):
    code = args.source.resolve()
    sys.path.insert(0, str(code))
    from Demo_inpainting import compute_tv_sstv_loss
    from model import RepTRFD
    from utils import (calculate_nrmse, calculate_psnr, calculate_ssim,
                       preprocess_inpainting, set_seed)

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    set_seed(1)
    image = args.data.resolve() / "airplane.tiff"
    revision = (code.parent / "RepTRFD版本.txt").read_text(encoding="utf-8").strip()
    config = {
        "revision": revision, "seed": 1, "file": image.name, "sampling_ratio": 0.3,
        "input_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "ranks": [20, 20, 20], "depths": [1, 1, 2], "width": 256, "expansion": 10,
        "omega_0": 90, "learning_rate": 3e-4, "weight_decay": 0.5,
        "gamma1": 5e-5, "gamma2": 5e-5, "steps": args.steps, "log_every": args.log_every,
        "threads": args.threads, "torch": torch.__version__, "numpy": np.__version__,
        "device": str(device), "python": platform.python_version(),
        "benchmark": "Official Airplane inpainting demo; wrappers add logging and exports",
    }
    save_json(args.output / "config.json", config)
    gt, obs, mask = preprocess_inpainting(str(image), 0.3, device, key=None)
    coordinates = [torch.linspace(-1, 1, size, device=device)[:, None] for size in gt.shape]
    model = RepTRFD(ranks=config["ranks"], hidden_dims=config["width"],
                    expansion=config["expansion"], omega_0=config["omega_0"],
                    depths=config["depths"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    deltas = {"shape": list(gt.shape), "trainable_params": sum(p.numel() for p in model.parameters()),
              "actual_sampling_ratio": float(mask.float().mean().item())}
    print(json.dumps({**config, **deltas}), flush=True)
    fields = ("iteration", "elapsed_seconds", "loss", "fidelity", "regularization", "psnr")
    started = perf_counter()
    with (args.output / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(args.steps):
            prediction = model(coordinates)
            data = torch.norm(prediction * mask - obs * mask, p="fro")
            prediction[mask == 1] = obs[mask == 1]
            regularization = compute_tv_sstv_loss(prediction, config["gamma1"], config["gamma2"])
            loss = data + regularization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if index % args.log_every == 0 or index == args.steps - 1:
                with torch.no_grad():
                    raw = model(coordinates)
                    prediction = raw.clone()
                    prediction[mask == 1] = obs[mask == 1]
                    psnr = float(calculate_psnr(prediction, gt))
                row = {"iteration": index, "elapsed_seconds": perf_counter() - started,
                       "loss": loss.item(), "fidelity": data.item(),
                       "regularization": regularization.item(), "psnr": psnr}
                if not all(np.isfinite(value) for value in row.values()):
                    raise RuntimeError(f"Non-finite benchmark metric: {row}")
                writer.writerow(row)
                file.flush()
                print(json.dumps(row), flush=True)
    with torch.no_grad():
        metrics = {**deltas, "psnr": psnr, "ssim": float(calculate_ssim(prediction, gt)),
                   "nrmse": float(calculate_nrmse(prediction, gt)), "steps": args.steps,
                   "elapsed_seconds": perf_counter() - started}
        np.savez_compressed(args.output / "reconstruction.npz",
                            prediction=prediction.cpu().numpy(), raw_prediction=raw.cpu().numpy(),
                            ground_truth=gt.cpu().numpy(), observed=obs.cpu().numpy(),
                            mask=mask.cpu().numpy().astype(bool))
    save_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")



if __name__ == "__main__":
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    run(SimpleNamespace(
        source=root / "原论文代码/RepTRFD", data=root / "数据/Airplane",
        output=root / "复跑结果/第4章/Airplane", steps=6001, log_every=100,
        device="cpu", threads=2,
    ))
