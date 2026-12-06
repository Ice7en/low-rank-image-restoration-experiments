"""对应 §5.3.1 及附录 B.1。复用原 RepTRFD、直接 TRFD 支路和训练运算。两臂共享预处理张量与掩码；记录全图原输出的低、高频误差。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "辅助代码"))

import argparse
from copy import deepcopy
import csv
import json
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn

from common import HANDOFF, ROOT, save_json, save_rows, sha256

SOURCE = HANDOFF / "原论文代码/RepTRFD"
sys.path.insert(0, str(SOURCE))
from Demo_inpainting import compute_tv_sstv_loss
from model import RepTRFD, TRBranch
from utils import calculate_psnr, calculate_ssim, set_seed


class DirectBranch(TRBranch):
    """Paper Eq. (5): output the r_prev by r_next slice directly."""

    def __init__(self, reference):
        nn.Module.__init__(self)
        self.rank_prev, self.rank_next = reference.rank_prev, reference.rank_next
        trunk = [deepcopy(layer) for layer in list(reference.network)[:-2]]
        final = nn.Linear(reference.network[-2].in_features, self.rank_prev * self.rank_next)
        nn.init.xavier_uniform_(final.weight)
        nn.init.zeros_(final.bias)
        self.network = nn.Sequential(*trunk, final, nn.ReLU())

    def forward(self, feat):
        return self.network(feat).reshape(-1, self.rank_prev, self.rank_next).permute(1, 0, 2)


class ColorFirstRepTRFD(RepTRFD):
    def reconstruct_tr_tensor(self, factor1, factor2, factor3):
        return torch.einsum("aib,bjka->ijk", factor1,
                            torch.einsum("bjc,cka->bjka", factor2, factor3))


def image_scores(raw, gt, observed, mask, cutoffs):
    merged = torch.where(mask, observed, raw)
    values = {"psnr": float(calculate_psnr(merged, gt)), "ssim": float(calculate_ssim(merged, gt)),
              "raw_psnr": float(calculate_psnr(raw, gt))}
    fy = np.fft.fftfreq(gt.shape[0])[:, None]
    fx = np.fft.fftfreq(gt.shape[1])[None, :]
    bins = np.digitize(np.sqrt(fy**2 + fx**2), cutoffs)
    for mode, image in (("raw", raw), ("observed_overwrite", merged)):
        error = (image - gt).detach().cpu().numpy()
        coeff = np.fft.fft2(error, axes=(0, 1), norm="ortho")
        for index, band in enumerate(("low", "mid", "high")):
            values[f"{mode}_{band}_rmse"] = float(np.sqrt(np.sum(np.abs(coeff[bins == index])**2) / error.size))
    return values


def complexity(model, coords):
    try:
        with torch.no_grad(), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True,
                with_flops=True) as profile:
            model(coords)
        ops = {entry.key: entry.flops for entry in profile.key_averages() if entry.flops}
    except RuntimeError as error:
        ops = {"profiler_error": str(error)}
    affine = sum(2 * len(coordinate) * layer.in_features * layer.out_features
                 for coordinate, branch in zip(coords, model.branches)
                 for layer in branch.network if isinstance(layer, nn.Linear))
    affine += sum(2 * len(coordinate) * model.shared_net.net[0].linear.out_features for coordinate in coords)
    h, w, c = map(len, coords)
    r = model.branches[0].rank_prev
    # The contraction is identical between arms. Cheapest path contracts a spatial axis with color first.
    ring_cheapest = 2 * min(h, w) * c * r**3 + 2 * h * w * c * r**2
    fixed = sum(2 * len(coord) * branch.rank_prev * branch.basis.numel()
                for coord, branch in zip(coords, model.branches) if hasattr(branch, "basis"))
    return {"profiled_cpu_operator_flops": ops, "dense_affine_flops": affine,
            "fixed_projection_flops": fixed, "ring_cheapest_flops": ring_cheapest,
            "analytic_total_cheapest_flops": affine + fixed + ring_cheapest}


def train(model, coords, data, plan, directory, steps):
    gt, observed, mask = data
    optimizer = torch.optim.Adam(model.parameters(), lr=plan["adam_lr"], weight_decay=plan["weight_decay"])
    thresholds = plan["observed_rmse_thresholds"]
    mesh_size = (int(mask.sum()), int((~mask).sum()))
    hit, table = {}, []
    started = perf_counter()
    with (directory / "training.csv").open("w", newline="", encoding="utf-8") as file:
        for step in range(steps + 1):
            prediction = model(coords)
            residual = prediction - gt
            data_loss = torch.linalg.vector_norm(prediction * mask - observed)
            regularizer = compute_tv_sstv_loss(torch.where(mask, observed, prediction), plan["tv"], plan["sstv"])
            loss = data_loss + regularizer
            with torch.no_grad():
                obs_rmse = data_loss.item() / np.sqrt(mesh_size[0])
                miss_rmse = (torch.linalg.vector_norm(residual * ~mask).item() / np.sqrt(mesh_size[1]))
                elapsed = perf_counter() - started
                timed_out = elapsed >= plan["max_training_seconds_per_arm"]
                row = {"step": step, "elapsed_s": elapsed, "loss": loss.item(), "fidelity": data_loss.item(),
                       "regularization": regularizer.item(), "observed_rmse": obs_rmse, "missing_rmse": miss_rmse}
                if not all(np.isfinite(v) for v in row.values()):
                    raise ValueError(f"Nonfinite result at {directory.name}, step {step}")
                writer = csv.DictWriter(file, fieldnames=list(row))
                if step == 0:
                    writer.writeheader()
                writer.writerow(row)
                first_hits = [threshold for threshold in thresholds if threshold not in hit and obs_rmse <= threshold]
                sample = step % plan["image_metrics_every"] == 0 or step == steps or timed_out or first_hits
                if sample:
                    detail = {**row, **image_scores(prediction, gt, observed, mask, plan["fft_band_cutoffs_cyc_per_pixel"])}
                    for threshold in first_hits:
                        hit[threshold] = detail
                    table.append(detail)
                    if step % 250 == 0 or step == steps or timed_out or first_hits:
                        print(directory.name, json.dumps(row), flush=True)
                    file.flush()
            if step == steps or timed_out:
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    info = {**table[-1], "stop_reason": "per-arm walltime cap" if timed_out else "training budget reached",
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "fixed_basis_entries": sum(branch.basis.numel() for branch in model.branches if hasattr(branch, "basis"))}
    save_rows(directory / "image_metrics.csv", table)
    fields = ["step", "observed_rmse", "missing_rmse", "psnr", "ssim", "observed_overwrite_high_rmse"]
    save_rows(directory / "matched.csv", [
        {"target": threshold, "reached": threshold in hit,
         **{name: hit.get(threshold, {}).get(name) for name in fields}} for threshold in thresholds
    ])
    with torch.no_grad():
        raw = prediction.detach().cpu()
        merged = torch.where(mask, observed, prediction).detach().cpu()
        np.savez_compressed(directory / "reconstruction.npz", raw_prediction=raw.numpy(), prediction=merged.numpy())
    save_json(directory / "metrics.json", info)
    return optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device")
    args = parser.parse_args()
    plan = {'seeds': [1, 116, 271],
     'shape': [256, 256, 3],
     'ranks': [20, 20, 20],
     'depths': [1, 1, 2],
     'width': 256,
     'expansion': 10,
     'omega_0': 90,
     'sampling_ratio': 0.3,
     'adam_lr': 0.0003,
     'weight_decay': 0.5,
     'tv': 5e-05,
     'sstv': 5e-05,
     'steps': 6001,
     'smoke_steps': 12,
     'image_metrics_every': 50,
     'observed_rmse_thresholds': [0.1, 0.05, 0.03, 0.02, 0.01],
     'fft_band_cutoffs_cyc_per_pixel': [0.08, 0.2],
     'threads': 2,
     'device': 'cpu',
     'max_training_seconds_per_arm': 1200}
    assert args.seed in plan["seeds"]
    torch.set_num_threads(plan["threads"])
    device = torch.device(args.device or plan["device"])
    (ROOT / "复跑结果/检查点").mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    plan["actual_device"] = str(device)
    directory = ROOT / "复跑结果" / ("第5章/Airplane分频短跑" if args.smoke else "第5章/Airplane分频") / str(args.seed)
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        print(f"{directory.name} already has a worker or saved artifacts; preserved", flush=True)
        return
    # 直接读取实验留存的预处理张量和逐种子掩码，避免 resize 版本差异。
    archived = ROOT / "数据/Airplane分频输入" / f"种子{args.seed}.npz"
    with np.load(archived) as original:
        gt, obs, mask = (torch.from_numpy(original[key]) for key in
                         ("ground_truth", "observed", "mask"))
    assert list(gt.shape) == plan["shape"] and (obs == gt * mask).all()
    mask = mask.bool()
    coords = [torch.linspace(-1, 1, size).reshape(-1, 1) for size in gt.shape]
    set_seed(args.seed)
    rep = ColorFirstRepTRFD(plan["ranks"], plan["width"], plan["expansion"], plan["omega_0"], plan["depths"])
    direct = deepcopy(rep)
    direct.branches = nn.ModuleList(DirectBranch(branch) for branch in rep.branches)
    # Verify the operation and all factor gradients against the released contraction.
    probe = [torch.randn(3, n, 3, dtype=torch.float64, requires_grad=True) for n in [9, 7, 3]]
    official = RepTRFD.reconstruct_tr_tensor(rep, *probe)
    optimized = rep.reconstruct_tr_tensor(*probe)
    cotangent = torch.linspace(-1, 1, official.numel(), dtype=official.dtype).reshape(official.shape)
    torch.testing.assert_close(optimized, official, atol=1e-12, rtol=1e-12)
    for original, current in zip(torch.autograd.grad((official*cotangent).sum(), probe),
                                 torch.autograd.grad((optimized*cotangent).sum(), probe)):
        torch.testing.assert_close(current, original, atol=1e-12, rtol=1e-12)
    np.savez_compressed(directory / "inputs.npz", ground_truth=gt.numpy(), observed=obs.numpy(), mask=mask.numpy())
    save_json(directory / "config.json", {**plan, "seed": args.seed, "smoke": args.smoke,
              "input_source": "原实验预处理张量及掩码", "sample_counts_rgb": mask.sum((0, 1)).tolist(),
              "torch": torch.__version__, "python": platform.python_version(),
              "contraction": "exact algebraic color-first order, forward and gradient validated in float64",
              "author_revision": (SOURCE.parent / "RepTRFD版本.txt").read_text(encoding="utf-8").strip(),
              "source_sha256": {p.name: sha256(p) for p in [archived, SOURCE / "model.py", SOURCE / "utils.py",
                                                         SOURCE / "Demo_inpainting.py"]}})
    steps = plan["smoke_steps"] if args.smoke else plan["steps"]
    for label, model in (("TRFD", direct), ("RepTRFD", rep)):
        arm = directory / label
        arm.mkdir()
        save_json(arm / "complexity.json", complexity(model, coords))
        optimizer = train(model.to(device), [p.to(device) for p in coords],
                          tuple(p.to(device) for p in (gt, obs, mask)), plan, arm, steps)
        if not args.smoke:
            checkpoint = ROOT / "复跑结果/检查点" / f"Airplane分频_{args.seed}_{label}.pt"
            with checkpoint.open("wb") as stream:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "seed": args.seed, "arm": label, "step": json.loads(
                                (arm / "metrics.json").read_text(encoding="utf-8"))["step"]}, stream)


if __name__ == "__main__":
    main()
