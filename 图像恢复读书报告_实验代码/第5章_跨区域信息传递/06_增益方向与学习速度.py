"""对应 §5.3.3、式 (5.6)。按原自由潜变量对照复算三种基的频带误差。"""
from pathlib import Path
import csv

import numpy as np


def orthogonal(rows, cols, rng):
    q, _ = np.linalg.qr(rng.normal(size=(cols, rows)))
    return q.T


def matched_bases(rank, width, seed):
    rng = np.random.default_rng(seed)
    bound = np.sqrt(6 / (rank + width))
    xavier = rng.uniform(-bound, bound, size=(rank, width))
    energy = np.sum(xavier ** 2)
    row_frame = orthogonal(rank, width, rng)
    equal = np.sqrt(energy / rank) * row_frame
    eigenvalues = np.geomspace(1, 9, rank)
    eigenvalues *= energy / eigenvalues.sum()
    skew = np.sqrt(eigenvalues)[:, None] * row_frame
    rotation = orthogonal(rank, rank, rng)
    rotated = rotation @ skew
    result = {"xavier": xavier, "orthogonal": equal, "skew": skew, "rotated": rotated}
    for matrix in result.values():
        np.testing.assert_allclose(np.sum(matrix ** 2), energy, atol=1e-12)
    np.testing.assert_allclose(equal @ equal.T, np.eye(rank) * energy / rank, atol=1e-12)
    np.testing.assert_allclose(np.linalg.svd(skew, compute_uv=False),
                               np.linalg.svd(rotated, compute_uv=False), atol=1e-12)
    if rank > 1:
        assert not np.allclose(skew @ skew.T, rotated @ rotated.T)
    return result


def spectral_stats(pred, expected, mask, cutoff):
    error = pred - expected
    frequencies = np.abs(np.fft.fftfreq(len(error)) * len(error))
    low = frequencies <= cutoff
    fft_error = np.fft.fft(error, axis=0, norm="ortho")
    fft_signal = np.fft.fft(expected, axis=0, norm="ortho")
    out = {"global_rmse": float(np.sqrt(np.mean(error ** 2))),
           "global_nrmse": float(np.linalg.norm(error) / np.linalg.norm(expected)),
           "observed_rmse": float(np.sqrt(np.mean(error[mask] ** 2))),
           "missing_rmse": float(np.sqrt(np.mean(error[~mask] ** 2))) if (~mask).any() else None,
           "output_rms": float(np.sqrt(np.mean(pred ** 2)))}
    for name, selection in (("low", low), ("high", ~low)):
        squared = np.sum(np.abs(fft_error[selection]) ** 2)
        baseline = np.sum(np.abs(fft_signal[selection]) ** 2)
        out[f"{name}_band_rmse"] = float(np.sqrt(squared / error.size))
        out[f"{name}_band_relative_energy"] = float(squared / baseline) if baseline > 1e-12 else None
    return out



if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with (root / "实验结果/第5章/旋转基的频带误差.csv").open(encoding="utf8", newline="") as stream:
        reference = {(int(r["seed"]), r["basis"], int(r["step"])): r for r in csv.DictReader(stream)}
    x = np.arange(32)
    Y = np.column_stack((np.cos(2*np.pi*2*x/32), np.zeros(32), np.cos(2*np.pi*11*x/32)))
    for seed in (116, 271, 593):
        for name, B in matched_bases(3, 9, seed + 1000).items():
            c = np.zeros((32, 9))
            for step in range(81):
                e = c @ B.T - Y
                if (seed, name, step) in reference:
                    scores = spectral_stats(Y+e, Y, np.ones_like(Y, dtype=bool), 4)
                    archived = reference[seed, name, step]
                    for metric, value in scores.items():
                        if archived[metric]:
                            np.testing.assert_allclose(value, float(archived[metric]), atol=1e-12, rtol=1e-9)
                    if step == 20:
                        print(seed, name, {k: v for k, v in scores.items() if "band" in k or "freq" in k})
                # 式 (5.6)。用行存储采样，故 BB^T 右乘每个位置的残差。
                next_c = c - .12 * (e @ B)
                np.testing.assert_allclose(next_c @ B.T - Y, e - .12 * e @ (B @ B.T), atol=1e-13)
                c = next_c
