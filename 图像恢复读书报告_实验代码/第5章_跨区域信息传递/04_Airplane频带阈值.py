"""对应 §5.3.1 的 Airplane 旁栏与附录 B.1。从归档误差重算首次达标步。"""
import csv
from pathlib import Path

import numpy as np


def truth_band_rms(X):
    """二维空间 FFT 逐通道转换，沿同一径向掩码分频。"""
    row, col = np.meshgrid(np.fft.fftfreq(X.shape[0]), np.fft.fftfreq(X.shape[1]), indexing="ij")
    radius = np.hypot(row, col)
    spectrum = np.fft.fft2(X, axes=(0, 1))
    return tuple(np.sqrt(np.mean(np.fft.ifft2(spectrum * band[..., None],
                                              axes=(0, 1)).real ** 2))
                 for band in (radius < 0.08, radius >= 0.20))


def first_three(rows, col, scale, threshold):
    """排除第 0 步与非例行采样，返回连续三次达标的首步。"""
    earliest = None
    for index in range(len(rows) - 2):
        block = rows[index:index+3]
        steps = [int(row["step"]) for row in block]
        if np.array_equal(np.diff(steps), [50, 50]) and all(
                float(row[col]) / scale <= threshold for row in block):
            earliest = steps[0]
            break
    return earliest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    results = root / "实验结果/第5章"
    with (results / "Airplane分频阈值步数.csv").open(encoding="utf8", newline="") as stream:
        original = list(csv.DictReader(stream))
    for row in original:
        seed, model = row["seed"], row["model"]
        with np.load(root / f"数据/Airplane分频输入/种子{seed}.npz") as data:
            low, high = truth_band_rms(data["ground_truth"].astype(np.float64))
        np.testing.assert_allclose([low, high], [float(row["truth_low_rms"]), float(row["truth_high_rms"])], rtol=1e-6)
        with (results / f"Airplane分频/种子{seed}/{model}.csv").open(encoding="utf8", newline="") as stream:
            trace = [r for r in csv.DictReader(stream) if int(r["step"]) and int(r["step"]) % 50 == 0]
        thresholds = (first_three(trace, "raw_low_rmse", low, .75),
                      first_three(trace, "raw_high_rmse", high, .75),
                      first_three(trace, "raw_high_rmse", high, .50))
        expected = tuple(int(row[name]) if row[name] else None
                         for name in ("low_75_step", "high_75_step", "high_50_step"))
        assert thresholds == expected, (seed, model, thresholds, expected)
        print(seed, model, thresholds)
