"""对应 §3.1、图 3.1 和附录代码 B.3。由原有的等谱构造精简。"""
from pathlib import Path

import numpy as np


def equal_spectrum(frequency):
    phase = 2 * np.pi * frequency * np.arange(32) / 32
    u = np.stack((np.cos(phase), np.sin(phase)), axis=1) / 4
    groups = np.repeat([0, 1], 4)
    angles = np.tile(np.arange(4) * np.pi / 4, 2)
    # 固定列范数。两组各占一条线，另一构造的两组各张成整个平面。
    separate = np.eye(2)[:, groups] / 2
    shared = np.stack((np.cos(angles), np.sin(angles))) / 2
    spectrum = np.array([1.0, 0.65, 0.8])
    spectrum /= np.linalg.norm(spectrum)
    return tuple(np.einsum("ia,aj,k->ijk", u, v, spectrum)
                 for v in (separate, shared))

if __name__ == "__main__":
    saved = Path(__file__).resolve().parents[1] / "数据/连续环对照/data.npz"
    ref_spectrum = None
    with np.load(saved) as archive:
        for key, frequency in (("low", 2), ("high", 11)):
            for group, X in zip(("independent", "overlap"), equal_spectrum(frequency)):
                np.testing.assert_allclose(X, archive[f"{key}_{group}"], atol=1e-13)
                U, sigma, Vt = np.linalg.svd(X[:, :, 0], full_matrices=False)
                leverage = np.sum(Vt[:2] ** 2, axis=0)
                ranks = [np.linalg.matrix_rank(X[:, j:j+4, 0]) for j in (0, 4)]
                np.testing.assert_allclose(leverage, 0.25, atol=1e-13)
                assert ranks == ([1, 1] if group == "independent" else [2, 2])
                if ref_spectrum is None:
                    ref_spectrum = sigma
                np.testing.assert_allclose(sigma, ref_spectrum, atol=1e-13)
                print(f"f={frequency}, {group}: 奇异值 {sigma[:2]}, 组内秩 {ranks}, 杠杆分数 {leverage}")
