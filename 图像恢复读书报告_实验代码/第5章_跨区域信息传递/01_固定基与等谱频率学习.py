"""对应 §5.1.1、§5.3.1。复算配对两区误差和表 5.2 所用的连续环训练。

保留原模型、数据与 Adam 设置，仅选取报告用到的配对臂。
"""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.backends import opt_einsum

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "辅助代码"))
from controlled import SETTINGS, RingNetwork, fit, matched_bases, synthetic_data, write_csv


if __name__ == "__main__":
    cfg = SETTINGS
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    opt_einsum.enabled = False
    targets, labels, _ = synthetic_data(cfg)
    out = ROOT / "复跑结果/第5章/固定基和等谱目标"
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        full = np.ones(cfg["shape"], dtype=bool)
        partial = np.zeros(full.size, dtype=bool)
        partial[rng.choice(full.size, round(full.size * cfg["observed_fraction"]), replace=False)] = True
        masks = {"full": full, "partial": partial.reshape(full.shape)}
        r, exp = cfg["rank"], cfg["expansion"]
        basis_by_mode = [matched_bases(r, r * exp, seed + 1000 + k) for k in range(3)]
        for case, X in targets.items():
            for observation, observed in masks.items():
                # 终点频率比较用 Xavier。高频独立组的部分观测另配对偏斜谱基。
                families = ("xavier", "skew") if (case, observation) == ("high_independent", "partial") else ("xavier",)
                for basis in families:
                    torch.manual_seed(seed)
                    model = RingNetwork(cfg["shape"], cfg["hidden"], r, exp, cfg["omega"],
                                        [family[basis] for family in basis_by_mode])
                    scores = fit(model, X, observed, labels, cfg,
                                 out / f"{seed}_{case}_{observation}_{basis}", "ring")
                    rows.append({"seed": seed, "case": case, "observation": observation, "basis": basis, **scores})
    write_csv(out / "两区终点.csv", rows)
