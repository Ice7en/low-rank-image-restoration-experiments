"""对应 §3.1.3。分别固定组内谱或全局谱，只改变两子空间的主角度；比较组外混合与缺失 RMSE。移植自原主角度配对实验。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "辅助代码"))

import argparse
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import subspace_angles

from common import HANDOFF, ROOT, rmse, save_json, save_rows

from verify_math import projection, soft_self_expression


def cross_mass(z, group_mask):
    vals = np.abs(z)
    return float(vals[~group_mask].sum() / vals.sum())


def leverage(x, r):
    u, sv, vh = np.linalg.svd(x, full_matrices=False)
    assert np.sum(sv > 1e-10) == r
    return sv[:r], (u[:, :r]**2).sum(axis=1), (vh[:r]**2).sum(axis=0)


def fit(x, mask, within, shared, steps, plan):
    truth = torch.from_numpy(x)
    sample = torch.from_numpy(mask)
    observed = torch.where(sample, truth, 0.)
    x_input = observed.clone().requires_grad_()
    z = (0.8 * torch.eye(x.shape[1], dtype=torch.float64)).requires_grad_()
    allowed = torch.from_numpy(within) if not shared else torch.ones_like(z)
    optimizer = torch.optim.Adam([x_input, z], lr=plan["learning_rate"])
    curve = []
    for step in range(steps + 1):
        optimizer.zero_grad()
        coefficients = z * allowed
        prediction = x_input @ coefficients
        data_loss = (prediction[sample] - observed[sample]).square().mean()
        nuc = torch.linalg.matrix_norm(coefficients, ord="nuc")
        reconstruction = (x_input - prediction).square().mean()
        loss = data_loss + plan["nuclear_penalty"] * nuc + plan["self_expression_penalty"] * reconstruction
        if step % 20 == 0 or step == steps:
            error = (prediction - truth).detach().numpy()
            curve.append({"step": step, "loss": loss.item(),
                          "observed_rmse": rmse(error[mask]), "missing_rmse": rmse(error[~mask]),
                          "cross_group_fraction": cross_mass(coefficients.detach().numpy(), within)})
        if step < steps:
            loss.backward()
            optimizer.step()
    return curve, coefficients.detach().numpy(), prediction.detach().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan = {'seeds': [116, 271, 593],
     'angles_degrees': [5, 15, 30, 45, 60, 75, 90],
     'rows': 40,
     'samples_per_group': 12,
     'observed_entries_per_column': 8,
     'shared_energy_each_group': 0.6,
     'rotating_energy_total': 0.8,
     'energy_tolerance': 1e-11,
     'steps': 400,
     'smoke_steps': 8,
     'learning_rate': 0.015,
     'nuclear_penalty': 0.001,
     'self_expression_penalty': 0.0001,
     'soft_clean_self_expression_tau': 0.04}
    torch.set_num_threads(1)
    out = ROOT / "复跑结果" / "第3章/主角度与补全"
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "config.json", {**plan, "torch": torch.__version__, "smoke": args.smoke})
    rows, curves = [], []
    time = perf_counter()
    n, m = plan["rows"], plan["samples_per_group"]
    t = plan["rotating_energy_total"]
    shared_energy = plan["shared_energy_each_group"]
    angles = plan["angles_degrees"]
    tol = plan["energy_tolerance"]
    delta = (t/2)**2 * np.sin(np.deg2rad(min(angles)))**2
    labels = np.repeat([0, 1], m)
    within = labels[:, None] == labels[None, :]
    for seed in plan["seeds"][:1] if args.smoke else plan["seeds"]:
        rng = np.random.default_rng(seed)
        phi = np.arange(m) * 2 * np.pi / m
        # Orthogonal coefficient profiles with equal column norms.
        c = np.sqrt(2/m) * np.stack([np.cos(phi), np.sin(phi)])
        # Equal leverage across the two groups is required. Uniform leverage within a group
        # is unnecessary, and the realized within-group profile is kept fixed.
        u = np.linalg.qr(rng.normal(size=(n, 3)))[0]
        mask = np.zeros((n, 2 * m), dtype=bool)
        for j in range(2 * m):
            mask[rng.choice(n, plan["observed_entries_per_column"], replace=False), j] = True
        arrays = {"mask": mask, "feature_frame": u, "labels": labels, "sample_profiles": c}
        base_lev = None
        for condition in ("fixed_local", "matched_global"):
            for angle in ([angles[0], angles[-1]] if args.smoke else angles):
                theta = np.deg2rad(angle)
                if condition == "fixed_local" or angle == min(angles):
                    a = b = t/2
                else:
                    discriminant = max(0., t*t - 4*delta / np.sin(theta)**2)
                    a = (t + np.sqrt(discriminant))/2
                    b = delta / (a * np.sin(theta)**2)
                assert min(a, b) > 0
                u0, u1, u2 = u.T
                v1 = np.cos(theta/2)*u1 - np.sin(theta/2)*u2
                v2 = np.cos(theta/2)*u1 + np.sin(theta/2)*u2
                frames = (np.column_stack((u0, v1)), np.column_stack((u0, v2)))
                x = np.hstack([frame @ np.diag(np.sqrt([shared_energy, weight])) @ c
                               for frame, weight in zip(frames, (a, b))])
                angles_svd = np.rad2deg(subspace_angles(*frames))[::-1]
                np.testing.assert_allclose(angles_svd, [0, angle], atol=2e-6, rtol=0)
                cosine = v1 @ v2
                actual_angle = np.rad2deg(np.arctan2(np.linalg.norm(v2 - cosine*v1), abs(cosine)))
                np.testing.assert_allclose(actual_angle, angle, atol=1e-10, rtol=0)
                sv, lev_rows, lev_samples = leverage(x, 3)
                if base_lev is None:
                    base_lev = (lev_rows, lev_samples)
                np.testing.assert_allclose(lev_rows, base_lev[0], atol=tol)
                np.testing.assert_allclose(lev_samples, base_lev[1], atol=tol)
                assert abs(np.linalg.norm(x)**2 - (2*shared_energy+t)) < tol
                loc = [leverage(x[:, j*m:(j+1)*m], 2)[0] for j in range(2)]
                if condition == "fixed_local":
                    np.testing.assert_allclose(loc, np.tile(np.sqrt([shared_energy, t/2]), (2, 1)), atol=tol)
                else:
                    eigs = (t + np.array([1, -1]) * np.sqrt(t*t - 4*delta))/2
                    np.testing.assert_allclose(sv, np.sqrt(np.sort([2*shared_energy,*eigs])[::-1]), atol=tol)
                exact_z = projection(x)
                soft_z = soft_self_expression(x, plan["soft_clean_self_expression_tau"], 1.)
                key = f"{condition}_{angle}"
                arrays.update({f"{key}_truth": x, f"{key}_exact": exact_z, f"{key}_soft": soft_z,
                               f"{key}_row_leverage": lev_rows, f"{key}_sample_leverage": lev_samples})
                local_cond = np.array([np.linalg.cond(frames[labels[j]][mask[:,j]]) for j in range(2*m)])
                union_cond = np.array([np.linalg.cond(u[mask[:,j]]) for j in range(2*m)])
                arrays.update({f"{key}_cond_local": local_cond, f"{key}_cond_union": union_cond})
                prefix = {"seed": seed, "condition": condition, "angle_deg": angle,
                          "principal_angle_deg": actual_angle, "intersection_dimension": 1,
                          "global_rank": 3, "local_rank_each": 2, "observed_rate": float(mask.mean()),
                          "global_sv1": sv[0], "global_sv2": sv[1], "global_sv3": sv[2],
                          "local_a_sv1": loc[0][0], "local_a_sv2": loc[0][1],
                          "local_b_sv1": loc[1][0], "local_b_sv2": loc[1][1],
                          "energy": float(np.linalg.norm(x)**2),
                          "row_leverage_max_delta": float(np.max(np.abs(lev_rows-base_lev[0]))),
                          "sample_leverage_max_delta": float(np.max(np.abs(lev_samples-base_lev[1]))),
                          "clean_exact_cross_fraction": cross_mass(exact_z, within),
                          "clean_soft_cross_fraction": cross_mass(soft_z, within),
                          "median_observed_local_cond": float(np.median(local_cond)),
                          "max_observed_local_cond": float(np.max(local_cond)),
                          "median_observed_union_cond": float(np.median(union_cond))}
                for model in ("allow_cross_group", "block_cross_group"):
                    trace, z, pred = fit(x, mask, within, model == "allow_cross_group",
                                         plan["smoke_steps"] if args.smoke else plan["steps"], plan)
                    arrays.update({f"{key}_{model}_z": z, f"{key}_{model}_prediction": pred})
                    rows.append({**prefix, "model": model, **trace[-1]})
                    curves.extend({"seed": seed, "condition": condition, "angle_deg": angle,
                                   "model": model, **row} for row in trace)
        np.savez_compressed(out / f"seed_{seed}.npz", **arrays)
        print(f"主角度对照 seed {seed}: {perf_counter()-time:.2f}s cumulative", flush=True)
    save_rows(out / "final.csv", rows)
    save_rows(out / "curves.csv", curves)


if __name__ == "__main__":
    main()
