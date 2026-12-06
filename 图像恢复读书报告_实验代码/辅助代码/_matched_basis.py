"""Same initial tensor and effective functional weights across five latent bases."""
from time import perf_counter

import numpy as np
import torch

from common import rmse
from controlled import spectral_stats


def norm(x):
    return float(np.linalg.norm(x))


def train(forward, latent, target, mask, lr, name, plan):
    parameters = latent.detach().clone().requires_grad_()
    opt = (torch.optim.SGD([parameters], lr=lr) if name == "GD"
           else torch.optim.Adam([parameters], lr=lr))
    rows, hits = [], {}
    started = perf_counter()
    previous = None
    for step in range(plan["steps"] + 1):
        opt.zero_grad()
        output = forward(parameters)
        error = output[mask] - target[mask]
        loss = 0.5 * error.square().mean()
        loss.backward()
        gradient = parameters.grad.norm().item()
        if not np.isfinite(loss.item()) or not np.isfinite(gradient):
            raise FloatingPointError(f"{name} diverged at step {step}")
        prediction = output.detach().numpy()
        obs = rmse(error.detach().numpy())
        if step == 0:
            thresholds = [obs * fraction for fraction in plan["matched_fraction"]]
        first_hits = [i for i, threshold in enumerate(thresholds) if obs <= threshold and i not in hits]
        if step % plan["log_every"] == 0 or first_hits or step == plan["steps"]:
            update = prediction - previous if previous is not None else np.zeros_like(prediction)
            row = {"step": step, "loss": loss.item(), "gradient_l2": gradient,
                   "per_step_output_update_l2": norm(update),
                   "per_step_obs_update_rmse": rmse(update[mask.numpy()]),
                   "per_step_miss_update_rmse": rmse(update[~mask.numpy()]),
                   **spectral_stats(prediction, target.numpy(), mask.numpy(), plan["frequency_cutoff"])}
            rows.append(row)
            hits.update({i: row for i in first_hits})
        if step < plan["steps"]:
            opt.step()
            previous = prediction
    fields = ("step", "observed_rmse", "missing_rmse", "high_band_rmse", "low_band_rmse", "global_nrmse")
    return rows, [{"fraction": fraction, "target": thresholds[i], "reached": i in hits,
                   **{field: hits.get(i, {}).get(field) for field in fields}}
                  for i, fraction in enumerate(plan["matched_fraction"])], parameters.detach().numpy(), (
                      prediction, perf_counter() - started)
