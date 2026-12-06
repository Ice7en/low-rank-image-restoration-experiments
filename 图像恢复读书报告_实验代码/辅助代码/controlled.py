"""Paired synthetic recovery and fixed-basis ablations."""
import csv
from time import perf_counter

import numpy as np
import torch
from torch import nn
from verify_math import projection, soft_self_expression


SETTINGS = {'mathematics_seed': 20261126,
 'seeds': [116, 271, 593],
 'shape': [32, 8, 3],
 'frequencies': {'low': 2, 'high': 11},
 'low_band_max': 4,
 'observed_fraction': 0.35,
 'rank': 3,
 'expansion': 3,
 'hidden': 32,
 'omega': 25,
 'adam_lr': 0.004,
 'self_expression_lr': 0.015,
 'self_expression_weight': 0.001,
 'coefficient_weight': 0.0001,
 'steps': 240,
 'log_every': 5,
 'convergence_nrmse': 0.25,
 'basis_sgd_steps': 80,
 'basis_sgd_lr': 0.12,
 'threads': 1}


def synthetic_data(cfg):
    n, m, bands = cfg["shape"]
    if m != 8 or bands != 3:
        raise ValueError("The equal-column-leverage construction requires 8 columns and 3 bands")
    t = np.arange(n)
    c = np.array([1., .65, .8])
    c /= np.linalg.norm(c)
    labels = np.repeat([0, 1], 4)
    angles = np.tile(np.arange(4) * np.pi / 4, 2)
    right = {"independent": np.eye(2)[:, labels] / 2,
             "overlap": np.array([np.cos(angles), np.sin(angles)]) / 2}
    arrays, details = {}, {}
    reference = None
    for freq_label, f in cfg["frequencies"].items():
        phase = 2 * np.pi * f * t / n
        left = np.sqrt(2 / n) * np.stack([np.cos(phase), np.sin(phase)], axis=1)
        np.testing.assert_allclose(left.T @ left, np.eye(2), atol=1e-13)
        np.testing.assert_allclose(np.sum(left ** 2, axis=1), 2 / n, atol=1e-13)
        for geometry, matrix in right.items():
            np.testing.assert_allclose(matrix @ matrix.T, np.eye(2), atol=1e-13)
            np.testing.assert_allclose(np.sum(matrix ** 2, axis=0), 2 / m, atol=1e-13)
            x = np.einsum("ia,aj,k->ijk", left, matrix, c)
            spec = np.linalg.svd(np.moveaxis(np.fft.fft(x, axis=2), 2, 0), compute_uv=False)
            ranks = np.sum(spec > 1e-12, axis=1)
            assert np.all(ranks == 2)
            if reference is None:
                reference = spec
            np.testing.assert_allclose(spec, reference, atol=1e-13)
            np.testing.assert_allclose(np.linalg.norm(x) ** 2, 2, atol=1e-13)
            fourier = np.fft.fft(x, axis=0, norm="ortho")
            energy = np.sum(np.abs(fourier) ** 2, axis=(1, 2))
            unwanted = np.ones(n, dtype=bool)
            unwanted[[f, n-f]] = False
            assert energy[unwanted].sum() < 1e-22
            bases = []
            for group in [0, 1]:
                block = matrix[:, labels == group]
                u, s, _ = np.linalg.svd(block, full_matrices=False)
                bases.append(u[:, s > 1e-12])
            angles_deg = np.rad2deg(np.arccos(np.clip(np.linalg.svd(
                bases[0].T @ bases[1], compute_uv=False), 0, 1)))
            expected = 90 if geometry == "independent" else 0
            np.testing.assert_allclose(angles_deg, expected, atol=2e-6)
            key = f"{freq_label}_{geometry}"
            cross = labels[:, None] != labels[None, :]
            cross_fractions = {}
            for name, solver in (("exact", projection),
                                 ("soft", lambda a: soft_self_expression(a, .04, 1))):
                coeff = np.abs(np.stack([solver(x[:, :, band]) for band in range(bands)]))
                cross_fractions[name] = float(coeff[:, cross].sum() / coeff.sum())
            arrays[key] = x
            details[key] = {"frequency": f, "energy": float(np.linalg.norm(x) ** 2),
                            "slice_singular_values": spec.tolist(), "slice_ranks": ranks.tolist(),
                            "left_leverage": np.sum(left ** 2, axis=1).tolist(),
                            "right_leverage": np.sum(matrix ** 2, axis=0).tolist(),
                            "group_ranks": [item.shape[1] for item in bases],
                            "principal_angles_deg": angles_deg.tolist(),
                            "fixed_input_cross_group_abs_fraction": cross_fractions}
    return arrays, labels, details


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


class RingNetwork(nn.Module):
    """Shared sinusoidal embedding, mode-specific ReLU branch, and fixed bases."""

    def __init__(self, shape, hidden, rank, expansion, omega, bases):
        super().__init__()
        self.rank, self.width, self.omega = rank, rank * expansion, omega
        self.embedding = nn.Linear(1, hidden)
        nn.init.uniform_(self.embedding.weight, -np.sqrt(3), np.sqrt(3))
        self.branches = nn.ModuleList(nn.Linear(hidden, rank * self.width) for _ in shape)
        for branch in self.branches:
            nn.init.xavier_uniform_(branch.weight)
            nn.init.zeros_(branch.bias)
        for k, (length, basis) in enumerate(zip(shape, bases)):
            self.register_buffer(f"coords{k}", torch.linspace(-1, 1, length)[:, None])
            self.register_buffer(f"basis{k}", torch.as_tensor(basis, dtype=torch.float32))

    def forward(self):
        factors = []
        for k, branch in enumerate(self.branches):
            features = torch.sin(self.omega * self.embedding(getattr(self, f"coords{k}")))
            latent = torch.relu(branch(features)).reshape(-1, self.rank, self.width)
            factors.append(torch.einsum("nis,js->inj", latent, getattr(self, f"basis{k}")))
        return torch.einsum("aib,bjc,cka->ijk", *factors)


class SelfExpression(nn.Module):
    """DELTA objective ablation with identity forward and backward transforms."""

    def __init__(self, observed):
        super().__init__()
        _, n, k = observed.shape
        self.x = nn.Parameter(observed.clone())
        initial = 0.8 * torch.eye(n).expand(k, -1, -1) + 0.02 * torch.randn(k, n, n)
        self.z = nn.Parameter(initial.clone())

    def forward(self):
        return (self.x.permute(2, 0, 1) @ self.z).permute(1, 2, 0)

    def regularization(self, output, cfg):
        return (cfg["self_expression_weight"] * torch.linalg.svdvals(self.z).mean()
                + cfg["coefficient_weight"] * (self.x - output).square().mean())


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


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(model, truth, mask, labels, cfg, directory, method):
    directory.mkdir(parents=True, exist_ok=True)
    target = torch.as_tensor(truth, dtype=torch.float32)
    index = torch.as_tensor(mask)
    lr = cfg["self_expression_lr"] if method == "self_expression" else cfg["adam_lr"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    params = sum(p.numel() for p in model.parameters())
    rows, training_seconds = [], 0.0
    cross = labels[None, :] != labels[:, None]
    for step in range(cfg["steps"] + 1):
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = model()
        fidelity = (output[index] - target[index]).square().mean()
        regularization = (model.regularization(output, cfg) if method == "self_expression"
                          else fidelity.new_zeros(()))
        loss = fidelity + regularization
        loss.backward()
        training_seconds += perf_counter() - started
        if step % cfg["log_every"] == 0 or step == cfg["steps"]:
            gradient = torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())).item()
            pred = output.detach().numpy()
            scores = spectral_stats(pred, truth, mask, cfg["low_band_max"])
            if method == "self_expression":
                z = model.z.detach().numpy()
                magnitude = np.abs(z)
                crossing = float(magnitude[:, cross].sum() / max(magnitude.sum(), 1e-30))
            else:
                crossing = None
            row = {"step": step, "training_seconds": training_seconds, "loss": loss.item(),
                   "fidelity": fidelity.item(), "regularization": regularization.item(),
                   "gradient_norm": gradient, "cross_group_abs_fraction": crossing, **scores}
            if not np.isfinite(loss.item()) or not np.isfinite(gradient):
                raise RuntimeError(f"Non-finite run {directory} at iteration {step}")
            rows.append(row)
        if step != cfg["steps"]:
            started = perf_counter()
            optimizer.step()
            training_seconds += perf_counter() - started
    write_csv(directory / "trace.csv", rows)
    if method == "self_expression":
        np.savez_compressed(directory / "reconstruction.npz", prediction=pred, z=z)
    else:
        np.savez_compressed(directory / "reconstruction.npz", prediction=pred)
    first = next((row for row in rows if row["global_nrmse"] <= cfg["convergence_nrmse"]), None)
    return {**rows[-1], "trainable_params": params, "learning_rate": lr,
            "initial_rms": rows[0]["output_rms"], "initial_grad": rows[0]["gradient_norm"],
            "first_convergence_step": first["step"] if first else None,
            "first_convergence_seconds": first["training_seconds"] if first else None}
