"""定稿附录 B.1–B.8 的原始摘录。各函数的实验入口见实验说明。"""
import numpy as np
import torch
from torch.func import functional_call


# delta
def delta_step_terms(x, encode, decode, z, step, y, mask, lam, gamma):
    a = encode(x)
    h = torch.bmm(a.movedim(2, 0), z.movedim(2, 0)).movedim(0, 2)
    prediction = decode(h)
    penalty = torch.linalg.matrix_norm(z[:, :, step % z.shape[2]], ord="nuc")
    feature_error = torch.linalg.vector_norm(a - h)
    observed_error = torch.linalg.vector_norm((prediction - y) * mask)
    return prediction, lam * penalty + gamma * feature_error + observed_error
# /delta


# readout
def reptrfd_readout(latent, frozen_bases):
    a, b, c = [factor @ basis for factor, basis in zip(latent, frozen_bases)]
    return torch.einsum("aib,bjc,cka->ijk", a, b, c)
# /readout


# geometry
def equal_spectrum(frequency):
    phase = 2 * np.pi * frequency * np.arange(32) / 32
    u = np.stack((np.cos(phase), np.sin(phase)), axis=1) / 4
    groups = np.repeat([0, 1], 4)
    angles = np.tile(np.arange(4) * np.pi / 4, 2)
    separate = np.eye(2)[:, groups] / 2
    shared = np.stack((np.cos(angles), np.sin(angles))) / 2
    spectrum = np.array([1.0, 0.65, 0.8])
    spectrum /= np.linalg.norm(spectrum)
    return tuple(np.einsum("ia,aj,k->ijk", u, v, spectrum)
                 for v in (separate, shared))
# /geometry


# kernel
def masked_tangent(forward, params, target, observed):
    def predict(*p):
        return forward(*p).flatten()

    residual = predict(*params).detach() - target.flatten()
    blocks = torch.autograd.functional.jacobian(predict, params, vectorize=True)
    jac = torch.cat([part.reshape(residual.numel(), -1) for part in blocks], dim=1)
    jo, jm = jac[observed], jac[~observed]
    koo, kmo = jo @ jo.T, jm @ jo.T
    velocity = -(kmo @ residual[observed])
    return koo, kmo, velocity, residual[~observed] @ velocity
# /kernel


# matrix
def matrix_pair(base, transforms, target, observed):
    def forward(u, v):
        return u @ v.T

    return [masked_tangent(forward, (base @ q, base @ torch.linalg.inv(q).T),
                           target, observed) for q in transforms]
# /matrix


# ring
def ring(a, b, c):
    return torch.einsum("iab,jbc,kca->ijk", a, b, c)


def equivalent_ring(cores, q):
    a, b, c = cores
    return a @ q, torch.linalg.solve(q, b), c
# /ring


# neural
def neural_pair(model, coordinates, target, observed):
    names, initial = zip(*model.named_parameters())

    def forward(*params):
        return functional_call(model, dict(zip(names, params)), (coordinates,))

    def scaled(s):
        prefixes = ("branches.0.network.2.", "branches.1.network.2.")
        return tuple(p * (s if n.startswith(prefixes[0]) else
                          1 / s if n.startswith(prefixes[1]) else 1)
                     for n, p in zip(names, initial))

    pair = scaled(2.0), scaled(0.5)
    torch.testing.assert_close(forward(*pair[0]), forward(*pair[1]),
                               atol=1e-12, rtol=1e-12)
    return tuple(masked_tangent(forward, p, target, observed) for p in pair)
# /neural


# selection
def fit_ring(start, target, positions, steps, lr):
    params = [p.detach().clone().requires_grad_() for p in start]
    optimizer = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        residual = ring(*params).flatten()[positions] - target[positions]
        (0.5 * residual.square().mean()).backward()
        optimizer.step()
    return ring(*params).detach().flatten()


def pseudo_select(candidates, target, train, valid, observed, lr=0.01):
    def validation_error(start):
        short = fit_ring(start, target, train, 60, lr)
        return (short[valid] - target[valid]).square().mean()

    choice = min(candidates, key=lambda name: validation_error(candidates[name]))
    return choice, fit_ring(candidates[choice], target, observed, 500, lr)
# /selection
