"""对应 §7.1.1、§7.2。运行普通环与连续读出；加 --neural 研究原 RepTRFD 支路。两种支路设置各自对照相同起点下的切线核和训练轨迹。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "辅助代码"))

import argparse
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch.func import functional_call, jacrev

from common import HANDOFF, ROOT, save_json, save_rows, sha256

sys.path.insert(0, str(HANDOFF / "原论文代码/RepTRFD"))


def tr(*factors):
    return torch.einsum("iab,jbc,kca->ijk", *factors)


def sym(x):
    return (x + x.transpose(-1, -2)) / 2


def transpose_blocks(x):
    return x.transpose(0, 2)


def analytical_jacobian(factors, features):
    a, b, c = factors
    gradients = []
    for i, j, k in np.ndindex(len(a), len(b), len(c)):
        blocks = ((b[j] @ c[k]).T, (c[k] @ a[i]).T, (a[i] @ b[j]).T)
        gradients.append(torch.cat([torch.einsum("n,ab->nab", phi[t], matrix).reshape(-1)
                                     for phi, t, matrix in zip(features, (i,j,k), blocks)]))
    return torch.stack(gradients)


def gauges(rank, native, neural):
    result = {"identity": torch.eye(rank), "s2": 2*torch.eye(rank), "s_half": 0.5*torch.eye(rank)}
    if not native:
        result["orthogonal"] = torch.tensor([[0.,1.],[1.,0.]])
        result["diagonal"] = torch.diag(torch.tensor([2., 0.75]))
        if not neural:
            result["shear"] = torch.tensor([[1.,1.],[0.,1.]])
    return result


def synthetic_core_model(mode, seed, plan, past):
    size, rank = plan["shape"], plan["rank"]
    rng = torch.Generator().manual_seed(seed)
    n_features = 3
    if mode == "continuous":
        features = [torch.sin(torch.linspace(-1, 1, n)[:,None] * torch.arange(1,n_features+1) + 0.4)
                    for n in size]
    else:
        features = [torch.eye(n) for n in size]
    if mode == "ordinary_generic":
        initial = tuple(torch.from_numpy(past[f"s{seed}_discrete_TR_weights_{k}"].copy()) for k in range(3))
    else:
        a, c = (torch.randn(len(phi.T), rank, rank, generator=rng) * 0.45
                + 0.34 * torch.eye(rank) for phi in (features[0], features[2]))
        initial = (a, a.transpose(-1,-2).clone(), sym(c))

    def factors(*p):
        return tuple(torch.einsum("nf,fab->nab", phi, w) for phi, w in zip(features, p))

    def forward(*p):
        return tr(*factors(*p))

    def adjust(q):
        a,b,c = initial
        return a @ q, torch.linalg.solve(q,b), c.clone()

    def analytic(*p):
        return analytical_jacobian(factors(*p), features)

    return forward, adjust, analytic, dict(enumerate(initial)), factors


def neural_model(mode, seed, plan):
    from model import RepTRFD
    rank = plan["rank"]
    torch.manual_seed(seed)
    model = RepTRFD([rank]*3, 8, 2, 10, [2,2,2])
    coordinates = [torch.linspace(-1,1,n)[:,None] for n in plan["shape"]]
    with torch.no_grad():
        if mode == "official_structured":
            # Latents lie in two repeated coordinate blocks; each block commutes with
            # positive channel scalings and supports exact output-coordinate transposition.
            for branch in model.branches:
                branch.basis.copy_(torch.eye(rank).repeat(2,1) / np.sqrt(2))
            a,b,c = [branch.network for branch in model.branches]
            b[0].load_state_dict(a[0].state_dict())
            for item in ("weight", "bias"):
                va, vb, vc = [getattr(net[-2],item) for net in (a,b,c)]
                to_blocks = (rank,2,rank) + va.shape[1:]
                vb.copy_(transpose_blocks(va.reshape(to_blocks)).reshape_as(vb))
                vc.copy_(((vc.reshape(to_blocks) + transpose_blocks(vc.reshape(to_blocks))) / 2).reshape_as(vc))
    names, variables = zip(*model.named_parameters())
    initial = tuple(v.detach().clone() for v in variables)

    def forward(*p):
        return functional_call(model, dict(zip(names,p)), (coordinates,))

    def adjust(q):
        p = deepcopy(initial)
        inv = torch.linalg.inv(q)
        for k in (0,1):
            for name in ("weight","bias"):
                index = names.index(f"branches.{k}.network.2.{name}")
                original = p[index]
                block = original.reshape(rank, 2, rank, -1)
                if k == 0:
                    changed = torch.einsum("aebh,bc->aech", block, q)
                else:
                    changed = torch.einsum("ab,bech->aech", inv, block)
                original.copy_(changed.reshape_as(original))
        return p

    def factors(*p):
        params = dict(zip(names, p))
        shared = functional_call(model.shared_net,
                                 {k.removeprefix("shared_net."): v for k,v in params.items()
                                  if k.startswith("shared_net.")}, (torch.cat(coordinates,0),))
        feats = torch.split(shared, [len(x) for x in coordinates])
        items = []
        for k, (branch, feat) in enumerate(zip(model.branches, feats)):
            prefix = f"branches.{k}."
            output = functional_call(branch, {key.removeprefix(prefix): v for key,v in params.items()
                                               if key.startswith(prefix)}, (feat,))
            items.append(output.permute(1,0,2))
        return items

    return forward, adjust, None, model.state_dict(), factors


def norm(x):
    return float(torch.linalg.vector_norm(x))


def relative(a, b):
    return norm(a-b) / max(norm(b), 1e-30)


def diag(forward, parameters, target, observed, fd_eps, analytic):
    shape = target.shape
    output = forward(*parameters)
    error = output - target
    jac = jacrev(forward, argnums=tuple(range(len(parameters))))(*parameters)
    jac = torch.cat([item.reshape(target.numel(),-1) for item in jac], dim=1)
    analytical_error = None
    if analytic is not None:
        expected = analytic(*parameters)
        torch.testing.assert_close(jac, expected, atol=1e-12, rtol=1e-10)
        analytical_error = float((jac-expected).abs().max())
    o = observed.flatten()
    jo, jm = jac[o], jac[~o]
    koo, kmo = jo @ jo.T, jm @ jo.T
    velocity = -jac @ (jo.T @ error[observed])
    params = tuple(p.detach().clone().requires_grad_() for p in parameters)
    loss = 0.5 * (forward(*params) - target)[observed].square().sum()
    grad = torch.autograd.grad(loss, params)
    diff = (forward(*(p - fd_eps*g for p,g in zip(parameters,grad))) -
            forward(*(p + fd_eps*g for p,g in zip(parameters,grad)))) / (2*fd_eps)
    torch.testing.assert_close(velocity.reshape(shape), diff, atol=1e-9, rtol=1e-5)
    return {"output": output, "jacobian": jac, "koo": koo, "kmo": kmo,
            "velocity": velocity.reshape(shape), "loss": loss.item(),
            "initial_missing_half_sse_derivative": float(error[~observed] @ velocity[~o]),
            "finite_diff_max_abs_error": float((diff.flatten()-velocity).abs().max()),
            "analytical_max_abs_error": analytical_error,
            "max_eig_koo_div_num_obs": float(torch.linalg.eigvalsh(koo)[-1]/o.sum())}


def train(forward, start, target, observed, lr, method, plan):
    params = tuple(p.detach().clone().requires_grad_() for p in start)
    optimizer = (torch.optim.SGD(params, lr=lr) if method == "GD" else torch.optim.Adam(params, lr=lr))
    steps = plan["steps"]
    trace, hit = [], {}
    for step in range(steps+1):
        estimate = forward(*params)
        residual = estimate - target
        obs_mse = residual[observed].square().mean()
        row = {"step": step, "observed_rmse": float(obs_mse.detach().sqrt()),
               "missing_rmse": float(residual[~observed].detach().square().mean().sqrt())}
        if step == 0:
            thresholds = [row["observed_rmse"]*fraction for fraction in plan["matched_fractions"]]
        trace.append(row)
        for i, threshold in enumerate(thresholds):
            if i not in hit and row["observed_rmse"] <= threshold:
                hit[i] = row
        if step != steps:
            optimizer.zero_grad()
            (0.5*obs_mse).backward()
            optimizer.step()
    matches = [{"fraction": fraction, "target": thresholds[i], "reached": i in hit,
                **{k: hit.get(i, {}).get(k) for k in ("step","observed_rmse","missing_rmse")}}
               for i,fraction in enumerate(plan["matched_fractions"])]
    return trace, matches, estimate.detach().numpy()


def strict_data(output, seed):
    n1,n2,n3 = output.shape
    i,j,k = torch.meshgrid(torch.arange(n1),torch.arange(n2),torch.arange(n3),indexing="ij")
    observed = i == j
    generator = torch.Generator().manual_seed(seed+761)
    observed_error = 0.15 + 0.10*torch.rand(output.shape, generator=generator)
    missing_error = 0.18*torch.sign(j-i)*(1+k/(3*n3))
    return output - torch.where(observed,observed_error,missing_error), observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    plan = {'seeds': [116, 117, 118],
     'shape': [4, 4, 3],
     'rank': 2,
     'steps': 900,
     'smoke_steps': 10,
     'gd_lr_cap': 0.25,
     'gd_initial_tangent_step_cap': 0.2,
     'adam_lr': 0.01,
     'matched_fractions': [0.5, 0.2, 0.1],
     'scale_pair': [2.0, 0.5],
     'relative_output_tolerance': 1e-12,
     'relative_complete_observed_kernel_tolerance': 1e-11,
     'cross_kernel_minimum_relative_difference': 1e-06,
     'rate_sign_tolerance': 1e-11,
     'finite_difference_step': 1e-06,
     'strict_mask': 'i=j for all third-mode indices',
     'strict_missing_residual': 'fixed antisymmetric witness sign(j-i), increasing with the third '
                                'index'}
    if args.smoke:
        plan["steps"] = plan["smoke_steps"]
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    out = ROOT/"复跑结果"/("第7章/等价环短跑" if args.smoke else "第7章/等价环") / ("神经支路" if args.neural else "有限步")
    out.mkdir(parents=True, exist_ok=True)
    previous = HANDOFF/"数据/矩阵与张量环的通用输入.npz"
    past = np.load(previous)
    save_json(out/"config.json", {**plan, "torch": torch.__version__,
                                 "original_generic_inputs_sha256": sha256(previous),
                                 "official_model_sha256": sha256(HANDOFF/"原论文代码/RepTRFD/model.py") if args.neural else None})
    initial_results, tests, curves, matches = [], [], [], []
    modes = ("official_structured", "official_native") if args.neural else ("ordinary", "continuous", "ordinary_generic")
    for seed in plan["seeds"][:1] if args.smoke else plan["seeds"]:
        started = perf_counter()
        for mode in modes:
            is_neural = mode.startswith("official")
            is_native = mode == "official_native"
            source = neural_model(mode,seed,plan) if is_neural else synthetic_core_model(mode,seed,plan,past)
            forward, adjust, analytic, starting, factors = source
            variants = gauges(plan["rank"],is_native,is_neural)
            canonical = adjust(variants["identity"])
            base_output = forward(*canonical)
            shape = base_output.shape
            if mode in ("ordinary_generic","official_native"):
                target = torch.from_numpy(past[f"s{seed}_target"].copy())
                observed = torch.from_numpy(past[f"s{seed}_mask"].copy())
            else:
                target, observed = strict_data(base_output,seed)
            effective_cores = factors(*canonical)
            ranks = [int(torch.linalg.matrix_rank(item.reshape(item.shape[0],-1))) for item in effective_cores]
            assert min(ranks) >= 2
            unfolding_ranks = [int(torch.linalg.matrix_rank(base_output.movedim(k,0).reshape(n,-1)))
                               for k,n in enumerate(shape)]
            arrays = {f"initial_{key}": value.detach().numpy() for key,value in starting.items()}
            arrays.update({"mask": observed.numpy(), "target": target.numpy()})
            cases, variant_parameters = {}, {}
            for name,q in variants.items():
                params = adjust(q)
                info = diag(forward,params,target,observed,plan["finite_difference_step"],analytic)
                output_error = relative(info["output"],base_output)
                assert output_error <= plan["relative_output_tolerance"]
                initial_results.append({"seed": seed, "model": mode, "gauge": name,
                                        "parameters": sum(p.numel() for p in params),
                                        "output_relative_error": output_error, "half_obs_sse": info["loss"],
                                        "relative_koo_vs_identity": relative(info["koo"],
                                            info["koo"] if name == "identity" else cases["identity"]["koo"]),
                                        "relative_kmo_vs_identity": relative(info["kmo"],
                                            info["kmo"] if name == "identity" else cases["identity"]["kmo"]),
                                        **{key: info[key] for key in ("initial_missing_half_sse_derivative",
                                            "finite_diff_max_abs_error","analytical_max_abs_error")}})
                for key in ("output","jacobian","koo","kmo","velocity"):
                    arrays[f"{name}_{key}"] = info[key].numpy()
                cases[name], variant_parameters[name] = info, params
            left,right = cases["s2"],cases["s_half"]
            rel_koo, rel_kmo = (relative(left[key],right[key]) for key in ("koo","kmo"))
            l_rate,r_rate = (result["initial_missing_half_sse_derivative"] for result in (left,right))
            threshold = plan["rate_sign_tolerance"]
            opposite = l_rate*r_rate < 0 and min(abs(l_rate),abs(r_rate)) > threshold
            strict = rel_koo <= plan["relative_complete_observed_kernel_tolerance"] and (
                rel_kmo >= plan["cross_kernel_minimum_relative_difference"]) and opposite
            tests.append({"seed": seed, "model": mode, "pair": "s2 vs s_half", "mask_observations": int(observed.sum()),
                          "factor_coordinate_ranks": "/".join(map(str,ranks)),
                          "output_unfolding_ranks": "/".join(map(str,unfolding_ranks)),
                          "relative_full_output": relative(left["output"],right["output"]),
                          "relative_complete_koo": rel_koo, "relative_complete_kmo": rel_kmo,
                          "rate_s2": l_rate, "rate_s_half": r_rate, "opposite_rates": opposite,
                          "strict_reversal": strict})
            if mode in ("ordinary","continuous","official_structured"):
                assert strict, tests[-1]
            max_eig = max(info["max_eig_koo_div_num_obs"] for info in cases.values())
            for name,params in variant_parameters.items():
                for opt,lr in (("GD", min(plan["gd_lr_cap"],plan["gd_initial_tangent_step_cap"]/max_eig)),
                               ("Adam", plan["adam_lr"])):
                    trace, hits, predicted = train(forward,params,target,observed,lr,opt,plan)
                    base = {"seed": seed, "model": mode, "gauge": name, "optimizer": opt, "lr": lr}
                    curves.extend({**base, **row} for row in trace)
                    matches.extend({**base, **row} for row in hits)
                    arrays[f"{name}_{opt}_final_output"] = predicted
            np.savez_compressed(out/f"{seed}_{mode}.npz",**arrays)
        print(f"等价张量环 seed {seed} done in {perf_counter()-started:.2f}s",flush=True)
        for filename, rows in (("initial",initial_results),("pairs",tests),("curves",curves),("matched",matches)):
            save_rows(out/(filename+".csv"),rows)


if __name__ == "__main__":
    main()
