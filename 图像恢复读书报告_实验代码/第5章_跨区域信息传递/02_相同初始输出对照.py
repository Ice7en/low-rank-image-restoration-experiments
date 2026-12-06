"""对应 §5.1.2。从相同预测出发，按互逆比例缩放基主方向与末层参数，分别沿相同掩码比较两区 RMSE。采用原 ReLU 配对实现。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "辅助代码"))

import argparse
from time import perf_counter

import numpy as np
import torch
from torch.func import functional_call, jacrev

from common import HANDOFF, ROOT, save_json, save_rows
from _matched_basis import norm, train

from controlled import RingNetwork


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan = {'seeds': [116, 271, 593],
     'target': 'high_independent',
     'width': 32,
     'rank': 3,
     'expansion': 3,
     'omega': 25,
     'families': ['xavier', 'latent_permutation', 'emphasize_leading', 'deemphasize_leading'],
     'relative_initial_tolerance': 1e-12,
     'gd_lr_cap': 0.25,
     'gd_initial_tangent_step_cap': 0.15,
     'adam_lr': 0.004,
     'steps': 500,
     'smoke_steps': 8,
     'log_every': 5,
     'frequency_cutoff': 4,
     'matched_fraction': [0.75, 0.5, 0.25],
     'raw_positive_scales': [0.5, 2.0]}
    if args.smoke:
        plan["steps"] = plan["smoke_steps"]
    out = ROOT / "复跑结果" / ("第5章/初值匹配ReLU短跑" if args.smoke else "第5章/初值匹配ReLU")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    prior = HANDOFF / "数据/连续环对照"
    data = np.load(prior/"data.npz")
    bases = np.load(prior/"bases.npz")
    truth = torch.from_numpy(data[plan["target"]].copy())
    rank, expansion = plan["rank"], plan["expansion"]
    width = rank * expansion
    save_json(out/"config.json",{**plan,"torch":torch.__version__,"frozen_basis_intervention":
                                 "B'=B D; every latent affine row and bias is divided by the positive D"})
    rows, finals, matches, curves = [], [], [], []
    for seed in (plan["seeds"][:1] if args.smoke else plan["seeds"]):
        started = perf_counter()
        torch.manual_seed(seed)
        mask = torch.from_numpy(data[f"mask_{seed}_partial"].copy())
        originals = [torch.from_numpy(bases[f"{seed}_xavier_{k}"].astype(np.float32)).double() for k in range(3)]
        model = RingNetwork(truth.shape,plan["width"],rank,expansion,plan["omega"],originals)
        base = {name: val.detach().clone() for name,val in model.named_parameters()}
        names = list(base)
        lengths = [p.numel() for p in base.values()]
        original_buffers = {name: value.detach().clone() for name,value in model.named_buffers()}
        eval_coordinates = {f"coords{k}": torch.linspace(-0.94,.88,n+1)[:,None] for k,n in enumerate(truth.shape)}
        cases, arrays = {}, {"mask":mask.numpy(), "truth":truth.numpy()}
        for family in plan["families"]:
            state = {name:value.clone() for name,value in base.items()}
            buffers = dict(original_buffers)
            spectrum = []
            for k,initial in enumerate(originals):
                w_key, b_key = (f"branches.{k}.{key}" for key in ("weight","bias"))
                w = base[w_key].reshape(rank,width,-1)
                b = base[b_key].reshape(rank,width)
                perm = torch.arange(width-1,-1,-1) if family=="latent_permutation" else torch.arange(width)
                factors = torch.ones(width)
                if family in ("emphasize_leading","deemphasize_leading"):
                    left = torch.linalg.svd(initial,full_matrices=False)[0][:,0]
                    order = torch.argsort(torch.abs(left @ initial))
                    values = torch.exp(torch.linspace(*(np.log(plan["raw_positive_scales"])),width))
                    if family=="deemphasize_leading":
                        values = values.flip(0)
                    factors[order] = values
                    factors *= torch.linalg.vector_norm(initial)/torch.linalg.vector_norm(initial*factors)
                changed = (initial*factors)[:,perm]
                buffers[f"basis{k}"] = changed
                state[w_key] = (w[:,perm]/factors[perm][None,:,None]).reshape_as(base[w_key])
                state[b_key] = (b[:,perm]/factors[perm][None,:]).reshape_as(base[b_key])
                spectrum.extend(torch.linalg.svdvals(changed).tolist())
                arrays[f"{family}_basis{k}"] = changed.numpy()

            def forward(vector, fixed=buffers, grid=None):
                parameters = {name: val.reshape_as(base[name])
                              for name,val in zip(names,vector.split(lengths))}
                used = fixed if grid is None else {**fixed, **grid}
                return functional_call(model,(parameters,used),())

            p = torch.cat([state[name].reshape(-1) for name in names])
            output = forward(p)
            alternate = forward(p,grid=eval_coordinates)
            if family=="xavier":
                common_output, common_alternate = output,alternate
            rel = norm((output-common_output).numpy())/norm(common_output.numpy())
            offgrid = norm((alternate-common_alternate).numpy())/norm(common_alternate.numpy())
            assert max(rel,offgrid) < plan["relative_initial_tolerance"]
            jac = jacrev(lambda z:forward(z).reshape(-1),chunk_size=32)(p)
            jo,jm = jac[mask.flatten()],jac[~mask.flatten()]
            koo,kmo = jo@jo.T,jm@jo.T
            if family=="xavier":
                ref_koo,ref_kmo = koo,kmo
            e_o = (output-truth)[mask]
            grad = jo.T@e_o/e_o.numel()
            velocity = -(jac@grad)
            # Match a small output displacement even when the unnormalized
            # initialized ReLU network has very large gradients.
            epsilon = 1e-6 / max(1., float(grad.norm()))
            finite_difference = (forward(p-epsilon*grad)-forward(p+epsilon*grad))/(2*epsilon)
            torch.testing.assert_close(velocity,finite_difference.flatten(),atol=3e-6,rtol=3e-5)
            tangent = float(torch.linalg.eigvalsh(koo)[-1]/e_o.numel())
            orig = {"seed":seed,"historical":True,"basis":family,"initial_relative_error":rel,
                    "offgrid_relative_error":offgrid,"initial_observed_half_mse":float(0.5*e_o.square().mean()),
                    "trainable_parameters":p.numel(),
                    "gradient_l2":float(grad.norm()),"output_velocity_l2":float(velocity.norm()),
                    "max_initial_tangent_eigenvalue_div_no":tangent,
                    "koo_relative_difference":norm((koo-ref_koo).numpy())/norm(ref_koo.numpy()),
                    "kmo_relative_difference":norm((kmo-ref_kmo).numpy())/norm(ref_kmo.numpy()),
                    "finite_difference_step":epsilon,
                    "finite_difference_max_abs_error":float((velocity-finite_difference.flatten()).abs().max()),
                    **{f"sv_{i}":s for i,s in enumerate(spectrum)}}
            rows.append(orig)
            for key,val in (("p",p),("gradient",grad),("velocity",velocity),("koo",koo),("kmo",kmo)):
                arrays[f"{family}_{key}"] = val.numpy()
            cases[family] = (forward,p,tangent)
        gd_lr = min(plan["gd_lr_cap"],plan["gd_initial_tangent_step_cap"]/max(v[2] for v in cases.values()))
        for family,(forward,p,_) in cases.items():
            for method,lr in (("GD",gd_lr),("Adam",plan["adam_lr"])):
                trace, hits, end, (prediction, elapsed) = train(forward,p,truth,mask,lr,method,plan)
                prefix = {"seed":seed,"historical":True,"basis":family,"optimizer":method,"lr":lr}
                finals.append({**prefix,**trace[-1],"elapsed_s":elapsed})
                matches.extend({**prefix,**hit} for hit in hits)
                curves.extend({**prefix,**row} for row in trace)
                arrays[f"{family}_{method}_prediction"] = prediction
                arrays[f"{family}_{method}_parameter"] = end
        np.savez_compressed(out/f"seed_{seed}.npz",**arrays)
        print(f"匹配初值 ReLU seed {seed}: {perf_counter()-started:.2f}s",flush=True)
    for name,table in (("initial",rows),("final",finals),("matched",matches),("curves",curves)):
        save_rows(out/f"{name}.csv",table)


if __name__ == "__main__":
    main()
