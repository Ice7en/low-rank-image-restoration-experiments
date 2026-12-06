"""对应 §7.3 和附录 B 的筛选代码。用留出观测选参数化，重启训练并与固定参数化的相同步数、相同更新预算对照。保留全部十个种子。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "辅助代码"))

import argparse

import numpy as np
import torch

from common import ROOT, save_json, save_rows
def tr(a, b, c):
    return torch.einsum("iab,jbc,kca->ijk", a, b, c)


def fit(start, positions, observed_values, steps, lr):
    params = [p.detach().clone().requires_grad_() for p in start]
    optimizer = torch.optim.Adam(params,lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        predictions = tr(*params).reshape(-1)[positions]
        (0.5*(predictions-observed_values).square().mean()).backward()
        optimizer.step()
    return tr(*params).detach().reshape(-1)


def rmse_at(prediction, positions, values):
    return float((prediction[positions]-values).square().mean().sqrt())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    plan = {'seeds': [7, 19, 41, 73, 101, 131, 157, 193, 223, 269],
     'shape': [8, 8, 4],
     'rank': 2,
     'observed_fraction': 0.45,
     'pseudo_missing_fraction_of_observed': 0.25,
     'gauges': {'identity': [[1, 0], [0, 1]],
                'double': [[2, 0], [0, 2]],
                'half': [[0.5, 0], [0, 0.5]],
                'asymmetric': [[1.6, 0], [0, 0.65]],
                'shear': [[1, 0.8], [0, 1]],
                'permute': [[0, 1], [1, 0]]},
     'optimizer': 'Adam',
     'lr': 0.01,
     'candidate_steps': 60,
     'final_steps': 500,
     'smoke_steps': 4,
     'selection': 'one validation split inside O, two selection rules scored on the same short '
                  'runs; restart the selected parameterization from the equivalent initial state '
                  'on all O'}
    if args.smoke:
        plan["candidate_steps"] = plan["final_steps"] = plan["smoke_steps"]
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    out = ROOT/"复跑结果"/("第7章/伪缺失筛选短跑" if args.smoke else "第7章/伪缺失筛选")
    out.mkdir(parents=True, exist_ok=True)
    gauges = {name:torch.tensor(q,dtype=torch.float64) for name,q in plan["gauges"].items()}
    budget = len(gauges)*plan["candidate_steps"]+plan["final_steps"]
    save_json(out/"config.json",{**plan,"optimizer_updates_with_search":budget,"torch":torch.__version__})
    candidates, results = [], []
    for seed in plan["seeds"][:1] if args.smoke else plan["seeds"]:
        rng = torch.Generator().manual_seed(seed)
        shape = plan["shape"]
        r = plan["rank"]
        start = tuple(0.25*torch.randn(n,r,r,generator=rng) for n in shape)
        target = tr(*(0.55*torch.randn(n,r,r,generator=rng) for n in shape)).reshape(-1)
        order = torch.randperm(target.numel(),generator=rng)
        n_observed = round(plan["observed_fraction"]*len(order))
        n_pseudo = round(plan["pseudo_missing_fraction_of_observed"]*n_observed)
        obs, miss = order[:n_observed],order[n_observed:]
        valid, train = obs[:n_pseudo],obs[n_pseudo:]
        assert not torch.isin(miss,obs).any() and len(train)+len(valid)==len(obs)
        params = {name:(start[0]@q,torch.linalg.solve(q,start[1]),start[2])
                  for name,q in gauges.items()}
        initial = tr(*start)
        for init in params.values():
            torch.testing.assert_close(tr(*init),initial,rtol=1e-12,atol=1e-12)
        predetermined_random = list(gauges)[torch.randint(len(gauges),(1,),generator=rng).item()]
        scores = {}
        for name,p in params.items():
            output = fit(p,train,target[train],plan["candidate_steps"],plan["lr"])
            scores[name] = {"pseudo_rmse":rmse_at(output,valid,target[valid]),
                            "training_rmse":rmse_at(output,train,target[train])}
            candidates.append({"seed":seed,"candidate":name,**scores[name]})
        choose_pseudo = min(scores,key=lambda name:scores[name]["pseudo_rmse"])
        choose_observed = min(scores,key=lambda name:scores[name]["training_rmse"])
        choices = {"fixed":("identity",plan["final_steps"],0),
                   "random":(predetermined_random,plan["final_steps"],0),
                   "pseudo":(choose_pseudo,plan["final_steps"],budget-plan["final_steps"]),
                   "observed":(choose_observed,plan["final_steps"],budget-plan["final_steps"]),
                   "fixed_equal_compute":("identity",budget,0),
                   "random_equal_compute":(predetermined_random,budget,0)}
        arrays = {"truth":target.reshape(shape).numpy(),"initial":initial.numpy(),
                  "all_observed_flat_indices":obs.numpy(),"training_flat_indices":train.numpy(),
                  "pseudo_flat_indices":valid.numpy(),"real_missing_flat_indices":miss.numpy()}
        modeled = {}
        for strategy,(gauge,steps,search) in choices.items():
            cache_key = (gauge,steps)
            if cache_key not in modeled:
                modeled[cache_key] = fit(params[gauge],obs,target[obs],steps,plan["lr"])
            prediction = modeled[cache_key]
            results.append({"seed":seed,"strategy":strategy,"selected_gauge":gauge,"full_obs_training_steps":steps,
                            "candidate_steps_total":search,"total_optimizer_updates":steps+search,
                            "obs_rmse":rmse_at(prediction,obs,target[obs]),
                            "true_missing_rmse":rmse_at(prediction,miss,target[miss])})
            arrays[strategy] = prediction.reshape(shape).numpy()
        np.savez_compressed(out/f"seed_{seed}.npz",**arrays)
        print("伪缺失筛选", seed, choices, flush=True)
    save_rows(out/"candidate_scores.csv",candidates)
    save_rows(out/"results.csv",results)


if __name__=="__main__":
    main()
