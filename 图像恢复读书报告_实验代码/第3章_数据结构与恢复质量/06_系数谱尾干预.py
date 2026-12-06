"""对应 §3.2。冻结末步模型和输入，移除每片最弱的 16 个系数奇异方向，经 AZ 与回映射比较输出。另保留原实现的强方向和随机对照。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "辅助代码"))

import argparse
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, sobel

from common import ROOT, rmse, save_json, save_rows
from importlib import import_module

full_image = import_module("05_Balloons整图训练")
delta_inputs, metrics = full_image.delta_inputs, full_image.metrics
import demo_TC as demo


def relative_square(x, reference):
    return float(x.double().square().sum()/reference)


def spatial_laplacian(x):
    return (gaussian_filter(x, (1,1,0), order=(2,0,0)) +
            gaussian_filter(x, (1,1,0), order=(0,2,0)))


def indices(arm, shape, number, seed):
    slices, width = shape
    if arm == "strong":
        idx = np.broadcast_to(np.arange(number), (slices, number))
    elif arm == "weak":
        idx = np.broadcast_to(np.arange(width-number,width), (slices, number))
    else:
        rng = np.random.default_rng(seed)
        idx = np.stack([np.sort(rng.choice(width,number,replace=False)) for _ in range(slices)])
    return idx.copy()


def perturbation(u, s, vh, idx, alpha, shape):
    correction = torch.zeros(shape, dtype=torch.float64)
    for i, selected in enumerate(idx):
        correction[:,:,i] = (u[i][:,selected]*(s[i,selected]*alpha)) @ vh[i][selected]
    return correction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan = {'checkpoint': 'Balloons整图.pt',
     'target_object': 'DELTA express / coefficients, per transformed-band matrix',
     'directions_per_slice': 16,
     'random_seeds': [116, 271, 593],
     'protocols': ['equal_count', 'equal_coefficient_energy'],
     'display_bands_rgb_one_based': [25, 15, 6],
     'device': 'cuda:0',
     'cpu_svd_threads': 4,
     'smoke_slices': 2,
     'strength': 'weakest of each matrix includes numerical tail; equal-energy attenuates the same '
                 'selected directions',
     'checkpoint_policy': '整图训练的末步检查点'}
    out = ROOT/"复跑结果"/("第3章/谱尾干预短跑" if args.smoke else "第3章/谱尾干预")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(plan["cpu_svd_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cpu" if args.smoke else plan["device"])
    started = perf_counter()
    checkpoint = ROOT/"复跑结果/检查点"/("Balloons整图短跑.pt" if args.smoke else plan["checkpoint"])
    state = torch.load(checkpoint,map_location="cpu")
    done = state["step"]
    group = state["optimizer"]["param_groups"][0]
    adam = state["optimizer"]["state"]
    assert int(adam[group["params"][0]]["step"]) == done  # first parameter is express
    assert int(adam[group["params"][-1]]["step"]) == done  # last parameter is the trainable input
    assert state["scheduler"]["last_epoch"] == done
    restore_audit = {"adam_states":len(adam),"adam_lr":group["lr"],"step_lr_epoch":done,
                     "has_cpu_rng":bool(state["cpu_rng"].numel()),"has_cuda_rng":bool(state["cuda_rng"].numel())}
    initial_fingerprint = state["fingerprints"]
    model_a, model_b = [{key[2:]: val for key,val in state["model"].items()
                        if key.startswith(prefix)} for prefix in ("f.","g.")]
    coeff = state["model"]["express"]
    input_tensor = state["input"]
    del state
    _, gt, mask, _ = delta_inputs()
    bands = gt.shape[-1]
    f = demo.ForwardTransform(demo.MULTIHEADNUM,demo.ENCODER_NUM,bands,demo.EXPAND*bands).to(device)
    g = demo.BackwardTransform(demo.MULTIHEADNUM,demo.ENCODER_NUM,bands,demo.EXPAND*bands).to(device)
    f.load_state_dict(model_a,strict=True)
    g.load_state_dict(model_b,strict=True)
    for module in (f,g):
        module.eval().requires_grad_(False)
    # 固定编码器和回映射，只从每个系数矩阵减去选中的奇异方向。
    original = coeff.double()
    with torch.no_grad():
        features = f(input_tensor.to(device))
        mid = demo.prod(features,coeff.to(device))
        baseline = g(mid).cpu().numpy()
    original_mid_energy = mid.double().square().sum()
    del mid
    indices_used = coeff.shape[2] if not args.smoke else plan["smoke_slices"]
    u,s,vh = torch.linalg.svd(original.permute(2,0,1)[:indices_used].contiguous(),full_matrices=False)
    original_energy = float(s.square().sum()) if not args.smoke else float(original.square().sum())
    print(f"Balloons checkpoint step {done}; decomposed {indices_used} slices in {perf_counter()-started:.1f}s",flush=True)
    arms = [("strong",0),("weak",0)] + [("random",seed) for seed in plan["random_seeds"]]
    selections = {(name,seed): indices(name,s.shape,plan["directions_per_slice"],seed) for name,seed in arms}
    energies = {(name,seed): float(np.square(np.take_along_axis(s.numpy(),selected,axis=1)).sum())
                for (name,seed),selected in selections.items()}
    equivalent_energy = min(energies.values())
    assert baseline.shape == gt.shape and np.isfinite(baseline).all() and equivalent_energy > 0
    gradient = np.hypot(sobel(gt.mean(2),axis=0),sobel(gt.mean(2),axis=1))
    central = np.zeros(gradient.shape,dtype=bool)
    central[24:-24,24:-24] = True
    tube_missing = (~mask).all(axis=2)
    candidates = np.where(central & tube_missing,gradient,-1)
    texture_pixel = np.unravel_index(np.argmax(candidates),gradient.shape)
    smooth_candidates = np.where(central & tube_missing,-gradient,-np.inf)
    smooth_pixel = np.unravel_index(np.argmax(smooth_candidates),gradient.shape)
    center_pixel = np.unravel_index(np.argmin(np.where(tube_missing,
        np.sum((np.indices(gradient.shape)-np.array(gradient.shape)[:,None,None]/2)**2,axis=0),np.inf)), gradient.shape)
    pixels = np.array([texture_pixel,center_pixel,smooth_pixel])
    y,x = texture_pixel
    roi = np.s_[y-16:y+16,x-16:x+16]
    truth_texture = spatial_laplacian(gt)
    results, removed = [], []
    summary = {}
    coefficient_metrics = {"removed_energy_nominal": 0., "removed_energy_realized": 0.,
                           "removed_coefficient_energy_fraction": 0., "transformed_energy_fraction": 0.}
    comparison = {"truth_spectra": gt[pixels[:,0],pixels[:,1]], "pixels": pixels,
                  "texture_roi_bounds_yxyx": np.array([y-16,x-16,y+16,x+16])}
    cases = [("none","none",0,1.)]
    for protocol in plan["protocols"]:
        for arm,seed in arms:
            alpha = 1. if protocol == "equal_count" else np.sqrt(equivalent_energy / energies[arm,seed])
            cases.append((protocol,arm,seed,float(alpha)))
    for protocol,arm,seed,alpha in cases:
        key = f"{protocol}_{arm}_{seed}"
        if protocol == "none":
            prediction = baseline
        else:
            selection = selections[arm,seed]
            correction = perturbation(u,s,vh,selection,alpha,original.shape)
            edited = (original-correction).float()
            realized = edited.double()-original
            actual = float(realized.square().sum())
            with torch.no_grad():
                delta_mid = demo.prod(features,realized.float().to(device))
                transformed_fraction = relative_square(delta_mid,original_mid_energy)
                del delta_mid
                prediction = g(demo.prod(features,edited.to(device))).cpu().numpy()
            coefficient_metrics = {"removed_energy_nominal": energies[arm,seed]*alpha**2,
                                   "removed_energy_realized": actual,
                                   "removed_coefficient_energy_fraction": actual/original_energy,
                                   "transformed_energy_fraction": transformed_fraction}
            for band in range(indices_used):
                removed.extend({"protocol": protocol, "arm": arm, "seed": seed,
                                "slice": band, "spectrum_index_descending_zero_based": int(idx),
                                "singular_value": float(s[band,idx]), "attenuation": alpha}
                               for idx in selection[band])
            del correction, edited, realized
        difference = prediction - baseline
        score = metrics(prediction,gt,mask)
        texture_error = spatial_laplacian(prediction)-truth_texture
        score.update({"delta_to_baseline_rmse": rmse(difference),
                      "texture_gaussian_laplacian_rmse": rmse(texture_error),
                      "local_texture_gaussian_laplacian_rmse":rmse(texture_error[roi]),
                      "local_texture_missing_rmse":rmse((prediction[roi]-gt[roi])[~mask[roi]])})
        row = {"protocol": protocol, "arm": arm, "seed": seed, "alpha": alpha,
               **coefficient_metrics, **score}
        results.append(row)
        comparison[key+"_spectra"] = prediction[pixels[:,0],pixels[:,1]]
        difference_map = np.sqrt((difference**2).mean(axis=-1))
        rgb = np.array(plan["display_bands_rgb_one_based"])-1
        summary[key+"_difference_map"] = difference_map
        summary[key+"_rgb"] = prediction[:,:,rgb]
        if not args.smoke:
            np.savez_compressed(out/f"{key}.npz", prediction=prediction)
        print(row,flush=True)
    np.savez_compressed(out/"visual_data.npz",truth_rgb=gt[:,:,rgb],**comparison,**summary)
    np.savez_compressed(out/"singular_values.npz",values=s.numpy())
    save_rows(out/"removed_directions.csv",removed)
    save_rows(out/"metrics.csv",results)
    save_json(out/"config.json",{**plan, "checkpoint_step": done, "formally_evaluated_slices": indices_used,
                                "smoke": args.smoke, "actual_device": str(device), "checkpoint_source_hashes": initial_fingerprint,
                                "restore_audit":restore_audit,
                                "equivalent_energy": equivalent_energy,
                                "elapsed_s": perf_counter()-started,"torch":torch.__version__})


if __name__ == "__main__":
    main()
