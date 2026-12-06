"""对应 §6.1–§6.3、图 6.1。整理自原矩阵反例代码，采用双精度和行优先向量化。"""
import numpy as np
import torch


def diagnostics(forward, parameters, target, observed, step):
    output = forward(*parameters).flatten()
    residual = output.detach() - target.flatten()
    jacobian = torch.autograd.functional.jacobian(
        lambda *p: forward(*p).flatten(), parameters, vectorize=True
    )
    jacobian = torch.cat([part.reshape(output.numel(), -1) for part in jacobian], dim=1)
    # 式 (5.2)：完整核按观测位置和缺失位置拆块。
    J_O, J_M = jacobian[observed], jacobian[~observed]
    K_OO, K_MO = J_O @ J_O.T, J_M @ J_O.T
    kernel = jacobian @ jacobian.T
    velocity = -kernel[:, observed] @ residual[observed]
    gradients = torch.autograd.grad(0.5 * (output[observed] - target.flatten()[observed]).square().sum(), parameters)
    plus = forward(*(p - step * g for p, g in zip(parameters, gradients))).flatten()
    minus = forward(*(p + step * g for p, g in zip(parameters, gradients))).flatten()
    finite_difference = (plus - minus) / (2 * step)
    torch.testing.assert_close(velocity, finite_difference, atol=2e-8, rtol=2e-6)
    missing = ~observed
    return {
        "output": output.detach().numpy(),
        "loss": float(0.5 * residual[observed].square().sum()),
        "koo": K_OO.numpy(),
        "kmo": K_MO.numpy(),
        "velocity": velocity.numpy(),
        "missing_half_sse_derivative": float(residual[missing] @ velocity[missing]),
        "finite_difference_max_error": float((velocity - finite_difference).abs().max().detach()),
    }


def matrices(step):
    items = {}
    for kind in ("scale", "shear"):
        if kind == "scale":
            base = torch.ones(2, 1)
            transforms = [torch.tensor([[value]]) for value in (2.0, 0.5)]
            target = torch.tensor([[0., 2.], [0., 2.]])
            observed = torch.tensor([True, False, False, True])
        else:
            base = torch.eye(2)
            transforms = [torch.tensor([[1., value], [0., 1.]]) for value in (1.0, -1.0)]
            target = torch.tensor([[0., 1.], [-1., 1.]])
            observed = torch.tensor([True, False, False, False])
        pair = []
        for q in transforms:
            u = (base @ q).requires_grad_()
            v = (base @ torch.linalg.inv(q).T).requires_grad_()
            result = diagnostics(lambda x, y: x @ y.T, (u, v), target, observed, step)
            entries = [(i, j) for i in range(2) for j in range(2)]
            exact = np.array([
                [float((int(i == k) * (v[j] @ v[l]) + int(j == l) * (u[i] @ u[k])).detach())
                 for k, l in entries] for i, j in entries
            ])
            np.testing.assert_allclose(result["velocity"], -exact[:, observed.numpy()] @
                                       (result["output"] - target.flatten().numpy())[observed.numpy()])
            result["q"] = q.numpy()
            result["target"] = target.numpy()
            result["observed"] = observed.numpy()
            result["analytical_kernel"] = exact
            pair.append(result)
        for key in ("output", "koo", "loss"):
            np.testing.assert_array_equal(pair[0][key], pair[1][key])
        np.testing.assert_allclose(pair[0]["velocity"][observed], pair[1]["velocity"][observed])
        np.testing.assert_allclose(pair[0]["velocity"][~observed], -pair[1]["velocity"][~observed])
        assert pair[0]["velocity"][1] * pair[1]["velocity"][1] < 0
        assert pair[0]["missing_half_sse_derivative"] * pair[1]["missing_half_sse_derivative"] < 0
        items[kind] = pair
    return items



if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    results = matrices(1e-5)
    for name, expected in (("scale", [-7.5, 7.5]), ("shear", [-2., 2.])):
        pair = results[name]
        np.testing.assert_allclose([r["missing_half_sse_derivative"] for r in pair], expected)
        for r in pair:
            print(name, "K_OO =", r["koo"], "K_MO =", r["kmo"],
                  "速度 =", r["velocity"], "缺失误差导数 =", r["missing_half_sse_derivative"],
                  "中心差分误差 =", r["finite_difference_max_error"])
