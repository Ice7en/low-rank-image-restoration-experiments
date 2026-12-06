"""对应式 (3.1)、(3.2)、(A.1) 及图 3.2。保留原闭式解和近端梯度求解。"""
from pathlib import Path

import numpy as np


def svt(matrix, threshold):
    u, values, vh = np.linalg.svd(matrix, full_matrices=False)
    return (u * np.maximum(values - threshold, 0)) @ vh


def soft_self_expression(data, weight, penalty):
    _, values, vh = np.linalg.svd(data, full_matrices=False)
    # 式 (3.1)：只保留平方奇异值超过 λ/(2γ) 的方向。
    active = values ** 2 > weight / (2 * penalty)
    shrinkage = 1 - weight / (2 * penalty * values[active] ** 2)
    return (vh[active].conj().T * shrinkage) @ vh[active]


def objective(data, coefficients, weight, penalty):
    nuclear = np.linalg.svd(coefficients, compute_uv=False).sum()
    residual = np.linalg.norm(data - data @ coefficients) ** 2
    return float(weight * nuclear + penalty * residual)


def solve_proximal(data, weight, penalty):
    """Solve in the original matrix coordinates using proximal gradient."""
    step = 1 / (2 * penalty * np.linalg.norm(data, ord=2) ** 2)
    z = np.zeros((data.shape[1], data.shape[1]), dtype=data.dtype)
    for iteration in range(1, 20001):
        gradient = 2 * penalty * data.conj().T @ (data @ z - data)
        new = svt(z - step * gradient, step * weight)
        if np.linalg.norm(new - z) < 1e-12:
            return new, iteration
        z = new
    raise RuntimeError("Proximal gradient did not converge")


def projection(data, tolerance=1e-12):
    _, values, vh = np.linalg.svd(data, full_matrices=False)
    v = vh[values > tolerance]
    return v.conj().T @ v



if __name__ == "__main__":
    A = np.array([[1., .5], [0., np.sqrt(3.) / 2.]])
    Z = soft_self_expression(A, .5, 1.)
    np.testing.assert_allclose(projection(A), np.eye(2), atol=1e-13)
    Z_iter, _ = solve_proximal(A, .5, 1.)
    np.testing.assert_allclose(Z, Z_iter, atol=1e-10)
    np.testing.assert_allclose(Z, [[2/3, 1/6], [1/6, 2/3]], atol=1e-13)
    print("式 (3.2) 的软自表达系数：", Z)

    root = Path(__file__).resolve().parents[1] / "数据/连续环对照"
    with np.load(root / "data.npz") as targets:
        groups = targets["labels"]
        cross = groups[:, None] != groups[None, :]
        for group in ("independent", "overlap"):
            A = targets[f"low_{group}"][:, :, 0]
            for method, coeff in (("精确", projection(A)), ("软约束", soft_self_expression(A, .04, 1))):
                fraction = np.abs(coeff[cross]).sum() / np.abs(coeff).sum()
                print(f"{group} {method}的组外系数绝对值占比：{fraction:.8f}")
