"""第 3 章使用的精确投影与软自表达。"""
import numpy as np

def svt(matrix, threshold):
    u, values, vh = np.linalg.svd(matrix, full_matrices=False)
    return (u * np.maximum(values - threshold, 0)) @ vh


def soft_self_expression(data, weight, penalty):
    _, values, vh = np.linalg.svd(data, full_matrices=False)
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
