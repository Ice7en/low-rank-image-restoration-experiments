"""对应式 (5.2)、(5.3)、(5.7)–(5.8)，复用报告图的解析核和中心差分。"""
import numpy as np


def jacobian(forward, parameters):
    h = 1e-5
    directions = np.eye(parameters.size).reshape(parameters.size, *parameters.shape)
    return np.stack([(forward(parameters + h*d) - forward(parameters - h*d)).ravel() / (2*h)
                     for d in directions], axis=1)


if __name__ == "__main__":
    A = np.array([[1., .4], [.2, 1.]])
    Z = np.array([[1., .5], [.45, 1.]])
    O = np.array([True, False, False, False])
    cases = (("固定 A", lambda z: A @ z, Z, np.kron(A @ A.T, np.eye(2))),
             ("固定 Z", lambda a: a @ Z, A, np.kron(np.eye(2), Z.T @ Z)))
    for name, F, parameters, K in cases:
        J = jacobian(F, parameters)
        J_O, J_M = J[O], J[~O]
        K_OO, K_MO = J_O @ J_O.T, J_M @ J_O.T
        np.testing.assert_allclose(K, J @ J.T, atol=1e-9)
        np.testing.assert_allclose(K_OO, K[np.ix_(O, O)], atol=1e-9)
        np.testing.assert_allclose(K_MO, K[np.ix_(~O, O)], atol=1e-9)
        # 令观测残差为 1，速度向量依次对应 (12, 21, 22)。
        velocity_M = -K_MO[:, 0]
        expected = [0., -.60, 0.] if name == "固定 A" else [-.95, 0., 0.]
        np.testing.assert_allclose(velocity_M, expected, atol=1e-9)
        print(name, "K_OO =", K_OO, "K_MO =", K_MO.ravel(), "缺失速度 =", velocity_M)
