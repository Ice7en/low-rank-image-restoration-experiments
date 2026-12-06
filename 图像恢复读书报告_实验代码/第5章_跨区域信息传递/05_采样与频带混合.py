"""对应 §5.3.2、式 (5.5)。复算报告四点 Fourier 示意中的内积。"""
import numpy as np


u = np.array([1., 0., -1., 0.]) / np.sqrt(2)
v = np.array([1., -1., 1., -1.]) / 2
O = np.array([True, True, False, False])
full_product = u @ v
observed_product = u[O] @ v[O]
np.testing.assert_allclose([full_product, observed_product], [0, 1/(2*np.sqrt(2))])
print("完整网格内积", full_product, "采样后内积", observed_product)
