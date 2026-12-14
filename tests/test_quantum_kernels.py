import numpy as np
from src.quantum_kernels import basic_rx_rz_map, entangling_zz_map, angle_embedding_map, fidelity_kernel, kernel_diagnostics

def test_feature_maps_create_valid_circuits():
    sample = np.array([0.1, -0.2, 0.3])
    assert basic_rx_rz_map(sample).num_qubits == 3
    assert entangling_zz_map(sample).num_qubits == 3
    assert angle_embedding_map(sample).num_qubits == 3

def test_fidelity_kernel_is_symmetric_and_unit_diagonal():
    X = np.array([[0.1, 0.2], [0.3, -0.4], [-0.2, 0.5]])
    K = fidelity_kernel(X, feature_map=basic_rx_rz_map)
    assert K.shape == (3, 3)
    assert np.allclose(K, K.T, atol=1e-10)
    assert np.allclose(np.diag(K), 1.0, atol=1e-10)
    assert np.all((K >= 0.0) & (K <= 1.0))

def test_kernel_diagnostics_report_valid_gram_matrix():
    X = np.array([[0.1, 0.2], [0.3, -0.4]])
    diagnostics = kernel_diagnostics(fidelity_kernel(X))
    assert diagnostics["symmetry_max_abs_error"] < 1e-10
    assert diagnostics["diagonal_max_abs_error"] < 1e-10
    assert diagnostics["minimum_eigenvalue"] > -1e-8
