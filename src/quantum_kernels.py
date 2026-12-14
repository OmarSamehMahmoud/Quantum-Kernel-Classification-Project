"""Quantum feature maps and exact fidelity-kernel construction."""
from __future__ import annotations

from typing import Callable
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def basic_rx_rz_map(x: np.ndarray) -> QuantumCircuit:
    """Product-state map: one RX and one RZ rotation per encoded feature."""
    x = np.asarray(x, dtype=float).ravel()
    qc = QuantumCircuit(len(x), name="Basic RX-RZ")
    for i, value in enumerate(x):
        qc.rx(float(value), i)
        qc.rz(float(value), i)
    return qc


def entangling_zz_map(x: np.ndarray) -> QuantumCircuit:
    """Data re-uploading map with nearest-neighbor RZZ interactions."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    qc = QuantumCircuit(n, name="Entangling ZZ")
    for i, value in enumerate(x):
        qc.h(i)
        qc.ry(float(value), i)
        qc.rz(float(value), i)
    for i in range(n - 1):
        qc.rzz(float((np.pi - x[i]) * (np.pi - x[i + 1])), i, i + 1)
    return qc


def angle_embedding_map(x: np.ndarray) -> QuantumCircuit:
    """PCA components encoded as Y-rotation angles."""
    x = np.asarray(x, dtype=float).ravel()
    qc = QuantumCircuit(len(x), name="PCA Angle Embedding")
    for i, value in enumerate(x):
        qc.ry(float(value), i)
    return qc


def _statevector(feature_map: Callable, x: np.ndarray) -> np.ndarray:
    return np.asarray(Statevector.from_instruction(feature_map(x)).data, dtype=complex)


def fidelity_kernel(
    X: np.ndarray,
    Z: np.ndarray | None = None,
    feature_map: Callable = basic_rx_rz_map,
) -> np.ndarray:
    """Return K[i,j] = |<phi(X[i])|phi(Z[j])>|^2 using exact simulation."""
    X = np.asarray(X, dtype=float)
    Z = X if Z is None else np.asarray(Z, dtype=float)
    if X.ndim != 2 or Z.ndim != 2 or X.shape[1] != Z.shape[1]:
        raise ValueError("X and Z must be 2-D arrays with the same feature count.")
    states_x = [_statevector(feature_map, row) for row in X]
    states_z = states_x if Z is X else [_statevector(feature_map, row) for row in Z]
    kernel = np.empty((len(states_x), len(states_z)), dtype=float)
    for i, sx in enumerate(states_x):
        for j, sz in enumerate(states_z):
            kernel[i, j] = float(abs(np.vdot(sz, sx)) ** 2)
    return np.clip(kernel, 0.0, 1.0)


def kernel_diagnostics(K: np.ndarray) -> dict[str, float]:
    """Numerical validation for a square Gram matrix."""
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("A Gram matrix must be square.")
    eig_min = float(np.linalg.eigvalsh((K + K.T) / 2).min())
    return {
        "symmetry_max_abs_error": float(np.max(np.abs(K - K.T))),
        "diagonal_max_abs_error": float(np.max(np.abs(np.diag(K) - 1.0))),
        "minimum_eigenvalue": eig_min,
    }
