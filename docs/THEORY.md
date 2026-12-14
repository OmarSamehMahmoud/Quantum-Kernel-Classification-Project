# Quantum Kernel Methods — Theory

## 1. Quantum feature map

A feature map is a data-dependent quantum circuit that maps a classical input vector
\(x\in\mathbb{R}^d\) to a quantum state:

\[
  x\longmapsto |\phi(x)\rangle=U_\phi(x)|0\rangle^{\otimes n}.
\]

The circuit embeds classical data into a Hilbert space. A classical linear separator in
that feature space can correspond to a nonlinear decision boundary in the original
input space. The usefulness of the representation depends on the data, encoding,
circuit depth, entanglement, and the ability to estimate overlaps.

## 2. Quantum kernel matrix

For two inputs, the fidelity kernel is

\[
 K(x,z)=|\langle\phi(x)|\phi(z)\rangle|^2.
\]

For a dataset of N samples, construct the Gram matrix
\(K_{ij}=K(x_i,x_j)\). It should be symmetric, have diagonal entries equal to one
(up to numerical tolerance for normalized states), and be positive semidefinite up to
floating-point error. The matrix is supplied to an SVM using a precomputed kernel.

For unitary feature maps, the overlap can be obtained by preparing
\(U_\phi(z)^\dagger U_\phi(x)|0\rangle\) and measuring the all-zero probability.
This project uses exact statevector simulation, so the all-zero probability is computed
without shot noise.

## 3. Feature-map designs

### Basic RX/RZ map

Each feature controls single-qubit rotations. RX and RZ rotations encode values as
rotation angles. With no two-qubit gates, the qubits are not entangled by this map.
It is a useful baseline for studying the effect of a more expressive circuit.

### Entangling ZZ-inspired map

The second circuit applies data-dependent single-qubit rotations and controlled
phase interactions between neighboring qubits. The interaction terms couple features
and can create entangled states. This changes the geometry of state overlaps and may
increase expressivity; it does not guarantee better test accuracy.

## 4. QSVM

An SVM trained with a quantum kernel solves the usual kernel SVM optimization problem,
but uses the quantum Gram matrix instead of a classical kernel function. During
prediction, the test-to-training kernel matrix is computed and passed to SVC with
`kernel="precomputed"`.

## 5. Classical comparison

The required baselines are linear, RBF, and polynomial SVMs. Hyperparameter tuning
must use training data only. The held-out test set is used once for final reporting.

## 6. PCA and angle embedding

PCA projects standardized input data into a lower-dimensional representation. The
retained components are scaled to valid rotation angles and encoded with single-qubit
rotations. This is a separate experiment from the two feature maps in Parts 2–4;
its performance should be compared using the same evaluation protocol.

## 7. Complexity and limitations

Exact kernel construction requires N-squared pairwise overlaps. Statevector storage
scales exponentially in the number of qubits. This is a classical simulation of a
quantum circuit, not evidence of computational quantum advantage. Finite-shot noise,
hardware noise, and scaling can be investigated as extensions, but they are not
required core deliverables in the assignment.
