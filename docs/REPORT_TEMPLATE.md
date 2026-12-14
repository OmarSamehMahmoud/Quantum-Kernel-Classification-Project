# Quantum Kernel Classification — Results Report

## Part 1 — Theoretical background
Explain the feature map, Hilbert-space embedding, fidelity kernel, Gram matrix, and QSVM.

## Part 2 — Quantum feature maps
- Dataset and preprocessing:
- Number of qubits/features:
- Basic RX/RZ circuit diagram:
- Entangling circuit diagram:
- Design intuition and entanglement discussion:

## Part 3 — Quantum kernel computation
For each feature map:
- Kernel construction method:
- Symmetry error:
- Diagonal deviation from one:
- Minimum eigenvalue:
- Heatmap of first 15 × 15 entries:
- Interpretation of the heatmap:

## Part 4 — SVM evaluation
Report the held-out test accuracy and selected hyperparameters for:
- Quantum kernel (basic map)
- Quantum kernel (entangling map)
- Classical linear SVM
- Classical RBF SVM
- Classical polynomial SVM

Discuss differences without assuming that the quantum models must win.

## Part 5 — PCA + angle embedding
- PCA dimensions and explained variance:
- Angle scaling:
- Circuit:
- QSVM test accuracy:
- Comparison with Part 4:

## Conclusion
Summarize what worked, what did not, limitations of exact simulation, and whether the results provide evidence of an advantage on this dataset.
