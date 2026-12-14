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

For every model, also report balanced accuracy, macro precision/recall/F1, weighted precision/recall/F1, and its confusion matrix. Include the selected hyperparameters and the cross-validation score used for selection.

Discuss differences without assuming that the quantum models must win.

## Part 5 — PCA + angle embedding
- PCA dimensions and explained variance:
- Angle scaling:
- Circuit:
- QSVM cross-validation accuracy and selected C:
- Held-out test accuracy, balanced accuracy, macro/weighted precision, recall, and F1:
- Confusion matrix:
- Comparison with Part 4:

## Conclusion
Summarize what worked, what did not, limitations of exact simulation, and whether the results provide evidence of an advantage on this dataset. Do not infer quantum advantage from a single dataset or one metric; discuss class balance and the full metric set.
