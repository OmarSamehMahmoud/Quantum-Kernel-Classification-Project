# Measured Experiment Results

**Run:** [GitHub Actions full experiment #1](https://github.com/OmarSamehMahmoud/Quantum-Kernel-Classification-Project/actions/runs/49378701535)  
**Commit:** `7afddee201d3b9f73349a96968295a10797b29e7`  
**Dataset:** Wisconsin Diagnostic Breast Cancer (scikit-learn)  
**Split:** stratified, random state 42, test size 25%  
**Training protocol:** 140 stratified training samples selected from the training partition; 143 held-out test samples. Four-fold stratified CV.  
**Simulation:** exact statevector fidelity kernels, four quantum features.

## Held-out results

| Model | CV accuracy | Test accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Selected parameters |
|---|---:|---:|---:|---:|---:|---|
| Basic RX-RZ QSVM | 0.6786 | 0.6434 | 0.5538 | 0.5310 | 0.5904 | C=1 |
| Entangling ZZ QSVM | 0.6429 | 0.6573 | 0.5649 | 0.5410 | 0.6008 | C=1 |
| PCA Angle Embedding QSVM | 0.9286 | 0.9091 | 0.8890 | 0.8996 | 0.9076 | C=10 |
| Linear SVM | 0.9429 | **0.9650** | **0.9606** | **0.9624** | **0.9650** | C=0.1 |
| RBF SVM | **0.9571** | 0.9580 | 0.9434 | 0.9539 | 0.9575 | C=1, gamma=0.01 |
| Polynomial SVM | 0.9429 | 0.9301 | 0.9173 | 0.9238 | 0.9295 | C=10, degree=3, gamma=0.1 |

## Interpretation

- Linear SVM achieved the highest held-out accuracy (96.50%) and macro F1 (96.24%) in this run.
- RBF SVM had the highest cross-validation accuracy (95.71%) and 95.80% held-out accuracy.
- PCA followed by angle encoding achieved 90.91% held-out accuracy, substantially above the two other quantum feature-map configurations in this experiment.
- The Basic RX-RZ and Entangling ZZ QSVMs achieved 64.34% and 65.73% held-out accuracy, respectively.
- These measurements do **not** demonstrate quantum advantage: classical SVM baselines performed better on this dataset and protocol.

## Confusion matrices

Rows are true classes and columns are predicted classes. Class order is malignant, benign.

| Model | Malignant→Malignant | Malignant→Benign | Benign→Malignant | Benign→Benign |
|---|---:|---:|---:|---:|
| Basic RX-RZ QSVM | 11 | 42 | 9 | 81 |
| Entangling ZZ QSVM | 11 | 42 | 7 | 83 |
| PCA Angle Embedding QSVM | 43 | 10 | 3 | 87 |
| Linear SVM | 50 | 3 | 2 | 88 |
| RBF SVM | 47 | 6 | 0 | 90 |
| Polynomial SVM | 46 | 7 | 3 | 87 |

## Quantum kernel diagnostics

| Kernel | Symmetry max error | Diagonal max error | Minimum eigenvalue |
|---|---:|---:|---:|
| Basic RX-RZ | 0.000e+00 | 1.332e-15 | 4.132e-04 |
| Entangling ZZ | 0.000e+00 | 3.109e-15 | 1.071e-02 |
| PCA Angle Embedding | 0.000e+00 | 8.882e-16 | -3.581e-15 |

The near-zero negative eigenvalue for PCA Angle Embedding is consistent with floating-point numerical error. All three computed Gram matrices were symmetric to numerical precision and had unit diagonal to numerical precision.

## PCA

The four retained principal components explained **81.01%** of variance in the training data for this run. Component-wise explained variance ratios were approximately 43.15%, 21.09%, 10.87%, and 5.90%.

## Limitations and reproducibility

- Quantum training was capped at 140 samples to keep exact statevector kernel simulation tractable. The held-out test set contains 143 samples. Classical baselines use the same selected training subset and held-out partition.
- This is one stratified split with one fixed random seed; results may vary with another split or seed.
- Four-fold cross-validation was used for C and classical SVM hyperparameter selection. All scaling/PCA/angle-scaling stages for quantum CV were fit within each fold; classical scaling was inside an sklearn Pipeline.
- The test partition was not used for hyperparameter selection.
- The dataset is a built-in benchmark dataset, not a prospective clinical validation cohort. These results should not be interpreted as medical-device performance.

## Full output artifact

The run artifact contains the complete generated Markdown report, JSON metrics, CSV comparison, quantum kernel heatmaps for the first 15 samples, circuit diagrams, confusion matrices, and the model-comparison plot. Download it from the linked Actions run's **Artifacts** section.
