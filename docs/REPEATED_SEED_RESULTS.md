# Repeated-seed measured results

**Status:** completed successfully in GitHub Actions run [#5](https://github.com/OmarSamehMahmoud/Quantum-Kernel-Classification-Project/actions/runs/49386532284).

## Protocol

- Dataset: Wisconsin Diagnostic Breast Cancer (569 samples).
- Three independent stratified train/test splits: seeds **42, 123, and 2026**.
- Each split: **426 training samples and 143 held-out test samples**.
- Four-fold stratified cross-validation for hyperparameter selection.
- The same held-out split is used to compare all quantum and classical models within each seed.
- Quantum models use exact statevector simulation; the quantum kernel training set uses the complete training partition.
- Reported values are the mean and sample standard deviation across the three runs.

## Aggregate results

| Model | CV accuracy | Held-out accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Basic RX-RZ QSVM | 67.06% ± 0.48% | 63.17% ± 2.25% | 58.85% ± 1.48% | 58.96% ± 1.50% | 62.34% ± 1.71% |
| Entangling ZZ QSVM | 63.84% ± 1.07% | 63.87% ± 2.25% | 54.36% ± 4.96% | 49.65% ± 10.51% | 56.47% ± 7.63% |
| PCA Angle Embedding QSVM | 95.70% ± 0.59% | 95.34% ± 2.14% | 95.26% ± 1.92% | 95.04% ± 2.21% | 95.35% ± 2.10% |
| Linear SVM | 97.27% ± 0.27% | 97.67% ± 1.07% | 97.37% ± 1.50% | 97.49% ± 1.17% | 97.66% ± 1.08% |
| RBF SVM | 97.42% ± 0.47% | **97.90% ± 0.00%** | 97.69% ± 0.45% | 97.75% ± 0.02% | 97.90% ± 0.01% |
| Polynomial SVM | 95.78% ± 0.62% | 96.97% ± 0.81% | 96.56% ± 0.95% | 96.74% ± 0.87% | 96.96% ± 0.81% |

The zero/near-zero RBF test-score standard deviation is what the three measured runs produced; it is not a general guarantee of stability.

## Interpretation

1. The **PCA + Angle Encoding QSVM** is the strongest of the quantum approaches in this experiment, with **95.34% ± 2.14%** held-out accuracy.
2. The basic RX-RZ and Entangling ZZ QSVMs are substantially weaker on this dataset and protocol.
3. The classical RBF SVM is the strongest overall baseline at **97.90% ± 0.00%** held-out accuracy, followed closely by Linear SVM.
4. These measurements do **not** demonstrate quantum advantage. The result is dataset- and protocol-specific.
5. Three random seeds provide a useful repeatability check, but are not external validation. The Wisconsin diagnostic dataset is a benchmark dataset; these results are not clinical validation and do not establish medical-device performance.

## Artifacts

The successful workflow produced three per-seed artifacts containing circuit diagrams, kernel heatmaps, confusion matrices, metrics, and reports, plus a consolidated summary artifact. The original run and downloadable artifacts are available from [GitHub Actions run #5](https://github.com/OmarSamehMahmoud/Quantum-Kernel-Classification-Project/actions/runs/49386532284).
