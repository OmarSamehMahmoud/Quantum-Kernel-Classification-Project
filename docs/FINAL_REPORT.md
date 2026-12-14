# Quantum Kernel Classification — Final Project Report

**Student:** Omar Sameh Mahmoud  
**Student ID:** 2501751  
**Course:** PHM678

## Abstract

This project investigates quantum kernel methods for binary classification and compares them with conventional support vector machine (SVM) models. Three quantum feature-map approaches were implemented: a basic RX–RZ map, an entangling ZZ map, and a PCA-based angle-encoding map. Quantum kernels were computed using statevector fidelity and supplied to support vector classifiers. Classical linear, polynomial, and RBF SVM baselines were evaluated under a consistent experimental protocol using the Wisconsin Diagnostic Breast Cancer dataset.

To reduce dependence on a single random split, the full experiment was repeated with three random seeds (42, 123, and 2026). Across the three runs, the PCA angle-embedding QSVM achieved a mean test accuracy of **95.34% ± 2.14%**. The classical RBF SVM achieved **97.90% ± 0.00%**, while the linear SVM achieved **97.67% ± 1.07%**. The basic RX–RZ and entangling ZZ QSVMs achieved **63.17% ± 2.25%** and **63.87% ± 2.25%**, respectively. These experiments do not demonstrate a quantum advantage; they show that preprocessing and feature-map design strongly affect quantum-kernel performance on this benchmark.

## 1. Introduction

Kernel methods classify data by comparing pairs of samples through a similarity function. A quantum kernel maps classical inputs into quantum states and measures the similarity between encoded states. The resulting kernel matrix can be passed to a classical support vector machine, creating a hybrid quantum-classical learning workflow.

This study investigates how different quantum feature maps affect classification, whether PCA followed by angle encoding improves performance, and how the quantum-kernel models compare with classical SVM baselines.

## 2. Theory

### 2.1 Quantum feature maps

A feature map is a parameterized circuit (U(x)) that encodes a classical feature vector (x) into a quantum state:

\[
|\phi(x)\rangle = U(x)|0\rangle^{\otimes n}.
\]

Single-qubit rotation gates encode numerical values. (R_X(\theta)) rotates a qubit around the X axis, while (R_Z(\theta)) rotates it around the Z axis. Entangling gates can couple qubits and create correlations between encoded features.

### 2.2 Quantum fidelity kernel

The fidelity kernel measures the squared overlap between two encoded states:

\[
K(x,z)=|\langle\phi(x)|\phi(z)\rangle|^2.
\]

For statevector simulation, the overlap can be computed directly. The Gram matrix has entries (K_{ij}=K(x_i,x_j)). A correctly constructed ideal fidelity kernel should be symmetric, have a unit diagonal, and be positive semidefinite up to numerical precision.

### 2.3 QSVM

A support vector classifier can consume a precomputed quantum Gram matrix. The SVM performs its usual margin-based optimization, while the quantum feature map determines the similarity geometry. The regularization parameter (C) is selected through cross-validation.

## 3. Dataset and Experimental Design

The experiments use the Wisconsin Diagnostic Breast Cancer dataset provided by scikit-learn. It contains 569 samples, 30 numeric features, and two target classes (malignant and benign). It is used here as a public machine-learning benchmark; this project is not a clinical validation and does not establish medical-device performance.

Each run uses a stratified train/test split. The reported runs contain 426 training samples and 143 held-out test samples. Four-fold stratified cross-validation is used for model selection. PCA and angle-scaling transformations are fitted within each cross-validation training fold to avoid validation leakage. Classical SVM pipelines also include feature scaling.

The experiment was repeated for random seeds **42, 123, and 2026**. Aggregate values are the mean and sample standard deviation across these three runs. This is a limited robustness check, not a large-scale statistical validation.

## 4. Implemented Quantum Feature Maps

### 4.1 Basic RX–RZ map

The basic map encodes scaled input features through RX and RZ rotations. It provides a compact embedding without explicit multi-qubit entanglement. Its performance depends on feature scaling and the assignment of input dimensions to circuit parameters.

### 4.2 Entangling ZZ map

The entangling map adds data-dependent two-qubit ZZ interactions to represent richer feature correlations. More circuit expressivity does not guarantee a more useful kernel for a given dataset. In these experiments, the added entanglement did not produce strong classification performance.

### 4.3 PCA angle embedding

The PCA pipeline standardizes the original features, projects them into a lower-dimensional representation, scales the components into rotation angles, and encodes them in a quantum circuit. The fitted preprocessing is kept inside each cross-validation fold. This compact representation was substantially more effective than the two direct feature-map configurations tested.

## 5. Implementation and Evaluation

The implementation includes quantum circuit construction, statevector fidelity evaluation, kernel-matrix generation, numerical kernel diagnostics, classical baselines, hyperparameter selection, evaluation metrics, and experiment artifacts. Kernel heatmaps and circuit visualizations are generated.

The evaluated models are Basic RX–RZ QSVM, Entangling ZZ QSVM, PCA Angle-Embedding QSVM, Linear SVM, Polynomial SVM, and RBF SVM. Reported metrics include cross-validation accuracy, test accuracy, balanced accuracy, macro F1, and weighted F1.

## 6. Results

All values below are percentages, reported as **mean ± sample standard deviation** over the three random seeds.

| Model | CV accuracy | Test accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Basic RX–RZ QSVM | 67.06 ± 0.48 | 63.17 ± 2.25 | 58.85 ± 1.48 | 58.96 ± 1.50 | 62.34 ± 1.71 |
| Entangling ZZ QSVM | 63.84 ± 1.07 | 63.87 ± 2.25 | 54.36 ± 4.96 | 49.65 ± 10.51 | 56.47 ± 7.63 |
| PCA Angle QSVM | 95.70 ± 0.59 | 95.34 ± 2.14 | 95.26 ± 1.92 | 95.04 ± 2.21 | 95.35 ± 2.10 |
| Linear SVM | 97.27 ± 0.27 | 97.67 ± 1.07 | 97.37 ± 1.50 | 97.49 ± 1.17 | 97.66 ± 1.08 |
| Polynomial SVM | 95.78 ± 0.62 | 96.97 ± 0.81 | 96.56 ± 0.95 | 96.74 ± 0.87 | 96.96 ± 0.81 |
| RBF SVM | 97.42 ± 0.47 | 97.90 ± 0.00 | 97.69 ± 0.45 | 97.75 ± 0.02 | 97.90 ± 0.01 |

### 6.1 Main observations

- **Best quantum model:** PCA Angle-Embedding QSVM, with 95.34% mean test accuracy and 95.26% mean balanced accuracy.
- **Best overall model:** RBF SVM, with 97.90% mean test accuracy, followed by Linear SVM at 97.67%.
- **Direct quantum maps:** Basic RX–RZ and Entangling ZZ achieved approximately 63% mean test accuracy.
- **Class-wise performance:** The Entangling ZZ model had a relatively large standard deviation in macro F1, showing why accuracy alone can hide poor class-wise behavior.

The RBF SVM's observed zero test-accuracy standard deviation is specific to these three measured runs; it is not a guarantee of universal stability.

## 7. Discussion

The results show that quantum-kernel performance is not determined solely by circuit complexity. Although the entangling ZZ map was designed to introduce richer interactions, it performed poorly under the implemented encoding and optimization protocol. This may indicate a mismatch between the induced quantum similarity measure and the dataset's class structure.

PCA angle embedding performed much better, suggesting that reducing and conditioning the input representation before quantum encoding was important. However, the classical SVM baselines remained stronger. The RBF kernel is an effective nonlinear similarity measure for this benchmark and achieved the highest measured mean test accuracy.

Three seeds provide more information than a single split, but the evaluation remains limited. Larger repeated studies or nested cross-validation would provide stronger statistical evidence.

## 8. Limitations and Future Work

1. Quantum kernels were simulated with ideal statevectors; no hardware execution or noise model was included.
2. Only one tabular benchmark dataset was evaluated.
3. Only three random seeds were used.
4. Statevector simulation does not establish a practical runtime advantage over classical kernels, particularly as qubit and training-sample counts increase.

Future work could include noise-aware simulation, additional datasets, larger repeated-seed studies, broader feature-map and qubit-count searches, and direct comparison of kernel computation time and memory use. Any claim of quantum advantage would require controlled comparisons that account for data-loading cost, circuit execution cost, noise, and scaling.

## 9. Conclusion

This project implemented and evaluated three quantum feature-map strategies for kernel-based binary classification and compared them with linear, polynomial, and RBF SVM baselines. PCA angle embedding was the strongest quantum approach, achieving 95.34% mean test accuracy across three seeds. Nevertheless, classical SVMs achieved higher accuracy, with the RBF SVM reaching 97.90%. The experiments demonstrate a working hybrid quantum-kernel workflow, but they do **not** show a quantum advantage on the selected benchmark. The main practical finding is that preprocessing and feature-map design strongly affect quantum-kernel results.

## 10. Reproducibility and Repository

The complete implementation, automated tests, experiment scripts, documentation, measured repeated-seed results, and generated experiment artifacts are maintained in this repository.

- [Project repository](https://github.com/OmarSamehMahmoud/Quantum-Kernel-Classification-Project)
- [Repeated-seed results](REPEATED_SEED_RESULTS.md)
- [Repeated-seed CSV](../results/repeated_seed_summary.csv)
- [Successful full experiment workflow](https://github.com/OmarSamehMahmoud/Quantum-Kernel-Classification-Project/actions/runs/49386532284)

## References

1. M. Schuld and N. Killoran, “Quantum machine learning in feature Hilbert spaces,” *Physical Review Letters*, vol. 122, 040504, 2019. DOI: 10.1103/PhysRevLett.122.040504.
2. V. Havlíček et al., “Supervised learning with quantum-enhanced feature spaces,” *Nature*, vol. 567, pp. 209–212, 2019. DOI: 10.1038/s41586-019-0980-2.
3. F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
4. Scikit-learn documentation, “Breast cancer Wisconsin (diagnostic) dataset”: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
5. PHM678, “Quantum Kernel Classification Project,” course project assignment specification.
