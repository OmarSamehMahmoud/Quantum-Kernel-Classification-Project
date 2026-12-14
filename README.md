# Quantum Kernel Classification Project

Implementation of the PHM 678 Fall 2026 assignment: quantum feature maps, exact statevector quantum kernels, QSVM evaluation, classical SVM baselines, and PCA + angle encoding.

## Google Colab notebook

A complete, step-by-step Google Colab notebook is available here:

- [Open the notebook in Google Colab](https://colab.research.google.com/github/OmarSamehMahmoud/Quantum-Kernel-Classification-Project/blob/main/notebooks/Quantum_Kernel_Classification_Colab.ipynb)
- [View the notebook on GitHub](notebooks/Quantum_Kernel_Classification_Colab.ipynb)

It installs the dependencies, loads the dataset, visualizes the feature-map circuits and first-15 kernel heatmaps, runs the full QSVM/classical SVM comparison, generates evaluation figures and reports, and can reproduce the three-seed experiment.

## Final academic report

The student-ready final report is available at [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md). It includes the theory, methodology, three-seed measured results, discussion, limitations, conclusion, and references. Student: **Omar Sameh Mahmoud** (ID: **2501751**).

## Assignment coverage

| Part | Implementation |
|---|---|
| 1. Theory | [docs/THEORY.md](docs/THEORY.md) |
| 2. Feature maps | Basic RX/RZ map and entangling ZZ-inspired map |
| 3. Quantum kernels | Fidelity kernels, symmetry/diagonal checks, first-15 heatmaps |
| 4. Classifiers | Precomputed-kernel SVC and linear/RBF/polynomial baselines with CV tuning |
| 5. Angle embedding | PCA preprocessing, angle encoding, QSVM and comparison |

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.run_experiment --output-dir outputs
```

Python 3.10–3.12 is recommended. Quantum kernels are computed with exact statevector simulation; no quantum hardware or GPU is required. Runtime grows quadratically with the number of samples and exponentially with qubit count, so the default experiment uses a reproducible stratified subset.

## Outputs

The experiment writes circuit diagrams, kernel heatmaps (first 15 samples), one confusion-matrix image per model, full held-out classification metrics (accuracy, balanced accuracy, macro/weighted precision, recall, and F1), comparison tables, and serialized result files under `outputs/`. The generated Markdown report includes the measured comparison table and validation protocol.

## Latest measured experiment (three independent seeds)

The expanded full-training-partition experiment completed successfully for seeds **42, 123, and 2026**. Each run used 426 training samples and 143 held-out test samples. The mean ± sample standard deviation across the three runs is documented in [docs/REPEATED_SEED_RESULTS.md](docs/REPEATED_SEED_RESULTS.md), with the raw aggregate CSV at [results/repeated_seed_summary.csv](results/repeated_seed_summary.csv).

| Model | Held-out accuracy |
|---|---:|
| Basic RX-RZ QSVM | 63.17% ± 2.25% |
| Entangling ZZ QSVM | 63.87% ± 2.25% |
| PCA Angle Embedding QSVM | 95.34% ± 2.14% |
| Linear SVM | 97.67% ± 1.07% |
| RBF SVM | **97.90% ± 0.00%** |
| Polynomial SVM | 96.97% ± 0.81% |

PCA + Angle Encoding is the strongest quantum approach in this experiment, but classical SVM baselines remain stronger. These results do not demonstrate quantum advantage.

[Open the successful full experiment (all three seeds and summary job)](https://github.com/OmarSamehMahmoud/Quantum-Kernel-Classification-Project/actions/runs/49386532284) to download per-seed figures/results and the consolidated summary.

The earlier 140-sample initial run is retained in [docs/MEASURED_EXPERIMENT_RESULTS.md](docs/MEASURED_EXPERIMENT_RESULTS.md) as a preliminary result.

## Reproducibility and scientific caution

- Dataset: scikit-learn Wisconsin Diagnostic Breast Cancer (binary).
- Preprocessing is fitted on the training partition only; hyperparameters are selected by stratified cross-validation on that partition. The held-out test partition is never used for selection.
- Quantum and classical models use the same held-out split.
- Accuracy, balanced accuracy, precision, recall, and F1 are calculated from held-out predictions; they are not hard-coded.
- Confusion matrices are exported for every quantum and classical model.
- The report distinguishes cross-validation accuracy used for model selection from final held-out test metrics.
- A quantum kernel is not automatically better than a classical kernel. The report discusses observed results and limitations rather than claiming quantum advantage.

The full three-seed results are measured, retained in the repository, and described in [docs/ROBUSTNESS_PROTOCOL.md](docs/ROBUSTNESS_PROTOCOL.md) and [docs/REPEATED_SEED_RESULTS.md](docs/REPEATED_SEED_RESULTS.md).

See [docs/THEORY.md](docs/THEORY.md), [docs/REPORT_TEMPLATE.md](docs/REPORT_TEMPLATE.md), and [docs/MEASURED_EXPERIMENT_RESULTS.md](docs/MEASURED_EXPERIMENT_RESULTS.md).
