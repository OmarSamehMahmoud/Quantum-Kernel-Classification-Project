# Quantum Kernel Classification Project

Implementation of the PHM 678 Fall 2026 assignment: quantum feature maps, exact statevector quantum kernels, QSVM evaluation, classical SVM baselines, and PCA + angle encoding.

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

## Latest measured experiment

The initial measured experiment completed successfully (140-sample quantum-training subset; one fixed split). The measured results, confusion matrices, quantum-kernel diagnostics, PCA variance, protocol, and limitations are documented in [docs/MEASURED_EXPERIMENT_RESULTS.md](docs/MEASURED_EXPERIMENT_RESULTS.md).

In that run, Linear SVM achieved 96.50% held-out accuracy; RBF SVM achieved 95.80%; PCA Angle Embedding QSVM achieved 90.91%. Basic RX-RZ and Entangling ZZ QSVM achieved 64.34% and 65.73%, respectively. These are results from one fixed split with 140 training samples and 143 held-out test samples; they do not establish quantum advantage.

[Open the successful GitHub Actions run and download the complete figures/results artifact](https://github.com/OmarSamehMahmoud/Quantum-Kernel-Classification-Project/actions/runs/49378701535).

## Reproducibility and scientific caution

- Dataset: scikit-learn Wisconsin Diagnostic Breast Cancer (binary).
- Preprocessing is fitted on the training partition only; hyperparameters are selected by stratified cross-validation on that partition. The held-out test partition is never used for selection.
- Quantum and classical models use the same held-out split.
- Accuracy, balanced accuracy, precision, recall, and F1 are calculated from held-out predictions; they are not hard-coded.
- Confusion matrices are exported for every quantum and classical model.
- The report distinguishes cross-validation accuracy used for model selection from final held-out test metrics.
- A quantum kernel is not automatically better than a classical kernel. The report discusses observed results and limitations rather than claiming quantum advantage.

The first measured run is a 140-sample quantum-training subset and one fixed split. The expanded manual workflow now defaults to the full 426-sample training partition and three independent split seeds (42, 123, 2026), producing one artifact per seed. See [docs/ROBUSTNESS_PROTOCOL.md](docs/ROBUSTNESS_PROTOCOL.md) for the protocol and reporting guidance. A final workflow job now downloads all three artifacts and publishes a consolidated mean ± sample-standard-deviation report (`repeated_seed_summary.md` and `.csv`).\n\nSee [docs/THEORY.md](docs/THEORY.md), [docs/REPORT_TEMPLATE.md](docs/REPORT_TEMPLATE.md), and [docs/MEASURED_EXPERIMENT_RESULTS.md](docs/MEASURED_EXPERIMENT_RESULTS.md).
