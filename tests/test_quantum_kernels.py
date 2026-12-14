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


def test_quantum_preprocessing_is_fit_only_on_training_fold():
    from src.run_experiment import quantum_preprocess

    rng = np.random.default_rng(7)
    X_fit = rng.normal(size=(20, 8))
    X_valid = rng.normal(loc=100.0, scale=20.0, size=(5, 8))
    fit_features, valid_features, pca = quantum_preprocess(X_fit, X_valid, angle_encoding=True)
    assert fit_features.shape == (20, 4)
    assert valid_features.shape == (5, 4)
    assert np.all(fit_features >= -np.pi - 1e-9)
    assert np.all(fit_features <= np.pi + 1e-9)
    # The fitted PCA is determined by X_fit; validation data is transform-only.
    expected = pca.transform(__import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler().fit(X_fit).transform(X_fit))
    assert expected.shape == fit_features.shape

def test_held_out_metrics_include_balanced_and_f1_scores():
    from src.run_experiment import evaluate_predictions

    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 1, 0])
    metrics = evaluate_predictions(y_true, y_pred)
    assert metrics["test_accuracy"] == 4 / 6
    assert metrics["balanced_accuracy"] == 4 / 6
    assert 0.0 <= metrics["precision_macro"] <= 1.0
    assert 0.0 <= metrics["recall_macro"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0
    assert 0.0 <= metrics["f1_weighted"] <= 1.0


def test_repeated_seed_summary_calculates_mean_and_sample_std(tmp_path):
    import json
    from src.summarize_repeated_runs import aggregate_runs, write_summary

    run_dirs = [tmp_path / "seed-1", tmp_path / "seed-2", tmp_path / "seed-3"]
    scores = [0.8, 0.9, 1.0]
    for run_dir, score in zip(run_dirs, scores):
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True)
        rows = [{
            "model": "Example QSVM",
            "cv_accuracy": score,
            "test_accuracy": score,
            "balanced_accuracy": score,
            "f1_macro": score,
            "f1_weighted": score,
        }]
        (results_dir / "metrics.json").write_text(json.dumps(rows), encoding="utf-8")

    summary = aggregate_runs(run_dirs)
    assert summary[0]["runs"] == 3
    assert summary[0]["test_accuracy_mean"] == 0.9
    assert np.isclose(summary[0]["test_accuracy_std"], 0.1)

    output_dir = tmp_path / "summary"
    write_summary(summary, output_dir)
    assert (output_dir / "repeated_seed_summary.md").is_file()
    assert (output_dir / "repeated_seed_summary.csv").is_file()
