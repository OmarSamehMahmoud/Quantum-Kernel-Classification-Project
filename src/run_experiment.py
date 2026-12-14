"""Reproducible end-to-end experiment for the PHM 678 assignment."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from src.quantum_kernels import (basic_rx_rz_map, entangling_zz_map, angle_embedding_map,
                                 fidelity_kernel, kernel_diagnostics)


def save_circuit(feature_map, sample, path):
    circuit = feature_map(sample)
    try:
        circuit.draw(output="mpl", fold=-1)
        plt.savefig(path, dpi=180, bbox_inches="tight")
        plt.close()
    except Exception:
        plt.close("all")
        path.with_suffix(".txt").write_text(str(circuit.draw()), encoding="utf-8")


def plot_kernel(K, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(K[:15, :15], cmap="viridis", vmin=0, vmax=1, square=True, ax=ax)
    ax.set(title=title + " — first 15 samples", xlabel="Sample index", ylabel="Sample index")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_confusion(y_true, y_pred, class_names, title, path):
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set(title=title, xlabel="Predicted label", ylabel="True label")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return matrix.tolist()


def plot_model_comparison(results, path):
    """Plot held-out accuracy and macro-F1 side by side for all models."""
    names = [row["model"] for row in results]
    accuracy = [row["test_accuracy"] for row in results]
    macro_f1 = [row["f1_macro"] for row in results]
    positions = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(positions - width / 2, accuracy, width, label="Test accuracy")
    ax.bar(positions + width / 2, macro_f1, width, label="Macro F1")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Held-out model comparison")
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=22, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def evaluate_predictions(y_true, y_pred):
    """Return complementary held-out metrics for binary or multiclass classification."""
    return {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def quantum_preprocess(X_fit, X_transform, angle_encoding=False, random_state=42):
    """Fit every quantum preprocessing stage on X_fit only."""
    scaler = StandardScaler().fit(X_fit)
    fit_scaled = scaler.transform(X_fit)
    transform_scaled = scaler.transform(X_transform)
    pca = PCA(n_components=4, random_state=random_state).fit(fit_scaled)
    fit_features = pca.transform(fit_scaled)
    transform_features = pca.transform(transform_scaled)
    if angle_encoding:
        angle_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi)).fit(fit_features)
        fit_features = angle_scaler.transform(fit_features)
        transform_features = angle_scaler.transform(transform_features)
    return fit_features, transform_features, pca


def tune_quantum_svm(X_raw, y_train, feature_map, angle_encoding=False, random_state=42):
    """Tune C with fold-local scaling, PCA, angle scaling, and kernel construction."""
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state)
    candidates = [0.1, 1, 10, 100]
    fold_kernel_blocks = []
    for train_idx, valid_idx in cv.split(X_raw, y_train):
        X_fit, X_valid = X_raw[train_idx], X_raw[valid_idx]
        q_fit, q_valid, _ = quantum_preprocess(X_fit, X_valid, angle_encoding, random_state)
        K_fit = fidelity_kernel(q_fit, feature_map=feature_map)
        K_valid = fidelity_kernel(q_valid, q_fit, feature_map=feature_map)
        fold_kernel_blocks.append((K_fit, K_valid, y_train[train_idx], y_train[valid_idx]))
    scores = {}
    for C in candidates:
        fold_scores = []
        for K_fit, K_valid, y_fit, y_valid in fold_kernel_blocks:
            model = SVC(kernel="precomputed", C=C).fit(K_fit, y_fit)
            fold_scores.append(model.score(K_valid, y_valid))
        scores[C] = float(np.mean(fold_scores))
    best_C = max(candidates, key=lambda value: scores[value])
    return {"C": best_C}, scores[best_C], scores


def tune_classical_models(X_train, y_train, X_test, random_state=42):
    configs = {
        "Linear SVM": (SVC(kernel="linear"), {"svc__C": [0.1, 1, 10, 100]}),
        "RBF SVM": (SVC(kernel="rbf"), {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]}),
        "Polynomial SVM": (SVC(kernel="poly"), {"svc__C": [0.1, 1, 10], "svc__degree": [2, 3], "svc__gamma": ["scale", 0.1]}),
    }
    rows, cv = [], StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state)
    for name, (estimator, params) in configs.items():
        pipeline = Pipeline([("scaler", StandardScaler()), ("svc", estimator)])
        search = GridSearchCV(pipeline, params, cv=cv, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)
        rows.append({"model": name, "cv_accuracy": float(search.best_score_),
                     "best_params": search.best_params_,
                     "test_predictions": search.predict(X_test).tolist()})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--max-train", type=int, default=140)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    args = parser.parse_args()
    if args.max_train < 16:
        parser.error("--max-train must be at least 16 for four-fold stratified CV")
    if not 0.1 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.1 and 0.5")
    out = Path(args.output_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)

    data = load_breast_cancer()
    X_train_raw, X_test_raw, y_train_all, y_test = train_test_split(
        data.data, data.target, test_size=args.test_size, random_state=args.random_state, stratify=data.target)
    if len(y_train_all) > args.max_train:
        selected_idx, _ = train_test_split(np.arange(len(y_train_all)), train_size=args.max_train,
                                           random_state=args.random_state, stratify=y_train_all)
    else:
        selected_idx = np.arange(len(y_train_all))
    y_train = y_train_all[selected_idx]
    X_classical_train = X_train_raw[selected_idx]
    X_quantum_train_raw = X_train_raw[selected_idx]

    maps = {
        "Basic RX-RZ": (basic_rx_rz_map, False),
        "Entangling ZZ": (entangling_zz_map, False),
        "PCA Angle Embedding": (angle_embedding_map, True),
    }
    results, pca_metadata = [], {}
    for name, (feature_map, angle_encoding) in maps.items():
        print(f"[INFO] Computing {name} kernels...")
        q_train, q_test, pca4 = quantum_preprocess(X_quantum_train_raw, X_test_raw, angle_encoding, args.random_state)
        K_train = fidelity_kernel(q_train, feature_map=feature_map)
        K_test = fidelity_kernel(q_test, q_train, feature_map=feature_map)
        diagnostics = kernel_diagnostics(K_train)
        best_params, cv_accuracy, cv_scores = tune_quantum_svm(
            X_quantum_train_raw, y_train, feature_map, angle_encoding, args.random_state)
        model = SVC(kernel="precomputed", C=best_params["C"]).fit(K_train, y_train)
        pca_metadata[name] = {
            "explained_variance_ratio": pca4.explained_variance_ratio_.tolist(),
            "total_explained_variance": float(pca4.explained_variance_ratio_.sum()),
            "cv_scores_by_C": {str(k): v for k, v in cv_scores.items()},
        }
        safe = name.lower().replace(" ", "_").replace("-", "_")
        plot_kernel(K_train, name, out / "figures" / f"{safe}_kernel_heatmap.png")
        for sample_idx in range(min(3, len(q_train))):
            save_circuit(feature_map, q_train[sample_idx],
                         out / "figures" / f"{safe}_circuit_sample_{sample_idx + 1}.png")
        y_pred = model.predict(K_test)
        results.append({"model": name + " QSVM", "cv_accuracy": cv_accuracy,
                        "best_params": best_params, "test_predictions": y_pred.tolist(), **diagnostics})

    results.extend(tune_classical_models(X_classical_train, y_train, X_test_raw, args.random_state))
    for row in results:
        predictions = np.asarray(row["test_predictions"])
        row.update(evaluate_predictions(y_test, predictions))
        safe = row["model"].lower().replace(" ", "_").replace("-", "_")
        row["confusion_matrix"] = plot_confusion(
            y_test, predictions, data.target_names, row["model"],
            out / "figures" / f"{safe}_confusion_matrix.png")

    plot_model_comparison(results, out / "figures" / "model_performance_comparison.png")
    frame = pd.DataFrame(results)
    frame.to_csv(out / "results" / "model_comparison.csv", index=False)
    (out / "results" / "metrics.json").write_text(
        json.dumps(results, indent=2, default=float), encoding="utf-8")
    (out / "results" / "dataset_and_pca.json").write_text(json.dumps({
        "dataset": "Wisconsin Diagnostic Breast Cancer", "classes": list(data.target_names),
        "train_samples_used": int(len(y_train)), "test_samples": int(len(y_test)),
        "quantum_features": 4, "pca_by_quantum_model": pca_metadata, "random_state": args.random_state
    }, indent=2), encoding="utf-8")

    report_lines = [
        "# Experiment Results", "",
        "Measured results generated by this run; no metric values are hard-coded.", "",
        "| Model | CV accuracy | Test accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Best parameters |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        report_lines.append(
            f"| {row['model']} | {row['cv_accuracy']:.4f} | {row['test_accuracy']:.4f} | "
            f"{row['balanced_accuracy']:.4f} | {row['f1_macro']:.4f} | {row['f1_weighted']:.4f} | "
            f"{json.dumps(row['best_params'], sort_keys=True)} |")
    report_lines += ["", "## Full held-out metrics", "",
                     "| Model | Precision (macro) | Recall (macro) | F1 (macro) | Precision (weighted) | Recall (weighted) | F1 (weighted) |",
                     "|---|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        report_lines.append(
            f"| {row['model']} | {row['precision_macro']:.4f} | {row['recall_macro']:.4f} | "
            f"{row['f1_macro']:.4f} | {row['precision_weighted']:.4f} | "
            f"{row['recall_weighted']:.4f} | {row['f1_weighted']:.4f} |")
    report_lines += ["", "## Confusion matrices", "",
                     "PNG confusion-matrix plots for every model are saved in the figures directory.", "",
                     "## Quantum kernel validation", ""]
    for row in results:
        if "minimum_eigenvalue" in row:
            report_lines.append(
                f"- **{row['model']}**: symmetry error {row['symmetry_max_abs_error']:.3e}; "
                f"diagonal error {row['diagonal_max_abs_error']:.3e}; "
                f"minimum eigenvalue {row['minimum_eigenvalue']:.3e}.")
    report_lines += [
        "", "## Heatmap interpretation", "",
        "- The diagonal should be 1 because each normalized quantum state has unit fidelity with itself.",
        "- Large off-diagonal entries indicate samples mapped to similar quantum states; small values indicate lower overlap.",
        "- Entanglement changes the geometry but does not guarantee higher accuracy.",
        "", "## Comparison notes", "",
        "- Part 4 compares both quantum feature maps with linear, RBF, and polynomial classical SVMs.",
        "- Part 5 is PCA followed by angle encoding. Compare its held-out accuracy with Part 4.",
        "- A better score on one dataset is not, by itself, evidence of quantum advantage.",
        "", "## Protocol", "",
        f"- Dataset: Wisconsin Diagnostic Breast Cancer; {len(y_train)} training and {len(y_test)} held-out test samples.",
        f"- Stratified split; random seed {args.random_state}; four-fold stratified cross-validation.",
        "- Classical scaling and all quantum preprocessing (standardization, PCA, and angle scaling) are fitted inside each CV fold; final quantum preprocessing is refitted on the selected training subset only.",
        "- Exact statevector simulation; quantum training subset is capped by --max-train.",
        "- The held-out test partition is used once for final metrics, not for hyperparameter selection.",
    ]
    (out / "results" / "experiment_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8")
    print("\nMODEL COMPARISON\n", frame.drop(columns=["test_predictions", "confusion_matrix"], errors="ignore").to_string(index=False))
    print(f"\n[OK] Results saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
