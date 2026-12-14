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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from src.quantum_kernels import basic_rx_rz_map, entangling_zz_map, angle_embedding_map, fidelity_kernel, kernel_diagnostics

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

def tune_quantum_svm(K_train, y_train):
    # Precomputed kernels need fold-specific train/train and validation/train blocks.
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    candidates = [0.1, 1, 10, 100]
    scores = {}
    for C in candidates:
        fold_scores = []
        for train_idx, valid_idx in cv.split(K_train, y_train):
            K_fit = K_train[np.ix_(train_idx, train_idx)]
            K_valid = K_train[np.ix_(valid_idx, train_idx)]
            model = SVC(kernel="precomputed", C=C).fit(K_fit, y_train[train_idx])
            fold_scores.append(model.score(K_valid, y_train[valid_idx]))
        scores[C] = float(np.mean(fold_scores))
    best_C = max(candidates, key=lambda value: scores[value])
    final_model = SVC(kernel="precomputed", C=best_C).fit(K_train, y_train)
    return final_model, {"C": best_C}, scores[best_C]

def tune_classical_models(X_train, y_train, X_test, y_test):
    configs = {
        "Linear SVM": (SVC(kernel="linear"), {"svc__C": [0.1, 1, 10, 100]}),
        "RBF SVM": (SVC(kernel="rbf"), {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1]}),
        "Polynomial SVM": (SVC(kernel="poly"), {"svc__C": [0.1, 1, 10], "svc__degree": [2, 3], "svc__gamma": ["scale", 0.1]}),
    }
    rows, cv = [], StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    for name, (estimator, params) in configs.items():
        # Fit scaling inside each CV fold to prevent validation-fold preprocessing leakage.
        pipeline = Pipeline([("scaler", StandardScaler()), ("svc", estimator)])
        search = GridSearchCV(pipeline, params, cv=cv, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)
        rows.append({"model": name, "test_accuracy": float(search.score(X_test, y_test)),
                     "cv_accuracy": float(search.best_score_), "best_params": search.best_params_})
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--max-train", type=int, default=140)
    parser.add_argument("--test-size", type=float, default=0.25)
    args = parser.parse_args()
    out = Path(args.output_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)

    data = load_breast_cancer()
    X_train_raw, X_test_raw, y_train_all, y_test = train_test_split(
        data.data, data.target, test_size=args.test_size, random_state=42, stratify=data.target)
    scaler = StandardScaler().fit(X_train_raw)
    X_train_scaled, X_test_scaled = scaler.transform(X_train_raw), scaler.transform(X_test_raw)

    # Four PCA coordinates keep the statevector simulation practical (four qubits).
    pca4 = PCA(n_components=4, random_state=42).fit(X_train_scaled)
    Xq_train_all, Xq_test = pca4.transform(X_train_scaled), pca4.transform(X_test_scaled)
    angle_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi)).fit(Xq_train_all)
    Xq_train_angles_all = angle_scaler.transform(Xq_train_all)
    Xq_test_angles = angle_scaler.transform(Xq_test)

    # Use one stratified index selection for every model; test data stays untouched.
    if len(y_train_all) > args.max_train:
        selected_idx, _ = train_test_split(np.arange(len(y_train_all)), train_size=args.max_train,
                                           random_state=42, stratify=y_train_all)
    else:
        selected_idx = np.arange(len(y_train_all))
    y_train = y_train_all[selected_idx]
    X_classical_train = X_train_raw[selected_idx]
    Xq_train = Xq_train_all[selected_idx]
    Xq_train_angles = Xq_train_angles_all[selected_idx]

    maps = {
        "Basic RX-RZ": (basic_rx_rz_map, Xq_train, Xq_test),
        "Entangling ZZ": (entangling_zz_map, Xq_train, Xq_test),
        "PCA Angle Embedding": (angle_embedding_map, Xq_train_angles, Xq_test_angles),
    }
    results = []
    for name, (feature_map, q_train, q_test) in maps.items():
        print(f"[INFO] Computing {name} kernels...")
        K_train = fidelity_kernel(q_train, feature_map=feature_map)
        K_test = fidelity_kernel(q_test, q_train, feature_map=feature_map)
        diagnostics = kernel_diagnostics(K_train)
        model, best_params, cv_accuracy = tune_quantum_svm(K_train, y_train)
        safe = name.lower().replace(" ", "_").replace("-", "_")
        plot_kernel(K_train, name, out / "figures" / f"{safe}_kernel_heatmap.png")
        # Save multiple representative circuits as requested in Part 2.
        for sample_idx in range(min(3, len(q_train))):
            save_circuit(feature_map, q_train[sample_idx],
                         out / "figures" / f"{safe}_circuit_sample_{sample_idx + 1}.png")
        y_pred = model.predict(K_test)
        results.append({"model": name + " QSVM", "test_accuracy": float(model.score(K_test, y_test)),
                        "cv_accuracy": cv_accuracy, "best_params": best_params,
                        "test_predictions": y_pred.tolist(), **diagnostics})

    results.extend(tune_classical_models(X_classical_train, y_train, X_test_raw, y_test))
    frame = pd.DataFrame(results)
    frame.to_csv(out / "results" / "model_comparison.csv", index=False)
    (out / "results" / "metrics.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    (out / "results" / "dataset_and_pca.json").write_text(json.dumps({
        "dataset": "Wisconsin Diagnostic Breast Cancer", "classes": list(data.target_names),
        "train_samples_used": int(len(y_train)), "test_samples": int(len(y_test)), "quantum_features": 4,
        "pca_explained_variance_ratio": pca4.explained_variance_ratio_.tolist(),
        "pca_total_explained_variance": float(pca4.explained_variance_ratio_.sum()), "random_state": 42
    }, indent=2), encoding="utf-8")
    report_lines = [
        "# Experiment Results", "",
        "Measured results generated by this run; no accuracy values are hard-coded.", "",
        "| Model | CV accuracy | Test accuracy | Best parameters |",
        "|---|---:|---:|---|",
    ]
    for row in results:
        report_lines.append(
            f"| {row['model']} | {row['cv_accuracy']:.4f} | {row['test_accuracy']:.4f} | "
            f"{json.dumps(row['best_params'], sort_keys=True)} |"
        )
    report_lines += ["", "## Quantum kernel validation", ""]
    for row in results:
        if "minimum_eigenvalue" in row:
            report_lines.append(
                f"- **{row['model']}**: symmetry error {row['symmetry_max_abs_error']:.3e}; "
                f"diagonal error {row['diagonal_max_abs_error']:.3e}; "
                f"minimum eigenvalue {row['minimum_eigenvalue']:.3e}."
            )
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
        "- Stratified split; random seed 42; four-fold stratified cross-validation.",
        "- Classical SVM scaling is fitted inside each CV fold; quantum standardization/PCA/angle scaling are fitted on the training partition only (before CV).",
        "- Exact statevector simulation; quantum training subset is capped by --max-train.",
    ]
    (out / "results" / "experiment_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print("\nMODEL COMPARISON\n", frame.drop(columns=["test_predictions"], errors="ignore").to_string(index=False))
    print(f"\n[OK] Results saved to: {out.resolve()}")

if __name__ == "__main__":
    main()
