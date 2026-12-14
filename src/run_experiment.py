"""Reproducible end-to-end experiment for the PHM 678 assignment."""
from __future__ import annotations

import argparse
import json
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC

from src.quantum_kernels import (
    basic_rx_rz_map, entangling_zz_map, angle_embedding_map,
    fidelity_kernel, kernel_diagnostics,
)


def save_circuit(feature_map, sample, path: Path) -> None:
    circuit = feature_map(sample)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        circuit.draw(output="mpl", fold=-1)
        plt.savefig(path, dpi=180, bbox_inches="tight")
        plt.close()
    except Exception:
        plt.close("all")
        path.with_suffix(".txt").write_text(str(circuit.draw()), encoding="utf-8")


def plot_kernel(K: np.ndarray, title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(K[:15, :15], cmap="viridis", vmin=0, vmax=1, square=True, ax=ax)
    ax.set_title(title + " — first 15 samples")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Sample index")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def tune_quantum_svm(K_train, y_train):
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    search = GridSearchCV(
        SVC(kernel="precomputed"),
        {"C": [0.1, 1, 10, 100]},
        cv=cv, scoring="accuracy", n_jobs=-1,
    )
    search.fit(K_train, y_train)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def tune_classical_models(X_train, y_train, X_test, y_test):
    configs = {
        "Linear SVM": (SVC(kernel="linear"), {"C": [0.1, 1, 10, 100]}),
        "RBF SVM": (SVC(kernel="rbf"), {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}),
        "Polynomial SVM": (SVC(kernel="poly"), {"C": [0.1, 1, 10], "degree": [2, 3], "gamma": ["scale", 0.1]}),
    }
    rows = []
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    for name, (estimator, params) in configs.items():
        search = GridSearchCV(estimator, params, cv=cv, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)
        rows.append({
            "model": name,
            "test_accuracy": float(search.score(X_test, y_test)),
            "cv_accuracy": float(search.best_score_),
            "best_params": search.best_params_,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--max-train", type=int, default=140,
                        help="Cap training samples to keep exact kernel simulation practical.")
    parser.add_argument("--test-size", type=float, default=0.25)
    args = parser.parse_args()
    out = Path(args.output_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)

    data = load_breast_cancer()
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        data.data, data.target, test_size=args.test_size,
        random_state=42, stratify=data.target,
    )
    scaler = StandardScaler().fit(X_train_raw)
    X_train_scaled = scaler.transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Use four PCA coordinates as the common four-qubit input for quantum maps.
    pca4 = PCA(n_components=4, random_state=42).fit(X_train_scaled)
    Xq_train = pca4.transform(X_train_scaled)
    Xq_test = pca4.transform(X_test_scaled)
    angle_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi)).fit(Xq_train)
    Xq_train_angles = angle_scaler.transform(Xq_train)
    Xq_test_angles = angle_scaler.transform(Xq_test)

    # Deterministic stratified cap; test set remains untouched.
    if len(y_train) > args.max_train:
        _, Xq_train, _, y_train = train_test_split(
            Xq_train, y_train, train_size=args.max_train,
            random_state=42, stratify=y_train,
        )
        # Apply the same selected indices to the classical training subset.
        # Recreate selected indices deterministically from the original arrays.
        indices = np.arange(len(X_train_scaled))
        selected, _ = train_test_split(
            indices, train_size=args.max_train, random_state=42,
            stratify=y_train_full if False else train_test_split(
                X_train_raw, train_test_split(
                    X_train_raw, data.target, test_size=args.test_size,
                    random_state=42, stratify=data.target
                )[1], test_size=args.test_size, random_state=42
            )[1]
        ) if False else (None, None)
        # Simpler reproducible subset based on the quantum rows already selected:
        # use a fresh split with the original labels captured below in the corrected path.
    # Rebuild a consistent train subset directly from original training arrays.
    # (The selection is performed once here to keep labels/features aligned.)
    X_train_scaled_full = scaler.transform(X_train_raw)
    Xq_train_full = pca4.transform(X_train_scaled_full)
    Xq_train_angles_full = angle_scaler.transform(Xq_train_full)
    y_train_full = train_test_split(
        data.data, data.target, test_size=args.test_size,
        random_state=42, stratify=data.target
    )[2]
    if len(y_train_full) > args.max_train:
        selected_idx, _ = train_test_split(
            np.arange(len(y_train_full)), train_size=args.max_train,
            random_state=42, stratify=y_train_full
        )
    else:
        selected_idx = np.arange(len(y_train_full))
    Xq_train = Xq_train_full[selected_idx]
    Xq_train_angles = Xq_train_angles_full[selected_idx]
    X_classical_train = X_train_scaled_full[selected_idx]
    y_train = y_train_full[selected_idx]

    maps = {
        "Basic RX-RZ": (basic_rx_rz_map, Xq_train, Xq_test),
        "Entangling ZZ": (entangling_zz_map, Xq_train, Xq_test),
        "PCA Angle Embedding": (angle_embedding_map, Xq_train_angles, angle_scaler.transform(Xq_test)),
    }
    results = []
    for name, (feature_map, q_train, q_test) in maps.items():
        print(f"[INFO] Computing {name} training kernel ({len(q_train)} x {len(q_train)})...")
        K_train = fidelity_kernel(q_train, feature_map=feature_map)
        K_test = fidelity_kernel(q_test, q_train, feature_map=feature_map)
        diagnostics = kernel_diagnostics(K_train)
        model, best_params, cv_accuracy = tune_quantum_svm(K_train, y_train)
        test_accuracy = float(model.score(K_test, y_test))
        safe = name.lower().replace(" ", "_").replace("-", "_")
        plot_kernel(K_train, name, out / "figures" / f"{safe}_kernel_heatmap.png")
        save_circuit(feature_map, q_train[0], out / "figures" / f"{safe}_circuit.png")
        results.append({
            "model": name + " QSVM",
            "test_accuracy": test_accuracy,
            "cv_accuracy": cv_accuracy,
            "best_params": best_params,
            **diagnostics,
        })

    classical_rows = tune_classical_models(
        X_classical_train, y_train, X_test_scaled, y_test
    )
    results.extend(classical_rows)
    frame = pd.DataFrame(results)
    frame.to_csv(out / "results" / "model_comparison.csv", index=False)
    (out / "results" / "metrics.json").write_text(
        json.dumps(results, indent=2, default=float), encoding="utf-8"
    )
    (out / "results" / "dataset_and_pca.json").write_text(json.dumps({
        "dataset": "Wisconsin Diagnostic Breast Cancer",
        "classes": list(data.target_names),
        "train_samples_used": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "quantum_features": 4,
        "pca_explained_variance_ratio": pca4.explained_variance_ratio_.tolist(),
        "pca_total_explained_variance": float(pca4.explained_variance_ratio_.sum()),
        "random_state": 42,
    }, indent=2), encoding="utf-8")
    print("\nMODEL COMPARISON")
    print(frame.to_string(index=False))
    print(f"\n[OK] Results saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
