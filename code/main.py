import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from sklearn.decomposition import PCA

SEED = 42
np.random.seed(SEED)

MODEL_DISPLAY = {
    "baseline": "Distance-Weighted KNN",
    "distance": "Entropy-Aware KNN",
    "entropy": "Baseline Vanilla KNN",
}

OUTPUT_DIR = "outputs"

def ensure_output_dir(path: str = OUTPUT_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def save_figure(fig: plt.Figure, filename: str, output_dir: str = OUTPUT_DIR, dpi: int = 300):
    ensure_output_dir(output_dir)
    out_path = os.path.join(output_dir, filename)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def load_iris_from_library() -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    iris = load_iris()
    X = iris.data.astype(float)
    y = iris.target.astype(int)
    class_names = iris.target_names.tolist()
    feature_names = list(iris.feature_names)
    return X, y, class_names, feature_names

def shannon_entropy(prob: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(prob, eps, 1.0)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())

@dataclass
class EntropyAwareKNNConfig:
    k_pred: int = 11
    k_entropy: int = 11
    alpha: float = 2.0
    eps: float = 1e-9

class EntropyAwareKNN:
    def __init__(self, config: EntropyAwareKNNConfig):
        self.cfg = config
        self.scaler = StandardScaler()
        self.X_train_ = None
        self.y_train_ = None
        self.class_names_ = None
        self.reliability_ = None
        self.nn_pred_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = self.scaler.fit_transform(X)
        self.X_train_ = Xs
        self.y_train_ = y.astype(int)
        classes = np.unique(self.y_train_)
        self.class_names_ = classes.tolist()
        C = len(classes)

        kE = max(1, int(self.cfg.k_entropy))
        nnE = NearestNeighbors(n_neighbors=min(kE + 1, len(Xs)), metric="euclidean")
        nnE.fit(Xs)
        _, idxs = nnE.kneighbors(Xs, return_distance=True)

        reliability = np.zeros(len(Xs), dtype=float)
        Hmax = math.log(C) if C > 1 else 1.0

        for i in range(len(Xs)):
            neigh = idxs[i]
            neigh = neigh[neigh != i]
            neigh = neigh[:kE]
            labels = self.y_train_[neigh]
            counts = np.bincount(labels, minlength=C).astype(float)
            prob = counts / counts.sum()
            H = shannon_entropy(prob)
            Hn = H / Hmax if Hmax > 0 else 0.0
            reliability[i] = math.exp(-self.cfg.alpha * Hn)

        self.reliability_ = reliability

        kP = max(1, int(self.cfg.k_pred))
        self.nn_pred_ = NearestNeighbors(n_neighbors=min(kP, len(Xs)), metric="euclidean")
        self.nn_pred_.fit(Xs)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        dists, idxs = self.nn_pred_.kneighbors(Xs, return_distance=True)
        C = len(self.class_names_)
        proba = np.zeros((len(Xs), C), dtype=float)

        for i in range(len(Xs)):
            neigh_idx = idxs[i]
            neigh_dist = dists[i]
            dist_w = 1.0 / (neigh_dist + self.cfg.eps)
            rel_w = self.reliability_[neigh_idx]
            w = dist_w * rel_w

            for j, wj in zip(neigh_idx, w):
                cls = self.y_train_[j]
                proba[i, cls] += wj

            s = proba[i].sum()
            if s > 0:
                proba[i] /= s
            else:
                proba[i] = 1.0 / C

        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

def print_metrics_table(title: str, metrics: Dict[str, float]):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for k, v in metrics.items():
        print(f"{k:18s}: {v:.4f}")

def plot_confusion(y_true, y_pred, class_names, title, filename: str):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots()
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(title)
    save_figure(fig, filename)

def plot_roc_ovr(y_true: np.ndarray, proba: np.ndarray, class_names: List[str], title: str, filename: str):
    classes = list(range(len(class_names)))
    y_bin = label_binarize(y_true, classes=classes)

    fig, ax = plt.subplots()
    for c, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, c], proba[:, c])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title} ROC (OvR)")
    ax.legend()
    save_figure(fig, filename)

def plot_roc_compare_models(
    y_true: np.ndarray,
    proba_by_model: Dict[str, np.ndarray],
    class_names: List[str],
    title_prefix: str,
    filename_prefix: str,
):
    classes = list(range(len(class_names)))
    y_bin = label_binarize(y_true, classes=classes)

    for c, cls_name in enumerate(class_names):
        fig, ax = plt.subplots()

        for model_name, proba in proba_by_model.items():
            fpr, tpr, _ = roc_curve(y_bin[:, c], proba[:, c])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"{model_name} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{title_prefix} ROC Comparison (OvR) — class: {cls_name}")
        ax.legend()
        safe_name = cls_name.replace(" ", "_").replace("/", "_")
        save_figure(fig, f"{filename_prefix}_roc_compare_{safe_name}.png")

def plot_reliability_hist(reliability: np.ndarray, title: str, filename: str):
    fig, ax = plt.subplots()
    ax.hist(reliability, bins=20)
    ax.set_title(title)
    ax.set_xlabel("Reliability weight")
    ax.set_ylabel("Count")
    save_figure(fig, filename)

def tune_entropy_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_pred_grid: List[int],
    k_entropy_grid: List[int],
    alpha_grid: List[float],
    n_splits: int = 5,
) -> Tuple[EntropyAwareKNNConfig, pd.DataFrame]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    rows = []
    best_cfg = None
    best_score = -1.0

    for k_pred in k_pred_grid:
        for k_entropy in k_entropy_grid:
            for alpha in alpha_grid:
                cfg = EntropyAwareKNNConfig(k_pred=k_pred, k_entropy=k_entropy, alpha=alpha)
                fold_scores = []

                for tr_idx, va_idx in skf.split(X_train, y_train):
                    Xtr, Xva = X_train[tr_idx], X_train[va_idx]
                    ytr, yva = y_train[tr_idx], y_train[va_idx]

                    model = EntropyAwareKNN(cfg).fit(Xtr, ytr)
                    yhat = model.predict(Xva)
                    fold_scores.append(f1_score(yva, yhat, average="macro", zero_division=0))

                mean_f1 = float(np.mean(fold_scores))
                rows.append({"k_pred": k_pred, "k_entropy": k_entropy, "alpha": alpha, "cv_f1_macro": mean_f1})

                if mean_f1 > best_score:
                    best_score = mean_f1
                    best_cfg = cfg

    df = pd.DataFrame(rows).sort_values("cv_f1_macro", ascending=False).reset_index(drop=True)
    return best_cfg, df

def plot_decision_boundaries_pca(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    class_names: List[str],
    title_prefix: str,
):
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)

    pca = PCA(n_components=2, random_state=SEED)
    Xtr_2 = pca.fit_transform(Xtr_s)
    Xte_2 = pca.transform(Xte_s)

    x_min, x_max = Xtr_2[:, 0].min() - 1.0, Xtr_2[:, 0].max() + 1.0
    y_min, y_max = Xtr_2[:, 1].min() - 1.0, Xtr_2[:, 1].max() + 1.0
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
    grid_2 = np.c_[xx.ravel(), yy.ravel()]

    knn = KNeighborsClassifier(n_neighbors=11, weights="uniform")
    knn.fit(Xtr_2, y_train)
    Z = knn.predict(grid_2).reshape(xx.shape)

    fig, ax = plt.subplots()
    ax.contourf(xx, yy, Z, alpha=0.25)
    for c in range(len(class_names)):
        ax.scatter(Xtr_2[y_train == c, 0], Xtr_2[y_train == c, 1], label=f"Train {class_names[c]}", s=20)
    ax.scatter(Xte_2[:, 0], Xte_2[:, 1], c=y_test, marker="x", s=40)
    ax.set_title(f"{title_prefix} {MODEL_DISPLAY['baseline']} decision regions (PCA-2D)")
    ax.legend()
    save_figure(fig, "decision_regions_baseline_pca2d.png")

    eknn = EntropyAwareKNN(EntropyAwareKNNConfig(k_pred=11, k_entropy=11, alpha=2.0)).fit(Xtr_2, y_train)
    Z2 = eknn.predict(grid_2).reshape(xx.shape)

    fig, ax = plt.subplots()
    ax.contourf(xx, yy, Z2, alpha=0.25)

    rel = eknn.reliability_
    rel_scaled = 20 + 120 * (rel - rel.min()) / (rel.max() - rel.min() + 1e-12)
    for c in range(len(class_names)):
        idx = (y_train == c)
        ax.scatter(Xtr_2[idx, 0], Xtr_2[idx, 1], s=rel_scaled[idx], label=f"Train {class_names[c]}")
    ax.scatter(Xte_2[:, 0], Xte_2[:, 1], c=y_test, marker="x", s=40)
    ax.set_title(f"{title_prefix} {MODEL_DISPLAY['entropy']} decision regions (PCA-2D)")
    ax.legend()
    save_figure(fig, "decision_regions_entropyaware_pca2d.png")

def main():
    ensure_output_dir(OUTPUT_DIR)

    X, y, class_names, feature_names = load_iris_from_library()
    print("Loaded dataset (from sklearn.datasets.load_iris):")
    print("  X shape:", X.shape)
    print("  Classes:", class_names)
    print("  Features:", feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    baseline_k = 11

    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=baseline_k, weights="uniform")),
    ])
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)
    proba_base = baseline.predict_proba(X_test)

    base_metrics = compute_metrics(y_test, y_pred_base)
    print_metrics_table(f"{MODEL_DISPLAY['baseline']} (k={baseline_k})", base_metrics)
    print("\nClassification report:\n", classification_report(y_test, y_pred_base, target_names=class_names, zero_division=0))
    plot_confusion(y_test, y_pred_base, class_names, f"{MODEL_DISPLAY['baseline']} Confusion Matrix (k={baseline_k})",
                   "confusion_distanceweighted.png")

    weighted_ref = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=baseline_k, weights="distance")),
    ])
    weighted_ref.fit(X_train, y_train)
    y_pred_w = weighted_ref.predict(X_test)
    proba_w = weighted_ref.predict_proba(X_test)

    w_metrics = compute_metrics(y_test, y_pred_w)
    print_metrics_table(f"{MODEL_DISPLAY['distance']} (k={baseline_k})", w_metrics)
    print("\nClassification report:\n", classification_report(y_test, y_pred_w, target_names=class_names, zero_division=0))
    plot_confusion(y_test, y_pred_w, class_names, f"{MODEL_DISPLAY['distance']} Confusion Matrix (k={baseline_k})",
                   "confusion_entropyaware.png")

    k_pred_grid = [1, 3, 5, 7, 9, 11, 13, 15]
    k_entropy_grid = [3, 5, 7, 9, 11, 13, 15]
    alpha_grid = [0.5, 1.0, 2.0, 4.0]

    best_cfg, tuning_df = tune_entropy_knn(X_train, y_train, k_pred_grid, k_entropy_grid, alpha_grid, n_splits=5)
    print("\nBest Entropy-Aware config found (by CV macro-F1 on train split):", best_cfg)
    print("\nTop 10 tuned settings:")
    print(tuning_df.head(10).to_string(index=False))
    tuning_df.to_csv(os.path.join(OUTPUT_DIR, "tuning_results.csv"), index=False)

    eknn = EntropyAwareKNN(best_cfg).fit(X_train, y_train)
    y_pred_e = eknn.predict(X_test)
    proba_e = eknn.predict_proba(X_test)

    e_metrics = compute_metrics(y_test, y_pred_e)
    print_metrics_table(f"{MODEL_DISPLAY['entropy']} (final, tuned)", e_metrics)
    print("\nClassification report:\n", classification_report(y_test, y_pred_e, target_names=class_names, zero_division=0))
    plot_confusion(y_test, y_pred_e, class_names, f"{MODEL_DISPLAY['entropy']} Confusion Matrix (tuned)",
                   "confusion_vanilla.png")

    plot_roc_ovr(y_test, proba_base, class_names, MODEL_DISPLAY["baseline"], "roc_distanceweighted.png")
    plot_roc_ovr(y_test, proba_w, class_names, MODEL_DISPLAY["distance"], "roc_entropyaware.png")
    plot_roc_ovr(y_test, proba_e, class_names, MODEL_DISPLAY["entropy"], "roc_vanilla.png")

    plot_roc_compare_models(
        y_test,
        {
            MODEL_DISPLAY["baseline"]: proba_base,
            MODEL_DISPLAY["distance"]: proba_w,
            MODEL_DISPLAY["entropy"]: proba_e,
        },
        class_names,
        "Iris",
        "iris",
    )

    plot_reliability_hist(eknn.reliability_, f"{MODEL_DISPLAY['entropy']}: Training-sample reliability distribution",
                          "reliability_hist.png")

    compare_df = pd.DataFrame([
        {"model": f"{MODEL_DISPLAY['baseline']} (k={baseline_k})", **base_metrics},
        {"model": f"{MODEL_DISPLAY['distance']} (k={baseline_k})", **w_metrics},
        {"model": f"{MODEL_DISPLAY['entropy']} (tuned)", **e_metrics},
    ])
    print("\n" + "=" * 80)
    print("Metric comparison (higher is better):")
    print("=" * 80)
    print(compare_df.to_string(index=False))
    compare_df.to_csv(os.path.join(OUTPUT_DIR, "metric_comparison.csv"), index=False)

    plot_decision_boundaries_pca(X_train, y_train, X_test, y_test, class_names, "Iris")

    print(f"\nSaved figures and tables to: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()