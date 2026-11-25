"""Model training and evaluation for tabular classification."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def train_and_evaluate(X_train, X_test, y_train, y_test, preprocessor, models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    }

    is_binary = len(np.unique(y_train)) == 2
    avg = "binary" if is_binary else "weighted"
    results = {}
    best_name = None
    best_f1 = -1.0
    best_pipeline = None
    best_preds = None

    for name, est in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average=avg, zero_division=0))
        rec = float(recall_score(y_test, preds, average=avg, zero_division=0))
        f1 = float(f1_score(y_test, preds, average=avg, zero_division=0))
        entry = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if is_binary and hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(X_test)[:, 1]
            entry["roc_auc"] = round(float(roc_auc_score(y_test, probs)), 4)
        results[name] = entry
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipeline = pipe
            best_preds = preds

    joblib.dump(best_pipeline, models_dir / "best_model.joblib")

    # Figure 1: Model F1 Comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    scores = [results[n]["f1"] for n in names]
    ax.bar(names, scores, color=["#64748b", "#0ea5e9", "#2563eb"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Score")
    ax.set_title("Classification Model Comparison (Test F1)")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 2: Confusion Matrix
    cm = confusion_matrix(y_test, best_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix ({best_name})")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return {"best_model": best_name, "models": results}
