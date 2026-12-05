"""Step 7: Baseline Model Training (TF-IDF + Logistic Regression vs. Linear SVM).

Neirah Tech Solution — Customer Support Intelligence

Trains and compares two classical text-classification baselines on the Step 6
group-aware splits for all three intake-time tasks:
1. Category (``Ticket_Category``: verified Billing vs. Technical subset)
2. Sentiment (``Sentiment``: CSAT-proxy Negative / Neutral / Positive)
3. Priority (``Ticket_Priority``: Low / Medium / High / Critical)

IMPORTANT:
- Fits vectorizers and classifiers strictly on ``*_train.csv``.
- Evaluates and selects models strictly on ``*_validation.csv`` using Macro F1.
- Never loads or touches ``*_test.csv``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures" / "step_07"

RESULTS_CSV_PATH = REPORTS_DIR / "step_07_validation_results.csv"
REPORT_MD_PATH = REPORTS_DIR / "step_07_validation_report.md"
SUMMARY_JSON_PATH = REPORTS_DIR / "step_07_model_summary.json"

TASKS: dict[str, dict[str, Any]] = {
    "category": {
        "target_col": "Ticket_Category",
        "labels": ["Billing", "Technical"],
        "limitation": "Trained only on approved Billing vs. Technical subset (NEEDS_REVIEW excluded).",
    },
    "sentiment": {
        "target_col": "Sentiment",
        "labels": ["Negative", "Neutral", "Positive"],
        "limitation": "Labels are post-resolution CSAT proxies, not human-annotated linguistic sentiment.",
    },
    "priority": {
        "target_col": "Ticket_Priority",
        "labels": ["Low", "Medium", "High", "Critical"],
        "limitation": "Original dataset priority labels (conflicting text-group records excluded in Step 5).",
    },
}

TFIDF_PARAMS = {
    "lowercase": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
}


def df_to_md(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a GitHub-flavored markdown table."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [
            ("NaN" if pd.isna(v) else str(v)).replace("\n", " ").replace("|", "\\|")
            for v in row
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def load_task_data(task: str, target_col: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load ONLY train and validation splits for a task; never touch test."""
    train_path = SPLITS_DIR / f"{task}_train.csv"
    val_path = SPLITS_DIR / f"{task}_validation.csv"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Missing train/validation split for task '{task}'.")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    for split_name, d in [("train", df_train), ("validation", df_val)]:
        if "text" not in d.columns or target_col not in d.columns:
            raise ValueError(f"Missing 'text' or '{target_col}' in {task}_{split_name}.")
        if d["text"].isna().any() or (d["text"].astype(str).str.strip() == "").any():
            raise ValueError(f"Empty text in {task}_{split_name}.")
        if d[target_col].isna().any():
            raise ValueError(f"Null target in {task}_{split_name}.")

    # Explicitly select ONLY 'text' as X to prevent any metadata/leakage usage
    X_train = df_train["text"].astype(str)
    y_train = df_train[target_col].astype(str)
    X_val = df_val["text"].astype(str)
    y_val = df_val[target_col].astype(str)
    return X_train, y_train, X_val, y_val


def build_logistic_pipeline() -> Pipeline:
    """Build TF-IDF + LogisticRegression baseline pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def build_svm_pipeline() -> Pipeline:
    """Build TF-IDF + LinearSVC baseline pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            (
                "clf",
                LinearSVC(
                    C=1.0,
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train_model(pipeline: Pipeline, X_train: pd.Series, y_train: pd.Series) -> Pipeline:
    """Fit pipeline strictly on training data."""
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_validation(
    model: Pipeline, X_val: pd.Series, y_val: pd.Series, labels: list[str]
) -> dict[str, Any]:
    """Compute validation metrics, per-class report, and confusion matrix."""
    y_pred = model.predict(X_val)

    acc = float(accuracy_score(y_val, y_pred))
    prec_macro = float(precision_score(y_val, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_val, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_val, y_pred, average="macro", zero_division=0))

    cls_rep = classification_report(
        y_val, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_val, y_pred, labels=labels)

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "per_class": {lbl: cls_rep[lbl] for lbl in labels},
        "confusion_matrix": cm,
    }


def save_confusion_matrix_plot(
    cm: np.ndarray, labels: list[str], title: str, out_path: Path
) -> None:
    """Save an annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                f"{val:,}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=10,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_model(model: Pipeline, out_path: Path) -> None:
    """Persist trained pipeline with joblib."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)


def validate_saved_model(
    model_path: Path, sample_texts: pd.Series, valid_labels: list[str]
) -> None:
    """Reload saved model artifact and verify inference on validation text."""
    loaded = joblib.load(model_path)
    preds = loaded.predict(sample_texts.iloc[:5])
    if len(preds) != min(5, len(sample_texts)):
        raise ValueError(f"Unexpected prediction count from {model_path.name}")
    bad = set(preds) - set(valid_labels)
    if bad:
        raise ValueError(f"Invalid predicted labels from {model_path.name}: {bad}")


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results_rows = []
    summary: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "test_set_used": False,
        "library_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_PARAMS.items()},
        "tasks": {},
    }

    report_sections = []

    for task, cfg in TASKS.items():
        target_col = cfg["target_col"]
        labels = cfg["labels"]
        X_train, y_train, X_val, y_val = load_task_data(task, target_col)
        logger.info("[%s] Loaded train=%d, val=%d (test untouched)", task, len(X_train), len(X_val))

        models = {
            "logistic_regression": ("Logistic Regression", "logistic", build_logistic_pipeline()),
            "linear_svm": ("Linear SVM", "svm", build_svm_pipeline()),
        }

        task_evals: dict[str, dict[str, Any]] = {}
        for model_key, (model_label, fig_slug, pipe) in models.items():
            trained = train_model(pipe, X_train, y_train)
            metrics = evaluate_validation(trained, X_val, y_val, labels)
            task_evals[model_key] = metrics

            model_path = MODELS_DIR / f"{task}_{model_key}.joblib"
            save_model(trained, model_path)
            validate_saved_model(model_path, X_val, labels)

            fig_path = FIGURES_DIR / f"{task}_{fig_slug}_confusion_matrix.png"
            save_confusion_matrix_plot(
                metrics["confusion_matrix"],
                labels,
                f"{task.capitalize()} — {model_label} (Validation)",
                fig_path,
            )

        # Select winner strictly by Validation Macro F1 (tie-break: Accuracy)
        best_key = max(
            task_evals.keys(),
            key=lambda k: (task_evals[k]["f1_macro"], task_evals[k]["accuracy"]),
        )

        task_comp_rows = []
        per_class_blocks = []
        summary["tasks"][task] = {
            "target_col": target_col,
            "train_rows": len(X_train),
            "validation_rows": len(X_val),
            "selected_model": best_key,
            "limitation": cfg["limitation"],
            "models": {},
        }

        for model_key, (model_label, _, _) in models.items():
            m = task_evals[model_key]
            is_selected = model_key == best_key
            results_rows.append(
                {
                    "task": task,
                    "model": model_key,
                    "accuracy": round(m["accuracy"], 4),
                    "precision_macro": round(m["precision_macro"], 4),
                    "recall_macro": round(m["recall_macro"], 4),
                    "f1_macro": round(m["f1_macro"], 4),
                    "selected": is_selected,
                    "train_rows": len(X_train),
                    "validation_rows": len(X_val),
                }
            )
            task_comp_rows.append(
                {
                    "Model": model_label,
                    "Accuracy": f"{m['accuracy']:.4f}",
                    "Macro Precision": f"{m['precision_macro']:.4f}",
                    "Macro Recall": f"{m['recall_macro']:.4f}",
                    "Macro F1": f"{m['f1_macro']:.4f}",
                    "Selected": "Yes" if is_selected else "No",
                }
            )

            pc_rows = []
            for lbl in labels:
                pc = m["per_class"][lbl]
                pc_rows.append(
                    {
                        "Class": lbl,
                        "Precision": f"{pc['precision']:.4f}",
                        "Recall": f"{pc['recall']:.4f}",
                        "F1": f"{pc['f1-score']:.4f}",
                        "Support": int(pc["support"]),
                    }
                )
            per_class_blocks.append(f"#### Per-Class Metrics — {model_label}\n" + df_to_md(pd.DataFrame(pc_rows)))

            summary["tasks"][task]["models"][model_key] = {
                "accuracy": round(m["accuracy"], 4),
                "precision_macro": round(m["precision_macro"], 4),
                "recall_macro": round(m["recall_macro"], 4),
                "f1_macro": round(m["f1_macro"], 4),
                "per_class": m["per_class"],
            }

        best_label = models[best_key][0]
        sec = [
            f"## {task.capitalize()} (`{target_col}`)\n",
            f"- **Train rows:** {len(X_train):,} | **Validation rows:** {len(X_val):,}",
            f"- **Selected Baseline (by Validation Macro F1):** **{best_label}** (`{best_key}`)",
            f"- **Scope / Limitation:** {cfg['limitation']}\n",
            "### Model Comparison (Validation)\n" + df_to_md(pd.DataFrame(task_comp_rows)) + "\n",
            "\n\n".join(per_class_blocks) + "\n",
        ]
        report_sections.append("\n".join(sec))

    # Save CSV, JSON, and Markdown Report
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Step 7 — Baseline Model Training & Validation Report\n",
        "> **Leakage & Test-Set Policy:** TF-IDF vectorizers and classifiers were fitted **only** on training splits. Validation splits were used for model comparison. **Held-out test splits (`*_test.csv`) were NOT touched.**\n",
        "## Overview\n",
        df_to_md(results_df) + "\n",
        *report_sections,
        "## Artifacts & Reproducibility\n",
        "- **Script:** `src/models/07_train_baseline_models.py`",
        "- **Saved Models (6):** `models/{category,sentiment,priority}_{logistic_regression,linear_svm}.joblib`",
        "- **Confusion Matrices (6):** `reports/figures/step_07/*.png`",
        "- **Next Step:** **Step 8 — Final Model Evaluation on the Held-Out Test Set + Model Comparison Report**.\n",
    ]
    REPORT_MD_PATH.write_text("\n".join(md), encoding="utf-8")

    print("\n=== STEP 7 VALIDATION RESULTS ===")
    print(results_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
