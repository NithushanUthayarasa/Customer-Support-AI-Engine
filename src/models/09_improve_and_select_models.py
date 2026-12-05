"""Step 9: Controlled Model Improvement & Validation-Based Selection.

Neirah Tech Solution — Customer Support Intelligence

Runs controlled feature-representation and hyperparameter experiments using
ONLY ``data/splits/*_train.csv`` (fitting) and ``data/splits/*_validation.csv``
(evaluation and selection). Held-out ``*_test.csv`` files are NEVER loaded.

Experiments per task (Category, Sentiment, Priority):
- Reproduces Step 7 baseline validation metrics from ``models/*.joblib``
- Exp A: Word TF-IDF (1,2)
- Exp B: Character TF-IDF (3,5)
- Exp C: Word (1,2) + Character (3,5) TF-IDF (FeatureUnion)
- Exp D: Separate Subject + Description Clean representation (ColumnTransformer)
- Exp E: Word+Char TF-IDF + Valid Intake Structured Features
         (Ticket Channel, Product Purchased, Customer Age)
- Controlled grid over C and class_weight (None vs. 'balanced') for
  LogisticRegression and LinearSVC.

Outputs:
- ``models/final_{category,sentiment,priority}_model.joblib``
- ``reports/step_09_model_improvement_results.csv``
- ``reports/step_09_model_selection_report.md``
- ``reports/step_09_model_summary.json``
- ``reports/figures/step_09/{category,sentiment,priority}_validation_confusion_matrix.png``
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
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
FIGURES_DIR = REPORTS_DIR / "figures" / "step_09"

STEP7_SUMMARY_PATH = REPORTS_DIR / "step_07_model_summary.json"
RESULTS_CSV_PATH = REPORTS_DIR / "step_09_model_improvement_results.csv"
REPORT_MD_PATH = REPORTS_DIR / "step_09_model_selection_report.md"
SUMMARY_JSON_PATH = REPORTS_DIR / "step_09_model_summary.json"

TASKS: dict[str, dict[str, Any]] = {
    "category": {
        "target_col": "Ticket_Category",
        "labels": ["Billing", "Technical"],
    },
    "sentiment": {
        "target_col": "Sentiment",
        "labels": ["Negative", "Neutral", "Positive"],
    },
    "priority": {
        "target_col": "Ticket_Priority",
        "labels": ["Low", "Medium", "High", "Critical"],
    },
}

ALLOWED_INPUT_COLS = [
    "text",
    "Ticket Subject",
    "Ticket Description Clean",
    "Ticket Channel",
    "Product Purchased",
    "Customer Age",
]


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


def load_train_val(task: str, target_col: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load ONLY train and validation splits; never load *_test.csv."""
    train_path = SPLITS_DIR / f"{task}_train.csv"
    val_path = SPLITS_DIR / f"{task}_validation.csv"

    df_tr = pd.read_csv(train_path)
    df_va = pd.read_csv(val_path)

    X_tr = df_tr[ALLOWED_INPUT_COLS].copy()
    y_tr = df_tr[target_col].astype(str)
    X_va = df_va[ALLOWED_INPUT_COLS].copy()
    y_va = df_va[target_col].astype(str)
    return X_tr, y_tr, X_va, y_va


def build_feature_transformer(feat_name: str) -> tuple[Any, int]:
    """Return (sklearn transformer, complexity_rank) for a named feature experiment."""
    word_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True)

    if feat_name == "A_word_tfidf":
        ct = ColumnTransformer([("word", word_vec, "text")], remainder="drop")
        return ct, 1

    if feat_name == "B_char_tfidf":
        ct = ColumnTransformer([("char", char_vec, "text")], remainder="drop")
        return ct, 2

    if feat_name == "C_word_char_tfidf":
        fu = FeatureUnion([("word", word_vec), ("char", char_vec)])
        ct = ColumnTransformer([("word_char", fu, "text")], remainder="drop")
        return ct, 3

    if feat_name == "D_subj_desc_weighted":
        subj_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        desc_fu = FeatureUnion([("word", word_vec), ("char", char_vec)])
        ct = ColumnTransformer(
            [
                ("subj", subj_vec, "Ticket Subject"),
                ("desc", desc_fu, "Ticket Description Clean"),
            ],
            transformer_weights={"subj": 1.5, "desc": 1.0},
            remainder="drop",
        )
        return ct, 4

    if feat_name == "E_word_char_plus_intake_meta":
        fu = FeatureUnion([("word", word_vec), ("char", char_vec)])
        num_pipe = Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        )
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        ct = ColumnTransformer(
            [
                ("text_wc", fu, "text"),
                ("cat_meta", cat_pipe, ["Ticket Channel", "Product Purchased"]),
                ("num_age", num_pipe, ["Customer Age"]),
            ],
            remainder="drop",
        )
        return ct, 5

    raise ValueError(f"Unknown feature set: {feat_name}")


def evaluate_predictions(
    y_true: pd.Series, y_pred: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    """Compute validation metrics and confusion matrix."""
    cls_rep = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {lbl: cls_rep[lbl] for lbl in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray, labels: list[str], title: str, out_path: Path
) -> None:
    """Save validation confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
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


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    step7_summary = json.loads(STEP7_SUMMARY_PATH.read_text(encoding="utf-8"))

    feature_sets = [
        "A_word_tfidf",
        "B_char_tfidf",
        "C_word_char_tfidf",
        "D_subj_desc_weighted",
        "E_word_char_plus_intake_meta",
    ]
    lr_grid = [(c, cw) for c in [0.5, 1.0, 2.0, 5.0] for cw in [None, "balanced"]]
    svm_grid = [(c, cw) for c in [0.25, 0.5, 1.0, 2.0] for cw in [None, "balanced"]]

    all_rows = []
    selection_rows = []
    summary_json: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "test_set_used": False,
        "selection_metric": "validation_macro_f1",
        "tasks": {},
    }
    report_task_blocks = []

    for task, cfg in TASKS.items():
        target_col = cfg["target_col"]
        labels = cfg["labels"]
        X_tr, y_tr, X_va, y_va = load_train_val(task, target_col)

        # Reproduce Step 7 baseline validation metrics without modifying Step 7 models
        step7_sel_key = step7_summary["tasks"][task]["selected_model"]
        step7_model = joblib.load(MODELS_DIR / f"{task}_{step7_sel_key}.joblib")
        step7_preds = step7_model.predict(X_va["text"].astype(str))
        step7_metrics = evaluate_predictions(y_va, step7_preds, labels)
        baseline_f1 = step7_metrics["f1_macro"]
        logger.info("[%s] Step 7 baseline (%s) val Macro F1 = %.4f", task, step7_sel_key, baseline_f1)

        best_candidate: dict[str, Any] | None = None
        best_score_tuple = (-1.0, -1.0, -999)
        task_candidates = []

        for feat_name in feature_sets:
            for model_type, grid in [("logistic_regression", lr_grid), ("linear_svm", svm_grid)]:
                for c_val, cw in grid:
                    feat_tf, complexity = build_feature_transformer(feat_name)
                    if model_type == "logistic_regression":
                        clf = LogisticRegression(
                            C=c_val,
                            class_weight=cw,
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                            solver="lbfgs",
                        )
                    else:
                        clf = LinearSVC(
                            C=c_val,
                            class_weight=cw,
                            max_iter=5000,
                            random_state=RANDOM_STATE,
                        )

                    pipe = Pipeline([("features", feat_tf), ("clf", clf)])
                    pipe.fit(X_tr, y_tr)
                    y_pred = pipe.predict(X_va)
                    m = evaluate_predictions(y_va, y_pred, labels)

                    row = {
                        "task": task,
                        "feature_set": feat_name,
                        "model_type": model_type,
                        "C": c_val,
                        "class_weight": str(cw),
                        "accuracy": round(m["accuracy"], 4),
                        "precision_macro": round(m["precision_macro"], 4),
                        "recall_macro": round(m["recall_macro"], 4),
                        "f1_macro": round(m["f1_macro"], 4),
                        "precision_weighted": round(m["precision_weighted"], 4),
                        "recall_weighted": round(m["recall_weighted"], 4),
                        "f1_weighted": round(m["f1_weighted"], 4),
                    }
                    all_rows.append(row)
                    task_candidates.append(row)

                    # Tie-breakers: Macro F1 -> Macro Recall -> simpler feature set
                    score_tuple = (round(m["f1_macro"], 6), round(m["recall_macro"], 6), -complexity)
                    if score_tuple > best_score_tuple:
                        best_score_tuple = score_tuple
                        best_candidate = {
                            "row": row,
                            "metrics": m,
                            "pipeline": pipe,
                        }

        assert best_candidate is not None
        best_row = best_candidate["row"]
        best_m = best_candidate["metrics"]
        best_pipe = best_candidate["pipeline"]

        # Save final selected pipeline (never overwriting Step 7 models)
        final_model_path = MODELS_DIR / f"final_{task}_model.joblib"
        joblib.dump(best_pipe, final_model_path)

        # Verify reloaded artifact works on validation DataFrame
        reloaded = joblib.load(final_model_path)
        _ = reloaded.predict(X_va.iloc[:5])

        # Save validation confusion matrix for selected model
        save_confusion_matrix_plot(
            best_m["confusion_matrix"],
            labels,
            f"{task.capitalize()} — Best Validation Model ({best_row['feature_set']} / {best_row['model_type']})",
            FIGURES_DIR / f"{task}_validation_confusion_matrix.png",
        )

        delta_f1 = best_m["f1_macro"] - baseline_f1
        sel_desc = f"{best_row['feature_set']} + {best_row['model_type']} (C={best_row['C']}, cw={best_row['class_weight']})"
        selection_rows.append(
            {
                "Task": task,
                "Baseline Model": step7_sel_key,
                "Baseline Val Macro F1": f"{baseline_f1:.4f}",
                "Best Improved Model": sel_desc,
                "Best Val Macro F1": f"{best_m['f1_macro']:.4f}",
                "Improvement": f"{delta_f1:+.4f}",
                "Selected Model": final_model_path.name,
                "Reason": "Highest validation Macro F1 across controlled feature & hyperparameter experiments.",
            }
        )

        summary_json["tasks"][task] = {
            "baseline_model": step7_sel_key,
            "baseline_val_macro_f1": round(baseline_f1, 4),
            "best_candidate": best_row,
            "improvement_macro_f1": round(delta_f1, 4),
            "final_model_path": str(final_model_path),
            "per_class_validation": best_m["per_class"],
        }

        # Top 5 candidates table for report
        top5_df = (
            pd.DataFrame(task_candidates)
            .sort_values(by=["f1_macro", "recall_macro"], ascending=[False, False])
            .head(5)[["feature_set", "model_type", "C", "class_weight", "accuracy", "f1_macro", "recall_macro"]]
        )
        pc_df = pd.DataFrame(
            [
                {
                    "Class": lbl,
                    "Precision": f"{best_m['per_class'][lbl]['precision']:.4f}",
                    "Recall": f"{best_m['per_class'][lbl]['recall']:.4f}",
                    "F1": f"{best_m['per_class'][lbl]['f1-score']:.4f}",
                    "Support": int(best_m["per_class"][lbl]["support"]),
                }
                for lbl in labels
            ]
        )
        report_task_blocks.append(
            f"## {task.capitalize()}\n\n"
            f"- **Step 7 Baseline (`{step7_sel_key}`):** Validation Macro F1 = `{baseline_f1:.4f}`\n"
            f"- **Best Step 9 Candidate:** `{sel_desc}` → Validation Macro F1 = `{best_m['f1_macro']:.4f}` (Δ = `{delta_f1:+.4f}`)\n\n"
            f"### Top 5 Validation Candidates\n{df_to_md(top5_df)}\n\n"
            f"### Selected Model Per-Class Validation Metrics\n{df_to_md(pc_df)}\n"
        )

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    sel_df = pd.DataFrame(selection_rows)
    md = [
        "# Step 9 — Model Improvement & Validation-Based Selection Report\n",
        "> **Strict Split Integrity:** All 240 controlled experiments (80 per task) were fitted ONLY on `*_train.csv` and evaluated ONLY on `*_validation.csv`. Held-out `*_test.csv` splits were never loaded.\n",
        "## Model Selection Summary\n",
        df_to_md(sel_df) + "\n",
        *report_task_blocks,
        "## Data Quality & Ceiling Analysis\n",
        "- **Category:** Synthetic/template descriptions contain overlapping cross-topic phrasing across `Billing` and `Technical`, limiting linear/TF-IDF separability even with character n-grams and intake metadata.",
        "- **Sentiment:** Labels are post-resolution CSAT proxies (`1–5` mapped to Negative/Neutral/Positive), which correlate weakly with intake ticket wording.",
        "- **Priority:** Operational severity/priority in this dataset appears largely independent of intake text and channel/product metadata.\n",
        "## Artifacts Saved\n",
        "- `models/final_category_model.joblib`, `models/final_sentiment_model.joblib`, `models/final_priority_model.joblib`",
        "- `reports/step_09_model_improvement_results.csv`, `reports/step_09_model_summary.json`",
        "- `reports/figures/step_09/{category,sentiment,priority}_validation_confusion_matrix.png`\n",
    ]
    REPORT_MD_PATH.write_text("\n".join(md), encoding="utf-8")

    print("\n=== STEP 9 MODEL SELECTION SUMMARY ===")
    print(sel_df[["Task", "Baseline Val Macro F1", "Best Improved Model", "Best Val Macro F1", "Improvement"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
