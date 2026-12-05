"""Step 8: Final Test Evaluation & Model Comparison.

Neirah Tech Solution — Customer Support Intelligence

Loads the 6 already-trained baseline pipelines from Step 7 and evaluates them
on the untouched held-out test splits (``data/splits/*_test.csv``).
No retraining, no TF-IDF refitting, and no test-based tuning is performed.

Outputs:
- ``reports/step_08_test_results.csv``
- ``reports/step_08_baseline_results.csv``
- ``reports/step_08_model_evaluation_report.md``
- ``reports/step_08_evaluation_summary.json``
- ``reports/figures/step_08/*.png`` (6 confusion matrices)
"""

from __future__ import annotations

from datetime import datetime, timezone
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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures" / "step_08"

STEP7_SUMMARY_PATH = REPORTS_DIR / "step_07_model_summary.json"
TEST_RESULTS_CSV = REPORTS_DIR / "step_08_test_results.csv"
BASELINE_RESULTS_CSV = REPORTS_DIR / "step_08_baseline_results.csv"
EVAL_REPORT_MD = REPORTS_DIR / "step_08_model_evaluation_report.md"
EVAL_SUMMARY_JSON = REPORTS_DIR / "step_08_evaluation_summary.json"

TASKS: dict[str, dict[str, Any]] = {
    "category": {
        "target_col": "Ticket_Category",
        "labels": ["Billing", "Technical"],
        "expected_test_rows": 362,
    },
    "sentiment": {
        "target_col": "Sentiment",
        "labels": ["Negative", "Neutral", "Positive"],
        "expected_test_rows": 196,
    },
    "priority": {
        "target_col": "Ticket_Priority",
        "labels": ["Low", "Medium", "High", "Critical"],
        "expected_test_rows": 595,
    },
}

MODEL_SPECS = {
    "logistic_regression": ("Logistic Regression", "logistic"),
    "linear_svm": ("Linear SVM", "svm"),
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


def save_confusion_matrix_plot(
    cm: np.ndarray, labels: list[str], title: str, out_path: Path
) -> None:
    """Save an annotated confusion matrix heatmap (actual y-axis, predicted x-axis)."""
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


def compute_metrics(
    y_true: pd.Series, y_pred: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    """Compute macro, weighted, per-class metrics, and confusion matrix."""
    cls_rep = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {lbl: cls_rep[lbl] for lbl in labels},
        "confusion_matrix": cm,
    }


def extract_error_examples(
    df_test: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    max_examples: int = 5,
) -> list[dict[str, Any]]:
    """Extract up to max_examples representative misclassifications (no PII)."""
    err_mask = y_true.to_numpy() != y_pred
    err_df = df_test.loc[err_mask, ["Ticket ID", "text"]].copy()
    err_df["true_label"] = y_true.to_numpy()[err_mask]
    err_df["predicted_label"] = y_pred[err_mask]

    examples = []
    for _, row in err_df.head(max_examples).iterrows():
        snippet = str(row["text"]).replace("\r\n", " ").replace("\n", " ")
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        examples.append(
            {
                "Ticket ID": int(row["Ticket ID"]),
                "True": str(row["true_label"]),
                "Predicted": str(row["predicted_label"]),
                "Text": snippet,
            }
        )
    return examples


def top_confusion_pairs(cm: np.ndarray, labels: list[str], top_n: int = 3) -> list[str]:
    """Identify top off-diagonal (true -> predicted) confusion pairs."""
    pairs = []
    for i, true_lbl in enumerate(labels):
        for j, pred_lbl in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), f"{true_lbl} -> {pred_lbl} ({int(cm[i, j])})"))
    pairs.sort(key=lambda x: -x[0])
    return [p[1] for p in pairs[:top_n]]


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    step7_summary = json.loads(STEP7_SUMMARY_PATH.read_text(encoding="utf-8"))

    test_rows_list = []
    baseline_rows_list = []
    eval_summary: dict[str, Any] = {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "test_set_policy": "TEST SET USED FOR EVALUATION ONLY — NO TRAINING OR TUNING",
        "tasks": {},
    }

    report_sections_per_class = []
    report_sections_errors = []
    report_sections_comparison = []

    print("TEST SET USED FOR EVALUATION ONLY — NO TRAINING OR TUNING")

    for task, cfg in TASKS.items():
        target_col = cfg["target_col"]
        labels = cfg["labels"]
        selected_model = step7_summary["tasks"][task]["selected_model"]

        # Load ONLY test data for evaluation
        test_path = SPLITS_DIR / f"{task}_test.csv"
        df_test = pd.read_csv(test_path)
        if len(df_test) != cfg["expected_test_rows"]:
            raise ValueError(
                f"[{task}] Expected {cfg['expected_test_rows']} test rows, got {len(df_test)}."
            )
        if df_test["Ticket ID"].nunique() != len(df_test):
            raise ValueError(f"[{task}] Duplicate Ticket IDs in test set.")

        X_test = df_test["text"].astype(str)
        y_test = df_test[target_col].astype(str)

        # Derive majority-class baseline ONLY from training target column
        train_path = SPLITS_DIR / f"{task}_train.csv"
        y_train_only = pd.read_csv(train_path, usecols=[target_col])[target_col].astype(str)
        majority_class = str(y_train_only.value_counts().idxmax())
        maj_preds = np.full(len(y_test), majority_class, dtype=object)
        maj_acc = float(accuracy_score(y_test, maj_preds))
        maj_f1 = float(f1_score(y_test, maj_preds, average="macro", zero_division=0))
        uniform_ref = 1.0 / len(labels)

        baseline_rows_list.append(
            {
                "task": task,
                "baseline": f"majority_class ({majority_class})",
                "accuracy": round(maj_acc, 4),
                "f1_macro": round(maj_f1, 4),
            }
        )
        baseline_rows_list.append(
            {
                "task": task,
                "baseline": f"theoretical_uniform_random (1/{len(labels)})",
                "accuracy": round(uniform_ref, 4),
                "f1_macro": round(uniform_ref, 4),
            }
        )

        task_evals: dict[str, dict[str, Any]] = {}
        task_preds: dict[str, np.ndarray] = {}
        pc_blocks = []

        for model_key, (model_label, fig_slug) in MODEL_SPECS.items():
            model_path = MODELS_DIR / f"{task}_{model_key}.joblib"
            model = joblib.load(model_path)
            y_pred = model.predict(X_test)

            if len(y_pred) != len(df_test):
                raise ValueError(f"[{task}/{model_key}] Prediction count mismatch.")
            bad_preds = set(y_pred) - set(labels)
            if bad_preds:
                raise ValueError(f"[{task}/{model_key}] Invalid predictions: {bad_preds}")

            m = compute_metrics(y_test, y_pred, labels)
            task_evals[model_key] = m
            task_preds[model_key] = y_pred

            fig_path = FIGURES_DIR / f"{task}_{fig_slug}_confusion_matrix.png"
            save_confusion_matrix_plot(
                m["confusion_matrix"],
                labels,
                f"{task.capitalize()} — {model_label} (Held-Out Test)",
                fig_path,
            )

            test_rows_list.append(
                {
                    "task": task,
                    "model": model_key,
                    "accuracy": round(m["accuracy"], 4),
                    "precision_macro": round(m["precision_macro"], 4),
                    "recall_macro": round(m["recall_macro"], 4),
                    "f1_macro": round(m["f1_macro"], 4),
                    "precision_weighted": round(m["precision_weighted"], 4),
                    "recall_weighted": round(m["recall_weighted"], 4),
                    "f1_weighted": round(m["f1_weighted"], 4),
                    "test_rows": len(df_test),
                }
            )

            pc_rows = [
                {
                    "Class": lbl,
                    "Precision": f"{m['per_class'][lbl]['precision']:.4f}",
                    "Recall": f"{m['per_class'][lbl]['recall']:.4f}",
                    "F1": f"{m['per_class'][lbl]['f1-score']:.4f}",
                    "Support": int(m['per_class'][lbl]['support']),
                }
                for lbl in labels
            ]
            pc_blocks.append(f"#### {task.capitalize()} — {model_label}\n" + df_to_md(pd.DataFrame(pc_rows)))

        report_sections_per_class.append("\n\n".join(pc_blocks))

        # Error analysis on the validation-selected model
        sel_m = task_evals[selected_model]
        sel_preds = task_preds[selected_model]
        conf_pairs = top_confusion_pairs(sel_m["confusion_matrix"], labels)
        low_rec_cls = min(labels, key=lambda l: sel_m["per_class"][l]["recall"])
        low_f1_cls = min(labels, key=lambda l: sel_m["per_class"][l]["f1-score"])
        err_examples = extract_error_examples(df_test, y_test, sel_preds, max_examples=5)

        report_sections_errors.append(
            f"### {task.capitalize()} (Validation-Selected: `{selected_model}`)\n"
            f"- **Top confusion pairs:** {', '.join(conf_pairs) if conf_pairs else 'None'}\n"
            f"- **Lowest recall class:** `{low_rec_cls}` ({sel_m['per_class'][low_rec_cls]['recall']:.4f})\n"
            f"- **Lowest F1 class:** `{low_f1_cls}` ({sel_m['per_class'][low_f1_cls]['f1-score']:.4f})\n\n"
            + df_to_md(pd.DataFrame(err_examples))
        )

        lr_f1 = task_evals["logistic_regression"]["f1_macro"]
        svm_f1 = task_evals["linear_svm"]["f1_macro"]
        delta_maj = sel_m["f1_macro"] - maj_f1
        report_sections_comparison.append(
            f"- **{task.capitalize()}:** Validation-selected `{selected_model}` achieved Test Macro F1 = `{sel_m['f1_macro']:.4f}` "
            f"(Logistic Regression: `{lr_f1:.4f}`, Linear SVM: `{svm_f1:.4f}`), vs. Majority Baseline Macro F1 = `{maj_f1:.4f}` "
            f"(Δ = `{delta_maj:+.4f}`)."
        )

        eval_summary["tasks"][task] = {
            "test_rows": len(df_test),
            "validation_selected_model": selected_model,
            "majority_baseline": {"class": majority_class, "accuracy": round(maj_acc, 4), "f1_macro": round(maj_f1, 4)},
            "theoretical_uniform_random": {"accuracy": round(uniform_ref, 4), "f1_macro": round(uniform_ref, 4)},
            "models": {
                k: {
                    "accuracy": round(v["accuracy"], 4),
                    "precision_macro": round(v["precision_macro"], 4),
                    "recall_macro": round(v["recall_macro"], 4),
                    "f1_macro": round(v["f1_macro"], 4),
                    "precision_weighted": round(v["precision_weighted"], 4),
                    "recall_weighted": round(v["recall_weighted"], 4),
                    "f1_weighted": round(v["f1_weighted"], 4),
                    "per_class": v["per_class"],
                }
                for k, v in task_evals.items()
            },
        }

    test_df = pd.DataFrame(test_rows_list)
    base_df = pd.DataFrame(baseline_rows_list)
    test_df.to_csv(TEST_RESULTS_CSV, index=False)
    base_df.to_csv(BASELINE_RESULTS_CSV, index=False)
    EVAL_SUMMARY_JSON.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

    # Build final markdown report
    display_df = test_df[
        ["task", "model", "accuracy", "precision_macro", "recall_macro", "f1_macro"]
    ].rename(
        columns={
            "task": "Task",
            "model": "Model",
            "accuracy": "Accuracy",
            "precision_macro": "Macro Precision",
            "recall_macro": "Macro Recall",
            "f1_macro": "Macro F1",
        }
    )

    md = [
        "# Step 8 — Final Model Evaluation\n",
        "## 1. Evaluation Protocol\n",
        "- The test splits (`data/splits/*_test.csv`) were strictly held out during Step 7 training and validation.",
        "- Validation Macro F1 was used to select the official model per task in Step 7 (`category`: `logistic_regression`, `sentiment`: `logistic_regression`, `priority`: `linear_svm`).",
        "- No retraining, TF-IDF refitting, or test-based tuning occurred in Step 8.",
        "- Group-aware splitting (`Text Group ID` isolation) ensured zero duplicate-text leakage between train and test.\n",
        "## 2. Final Results\n",
        df_to_md(display_df) + "\n",
        "## 3. Model Comparison\n",
        "\n".join(report_sections_comparison) + "\n",
        "## 4. Baseline Comparison\n",
        df_to_md(base_df) + "\n",
        "- **Interpretation:** For `Category` and `Sentiment`, the trained text models improve Macro F1 over the single-class Majority Baseline (because majority class gets 0 recall on minority classes), but remain near or slightly above the theoretical uniform-random reference. For `Priority`, both models perform essentially at the ~0.25 uniform-random level.\n",
        "## 5. Per-Class Performance\n",
        "\n\n".join(report_sections_per_class) + "\n",
        "## 6. Confusion Matrix Analysis\n",
        "- Confusion matrices are saved under `reports/figures/step_08/` for all 6 task/model combinations (`*_logistic_confusion_matrix.png`, `*_svm_confusion_matrix.png`).",
        "- Across all three tasks, predictions show substantial off-diagonal spread, reflecting weak lexical separability in the synthetic template descriptions.\n",
        "## 7. Error Analysis\n",
        "\n\n".join(report_sections_errors) + "\n",
        "## 8. Dataset / Label Limitations\n",
        "- **Category:** Only the approved `Billing` vs. `Technical` subset (2,424 rows total) is modeled; `Cancellation request` and `Product inquiry` remain `NEEDS_REVIEW`. Template-generated descriptions share overlapping phrasing across categories.",
        "- **Sentiment:** Only 1,310 rows had CSAT ratings; `Sentiment` is a post-resolution CSAT proxy rather than intake linguistic sentiment, and `Neutral` has the smallest support (274 total).",
        "- **Priority:** 4 near-balanced classes (`Low`, `Medium`, `High`, `Critical`); ticket priority in real operations depends on SLA/account/severity metadata not present in intake text alone.",
        "- **Synthetic/template text & conflicts:** Repeated template wording and conflicting historical labels limit the ceiling of pure TF-IDF linear baselines.\n",
        "## 9. Overall Findings\n",
        "- **Strongest task:** `Category` (`Billing` vs. `Technical`), though still modest due to synthetic text overlap.",
        "- **Weakest task:** `Priority` (near uniform random across 4 classes).",
        "- **Strongest model overall:** `Logistic Regression` (selected on validation for Category and Sentiment; competitive with Linear SVM on Priority).",
        "- **Key failure mode:** Generic template descriptions without strong class-specific lexical cues cause frequent cross-class confusions.\n",
        "## 10. Recommended Next Improvements\n",
        "- Human adjudication of `NEEDS_REVIEW` records (`Cancellation request`, `Product inquiry`, and missing-CSAT sentiment).",
        "- True linguistic sentiment annotation on intake text rather than post-resolution CSAT proxy.",
        "- Incorporating legitimate intake-time structured features (`Product Purchased`, `Ticket Channel`, `Ticket Subject`) alongside text.",
        "- Experimenting with calibrated confidence thresholds and pretrained transformer embeddings once label quality is improved.\n",
    ]
    EVAL_REPORT_MD.write_text("\n".join(md), encoding="utf-8")

    print("\n=== STEP 8 TEST RESULTS ===")
    print(test_df.to_string(index=False))
    print("\n=== STEP 8 BASELINES ===")
    print(base_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
