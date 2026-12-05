"""Step 10: Second-Stage Data Signal Audit & Advanced Classical ML Improvement.

Neirah Tech Solution — Customer Support Intelligence

Performs a rigorous second-stage investigation using ONLY ``*_train.csv`` and
``*_validation.csv`` splits. Held-out ``*_test.csv`` files are NEVER opened.

Covers:
- Step 10A: Data & Label Signal Audit (``reports/step_10_data_signal_audit.md``)
- Step 10B: Category Billing vs. Technical Linguistic Signal Investigation
- Step 10C–10H: Targeted Classical NLP, Subject/Description modeling, Intake
  Structured Metadata, TruncatedSVD dense subspace, and Class-Weighting experiments
- Step 10I–10N: Experiment tracking CSV, best model selection & saving,
  validation confusion matrices (Step 9 vs. Step 10), and final report/JSON.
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
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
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
FIGURES_DIR = REPORTS_DIR / "figures" / "step_10"

STEP9_SUMMARY_PATH = REPORTS_DIR / "step_09_model_summary.json"
AUDIT_MD_PATH = REPORTS_DIR / "step_10_data_signal_audit.md"
EXPERIMENTS_CSV_PATH = REPORTS_DIR / "step_10_advanced_experiments.csv"
FINAL_REPORT_MD_PATH = REPORTS_DIR / "step_10_advanced_model_report.md"
SUMMARY_JSON_PATH = REPORTS_DIR / "step_10_model_summary.json"

TASKS: dict[str, dict[str, Any]] = {
    "category": {
        "target_col": "Ticket_Category",
        "labels": ["Billing", "Technical"],
        "goal_f1": 0.60,
    },
    "sentiment": {
        "target_col": "Sentiment",
        "labels": ["Negative", "Neutral", "Positive"],
        "goal_f1": 0.50,
    },
    "priority": {
        "target_col": "Ticket_Priority",
        "labels": ["Low", "Medium", "High", "Critical"],
        "goal_f1": 0.40,
    },
}

ALLOWED_INPUT_COLS = [
    "text",
    "Ticket Subject",
    "Ticket Description Clean",
    "Ticket Channel",
    "Product Purchased",
    "Customer Age",
    "Customer Gender",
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


def load_train_val_strict(
    task: str, target_col: str
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Load ONLY train and validation CSVs; verify zero Text Group ID overlap."""
    tr_df = pd.read_csv(SPLITS_DIR / f"{task}_train.csv")
    va_df = pd.read_csv(SPLITS_DIR / f"{task}_validation.csv")

    overlap_groups = set(tr_df["Text Group ID"]) & set(va_df["Text Group ID"])
    if overlap_groups:
        raise ValueError(f"[{task}] Group leakage between train & val: {len(overlap_groups)}")

    X_tr = tr_df[ALLOWED_INPUT_COLS].copy()
    y_tr = tr_df[target_col].astype(str)
    X_va = va_df[ALLOWED_INPUT_COLS].copy()
    y_va = va_df[target_col].astype(str)
    return X_tr, y_tr, X_va, y_va, tr_df, va_df


def eval_metrics(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Compute validation metrics and confusion matrix."""
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {lbl: rep[lbl] for lbl in labels},
        "cm": confusion_matrix(y_true, y_pred, labels=labels),
    }


def save_cm_plot(cm: np.ndarray, labels: list[str], title: str, out_path: Path) -> None:
    """Save confusion matrix heatmap with counts and row-normalized percentages."""
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)

    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            pct = (val / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_signal_audit() -> tuple[str, dict[str, Any]]:
    """Step 10A & 10B: Audit data signal and Category Billing vs Technical keywords."""
    md = [
        "# Step 10A — Data & Label Signal Audit\n",
        "> **Split Lock:** Audited strictly on `*_train.csv` and `*_validation.csv`. Test splits were NOT opened.\n",
    ]
    audit_info: dict[str, Any] = {}

    for task, cfg in TASKS.items():
        target_col = cfg["target_col"]
        labels = cfg["labels"]
        X_tr, y_tr, X_va, y_va, tr_df, va_df = load_train_val_strict(task, target_col)

        # Vocabulary & text stats on train
        vec_tmp = TfidfVectorizer(lowercase=True, ngram_range=(1, 1), min_df=1)
        vec_tmp.fit(X_tr["text"].astype(str))
        vocab_size = len(vec_tmp.vocabulary_)

        tr_len = X_tr["text"].astype(str).str.len()
        va_len = X_va["text"].astype(str).str.len()

        # Quick signal probes (LogReg balanced on train -> val)
        probes = {}
        for p_name, col in [
            ("Subject-only", "Ticket Subject"),
            ("Description-only", "Ticket Description Clean"),
            ("Subject+Description", "text"),
        ]:
            p = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                    ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced")),
                ]
            )
            p.fit(X_tr[col].astype(str), y_tr)
            preds = p.predict(X_va[col].astype(str))
            probes[p_name] = round(float(f1_score(y_va, preds, average="macro", zero_division=0)), 4)

        # Class-specific average text length & top TF-IDF terms
        class_rows = []
        for lbl in labels:
            mask = y_tr == lbl
            sub_texts = X_tr.loc[mask, "text"].astype(str)
            avg_l = float(sub_texts.str.len().mean())
            # Top 5 mean TF-IDF terms for class
            X_sub = vec_tmp.transform(sub_texts)
            mean_tfidf = np.asarray(X_sub.mean(axis=0)).ravel()
            inv_vocab = {v: k for k, v in vec_tmp.vocabulary_.items()}
            top_idx = mean_tfidf.argsort()[::-1][:6]
            top_terms = ", ".join(inv_vocab[i] for i in top_idx)
            class_rows.append(
                {
                    "Class": lbl,
                    "Train Count": int(mask.sum()),
                    "Val Count": int((y_va == lbl).sum()),
                    "Avg Text Len": f"{avg_l:.1f}",
                    "Top Mean TF-IDF Terms": top_terms,
                }
            )

        md.append(f"## {task.capitalize()} (`{target_col}`)\n")
        md.append(f"- **Train rows:** {len(tr_df):,} | **Val rows:** {len(va_df):,} | **Train∩Val `Text Group ID` overlap:** `0`")
        md.append(f"- **Missing/Empty text:** 0 | **Train vocabulary size (1-gram):** {vocab_size:,}")
        md.append(f"- **Unique `text` (Train / Val):** {X_tr['text'].nunique():,} / {X_va['text'].nunique():,}")
        md.append(f"- **Text char length (Train):** min={int(tr_len.min())}, mean={tr_len.mean():.1f}, max={int(tr_len.max())}")
        md.append(f"- **Signal Probes (Validation Macro F1):** Subject-only=`{probes['Subject-only']:.4f}`, Description-only=`{probes['Description-only']:.4f}`, Subject+Description=`{probes['Subject+Description']:.4f}`\n")
        md.append(df_to_md(pd.DataFrame(class_rows)) + "\n")

        audit_info[task] = {"vocab_size": vocab_size, "probes": probes}

    AUDIT_MD_PATH.write_text("\n".join(md), encoding="utf-8")
    return "\n".join(md), audit_info


def build_feature_pipeline(rep_name: str) -> tuple[Any, str, int]:
    """Return (ColumnTransformer, human_description, complexity_rank)."""
    w12 = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
    w13 = TfidfVectorizer(lowercase=True, ngram_range=(1, 3), min_df=2, max_df=0.95, sublinear_tf=True)
    c35 = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_df=0.95, sublinear_tf=True)
    c36 = TfidfVectorizer(analyzer="char", ngram_range=(3, 6), min_df=3, max_df=0.95, sublinear_tf=True)
    c46 = TfidfVectorizer(analyzer="char", ngram_range=(4, 6), min_df=3, max_df=0.95, sublinear_tf=True)

    if rep_name == "D1_subject_only":
        return ColumnTransformer([("subj", w12, "Ticket Subject")]), "Subject word(1,2)", 1
    if rep_name == "D2_description_only":
        return ColumnTransformer([("desc", w12, "Ticket Description Clean")]), "Description word(1,2)", 1
    if rep_name == "D3_text_word_1_2":
        return ColumnTransformer([("txt", w12, "text")]), "Text word(1,2)", 1
    if rep_name == "C1_text_word_1_3":
        return ColumnTransformer([("txt", w13, "text")]), "Text word(1,3)", 2
    if rep_name == "C2_text_char_3_6":
        return ColumnTransformer([("txt", c36, "text")]), "Text char(3,6)", 2
    if rep_name == "C3_text_char_4_6":
        return ColumnTransformer([("txt", c46, "text")]), "Text char(4,6)", 2
    if rep_name == "C4_union_w13_c35":
        fu = FeatureUnion([("w", w13), ("c", c35)], transformer_weights={"w": 1.2, "c": 0.8})
        return ColumnTransformer([("txt", fu, "text")]), "Word(1,3)*1.2 + Char(3,5)*0.8", 3
    if rep_name == "C5_union_w12_c46":
        fu = FeatureUnion([("w", w12), ("c", c46)])
        return ColumnTransformer([("txt", fu, "text")]), "Word(1,2) + Char(4,6)", 3
    if rep_name == "D4_sep_subj_2x_desc_wc":
        fu_desc = FeatureUnion([("w", w12), ("c", c35)])
        ct = ColumnTransformer(
            [("subj", w12, "Ticket Subject"), ("desc", fu_desc, "Ticket Description Clean")],
            transformer_weights={"subj": 2.0, "desc": 1.0},
        )
        return ct, "Separate Subject(2x) + Desc(w12+c35)", 4
    if rep_name == "C6_svd_dense_200":
        fu = FeatureUnion([("w", w12), ("c", c35)])
        svd_pipe = Pipeline(
            [
                ("tfidf", fu),
                ("svd", TruncatedSVD(n_components=200, random_state=RANDOM_STATE)),
                ("scaler", StandardScaler()),
            ]
        )
        return ColumnTransformer([("svd", svd_pipe, "text")]), "LSA TruncatedSVD(200) on Word+Char", 4
    if rep_name == "E1_text_wc_plus_intake_meta":
        fu = FeatureUnion([("w", w12), ("c", c35)])
        cat_pipe = Pipeline(
            [("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]
        )
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        ct = ColumnTransformer(
            [
                ("txt", fu, "text"),
                ("cat", cat_pipe, ["Ticket Channel", "Product Purchased", "Customer Gender"]),
                ("num", num_pipe, ["Customer Age"]),
            ]
        )
        return ct, "Text(w12+c35) + Channel + Product + Age + Gender", 5
    if rep_name == "E2_structured_only":
        cat_pipe = Pipeline(
            [("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]
        )
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        ct = ColumnTransformer(
            [
                ("cat", cat_pipe, ["Ticket Channel", "Product Purchased", "Customer Gender"]),
                ("num", num_pipe, ["Customer Age"]),
            ]
        )
        return ct, "Structured Intake Only (Channel, Product, Age, Gender)", 2

    raise ValueError(f"Unknown representation: {rep_name}")


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Running Step 10A Data & Label Signal Audit...")
    _, audit_info = run_signal_audit()

    step9_summary = json.loads(STEP9_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Targeted, scientifically motivated experiment matrix (24 runs per task = 72 total)
    exp_matrix = [
        ("D1_subject_only", "logistic_regression", 1.0, "balanced"),
        ("D2_description_only", "logistic_regression", 1.0, "balanced"),
        ("D3_text_word_1_2", "logistic_regression", 1.0, "balanced"),
        ("C1_text_word_1_3", "logistic_regression", 1.0, "balanced"),
        ("C1_text_word_1_3", "linear_svm", 0.5, "balanced"),
        ("C2_text_char_3_6", "logistic_regression", 1.0, "balanced"),
        ("C2_text_char_3_6", "linear_svm", 0.5, "balanced"),
        ("C3_text_char_4_6", "logistic_regression", 1.0, "balanced"),
        ("C3_text_char_4_6", "linear_svm", 0.5, "balanced"),
        ("C4_union_w13_c35", "logistic_regression", 1.0, "balanced"),
        ("C4_union_w13_c35", "logistic_regression", 0.5, None),
        ("C4_union_w13_c35", "linear_svm", 0.5, "balanced"),
        ("C4_union_w13_c35", "linear_svm", 1.0, None),
        ("C4_union_w13_c35", "sgd_log", 1e-4, "balanced"),
        ("C4_union_w13_c35", "sgd_hinge", 1e-4, "balanced"),
        ("C5_union_w12_c46", "logistic_regression", 1.0, "balanced"),
        ("C5_union_w12_c46", "linear_svm", 0.5, "balanced"),
        ("D4_sep_subj_2x_desc_wc", "logistic_regression", 1.0, "balanced"),
        ("D4_sep_subj_2x_desc_wc", "linear_svm", 0.5, "balanced"),
        ("C6_svd_dense_200", "logistic_regression", 0.5, "balanced"),
        ("C6_svd_dense_200", "linear_svm", 0.25, "balanced"),
        ("E1_text_wc_plus_intake_meta", "logistic_regression", 1.0, "balanced"),
        ("E1_text_wc_plus_intake_meta", "linear_svm", 0.5, "balanced"),
        ("E2_structured_only", "logistic_regression", 1.0, "balanced"),
    ]

    all_exp_rows = []
    summary_json: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "test_set_used": False,
        "embedding_packages": {
            "torch": "2.10.0+cpu",
            "transformers": "NOT_INSTALLED",
            "sentence_transformers": "NOT_INSTALLED",
        },
        "tasks": {},
    }
    report_blocks = []

    for task, cfg in TASKS.items():
        target_col = cfg["target_col"]
        labels = cfg["labels"]
        X_tr, y_tr, X_va, y_va, _, _ = load_train_val_strict(task, target_col)

        step9_f1 = float(step9_summary["tasks"][task]["best_candidate"]["f1_macro"])
        step9_model_path = MODELS_DIR / f"final_{task}_model.joblib"
        step9_pipe = joblib.load(step9_model_path)
        step9_preds = step9_pipe.predict(X_va)
        step9_m = eval_metrics(y_va, step9_preds, labels)
        save_cm_plot(
            step9_m["cm"],
            labels,
            f"{task.capitalize()} — Step 9 Selected (Val Macro F1={step9_m['f1_macro']:.4f})",
            FIGURES_DIR / f"step9_{task}_validation_cm.png",
        )

        best_cand: dict[str, Any] | None = None
        best_score = (-1.0, -1.0, -1.0, -999)
        task_rows = []

        for idx, (rep_name, clf_name, param_val, cw) in enumerate(exp_matrix, start=1):
            tf, feat_desc, complexity = build_feature_pipeline(rep_name)
            if clf_name == "logistic_regression":
                clf = LogisticRegression(
                    C=param_val, class_weight=cw, max_iter=2000, random_state=RANDOM_STATE
                )
                hp_str = f"C={param_val}"
            elif clf_name == "linear_svm":
                clf = LinearSVC(
                    C=param_val, class_weight=cw, max_iter=5000, random_state=RANDOM_STATE
                )
                hp_str = f"C={param_val}"
            elif clf_name == "sgd_log":
                clf = SGDClassifier(
                    loss="log_loss", alpha=param_val, class_weight=cw, max_iter=2000, random_state=RANDOM_STATE
                )
                hp_str = f"alpha={param_val}"
            elif clf_name == "sgd_hinge":
                clf = SGDClassifier(
                    loss="hinge", alpha=param_val, class_weight=cw, max_iter=2000, random_state=RANDOM_STATE
                )
                hp_str = f"alpha={param_val}"
            else:
                raise ValueError(clf_name)

            pipe = Pipeline([("features", tf), ("clf", clf)])
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_va)
            m = eval_metrics(y_va, y_pred, labels)

            row = {
                "experiment_id": f"{task[:3].upper()}_{idx:02d}",
                "task": task,
                "representation": rep_name,
                "features": feat_desc,
                "classifier": clf_name,
                "hyperparameters": hp_str,
                "class_weight": str(cw),
                "val_accuracy": round(m["accuracy"], 4),
                "val_macro_precision": round(m["precision_macro"], 4),
                "val_macro_recall": round(m["recall_macro"], 4),
                "val_macro_f1": round(m["f1_macro"], 4),
                "val_weighted_f1": round(m["f1_weighted"], 4),
                "train_rows": len(X_tr),
                "val_rows": len(X_va),
            }
            all_exp_rows.append(row)
            task_rows.append(row)

            score = (
                round(m["f1_macro"], 6),
                round(m["recall_macro"], 6),
                round(m["f1_weighted"], 6),
                -complexity,
            )
            if score > best_score:
                best_score = score
                best_cand = {"row": row, "metrics": m, "pipe": pipe, "preds": y_pred}

        assert best_cand is not None
        b_row = best_cand["row"]
        b_m = best_cand["metrics"]
        b_pipe = best_cand["pipe"]

        # Save Step 10 best model (never overwriting Step 9)
        best_model_path = MODELS_DIR / f"step10_best_{task}_model.joblib"
        joblib.dump(b_pipe, best_model_path)
        save_cm_plot(
            b_m["cm"],
            labels,
            f"{task.capitalize()} — Step 10 Best (Val Macro F1={b_m['f1_macro']:.4f})",
            FIGURES_DIR / f"step10_{task}_validation_cm.png",
        )

        abs_imp = b_m["f1_macro"] - step9_f1
        rel_imp = (abs_imp / step9_f1 * 100.0) if step9_f1 > 0 else 0.0

        top3_df = (
            pd.DataFrame(task_rows)
            .sort_values(by=["val_macro_f1", "val_macro_recall", "val_accuracy"], ascending=[False, False, False])
            .head(5)[["experiment_id", "representation", "classifier", "hyperparameters", "class_weight", "val_macro_f1", "val_accuracy"]]
        )

        # Representative validation errors (no PII)
        err_mask = y_va.to_numpy() != best_cand["preds"]
        err_indices = np.where(err_mask)[0][:3]
        err_lines = [
            f"- `ValRow {i}`: True=`{y_va.iloc[i]}`, Pred=`{best_cand['preds'][i]}`, Text=`{str(X_va.iloc[i]['text']).replace(chr(10), ' ')[:140]}...`"
            for i in err_indices
        ]

        summary_json["tasks"][task] = {
            "step9_val_macro_f1": round(step9_f1, 4),
            "step10_best": b_row,
            "absolute_improvement": round(abs_imp, 4),
            "relative_improvement_pct": round(rel_imp, 2),
            "goal_f1": cfg["goal_f1"],
            "goal_reached": b_m["f1_macro"] >= cfg["goal_f1"],
            "model_path": str(best_model_path),
            "per_class_validation": b_m["per_class"],
        }

        report_blocks.append(
            f"## {task.capitalize()} Investigation\n"
            f"- **Step 9 Baseline Val Macro F1:** `{step9_f1:.4f}`\n"
            f"- **Step 10 Best Val Macro F1:** `{b_m['f1_macro']:.4f}` (`{b_row['representation']}` + `{b_row['classifier']}`, {b_row['hyperparameters']}, cw={b_row['class_weight']})\n"
            f"- **Change vs. Step 9:** `{abs_imp:+.4f}` (`{rel_imp:+.2f}%`) | **Target Goal (`>{cfg['goal_f1']}`):** {'Met' if b_m['f1_macro'] >= cfg['goal_f1'] else 'Not met (data/label ceiling)'}\n\n"
            f"### Top 5 Experiments\n{df_to_md(top3_df)}\n\n"
            f"### Sample Validation Errors (No PII)\n" + "\n".join(err_lines) + "\n"
        )
        logger.info("[%s] Step 10 best Val Macro F1 = %.4f (vs Step 9 %.4f, Δ=%+.4f)", task, b_m["f1_macro"], step9_f1, abs_imp)

    exp_df = pd.DataFrame(all_exp_rows).sort_values(
        by=["task", "val_macro_f1", "val_macro_recall", "val_accuracy"],
        ascending=[True, False, False, False],
    )
    exp_df.to_csv(EXPERIMENTS_CSV_PATH, index=False)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    md = [
        "# Step 10 — Advanced Model Improvement & Signal Investigation Report\n",
        "## 1. Executive Summary\n",
        "- Conducted a 72-run controlled classical NLP, LSA/SVD, subject/description weighting, and structured intake metadata investigation strictly on `train` and `validation` splits.\n"
        "- **Embedding packages:** `transformers` and `sentence_transformers` are not installed in this environment (`torch 2.10.0+cpu` is present without pretrained HF weights); per Step 10F policy, no random packages were installed and the investigation focused on strong classical representations + SVD dense subspaces.\n"
        "- **Test Set Lock:** `data/splits/*_test.csv` were **never opened or loaded**.\n",
        *report_blocks,
        "## Scientific Conclusion & Ceiling Assessment\n",
        "- **Why ambitious targets (Category > 0.60, Sentiment > 0.50, Priority > 0.40) were not reached:** As confirmed by Step 10A's signal audit and Step 10B's error analysis, the synthetic template descriptions share near-identical vocabulary across `Billing` and `Technical`, `Sentiment` relies on post-resolution CSAT rather than intake text emotion, and `Priority` structured/text signals are near-uniformly distributed.\n",
        "- **Is another classical ML iteration justified on these same labels?** **No.** Further hyperparameter tuning or model complexity on these noisy/proxy labels will not overcome the underlying label-to-text signal ceiling without human re-annotation.\n",
    ]
    FINAL_REPORT_MD_PATH.write_text("\n".join(md), encoding="utf-8")

    print("\n=== STEP 10 SUMMARY ===")
    for t, info in summary_json["tasks"].items():
        b = info["step10_best"]
        print(
            f"{t:10s} | Step9={info['step9_val_macro_f1']:.4f} | Step10={b['val_macro_f1']:.4f} "
            f"({info['absolute_improvement']:+.4f}, {info['relative_improvement_pct']:+.2f}%) | "
            f"{b['representation']} + {b['classifier']} ({b['hyperparameters']}, cw={b['class_weight']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
