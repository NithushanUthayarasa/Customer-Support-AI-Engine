"""Step 6: Group-Aware Leakage-Safe Train / Validation / Test Splitting.

Neirah Tech Solution — Customer Support Intelligence

Reads the three Step 5 task-specific ML datasets:
- ``data/processed/ml_category_dataset.csv``
- ``data/processed/ml_sentiment_dataset.csv``
- ``data/processed/ml_priority_dataset.csv``

Splits each dataset independently into ~70% train / ~15% validation / ~15% test
while enforcing strict ``Text Group ID`` isolation (no Text Group ID or Ticket ID
ever appears in more than one split within a task).

Outputs:
- ``data/splits/{task}_{train,validation,test}.csv`` (9 files)
- ``data/splits/split_manifest.csv``
- ``reports/step_06_split_report.md``
- ``reports/step_06_split_summary.json``
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

RANDOM_STATE = 42
N_CANDIDATES = 50
TARGET_TRAIN_RATIO = 0.70
TARGET_VAL_RATIO = 0.15
TARGET_TEST_RATIO = 0.15

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"

REPORT_PATH = REPORTS_DIR / "step_06_split_report.md"
SUMMARY_JSON_PATH = REPORTS_DIR / "step_06_split_summary.json"
MANIFEST_PATH = SPLITS_DIR / "split_manifest.csv"

TASK_CONFIGS = {
    "category": {
        "input_file": "ml_category_dataset.csv",
        "target_col": "Ticket_Category",
        "valid_classes": {"Billing", "Technical", "Account", "Service", "General"},
    },
    "sentiment": {
        "input_file": "ml_sentiment_dataset.csv",
        "target_col": "Sentiment",
        "valid_classes": {"Positive", "Neutral", "Negative"},
    },
    "priority": {
        "input_file": "ml_priority_dataset.csv",
        "target_col": "Ticket_Priority",
        "valid_classes": {"Low", "Medium", "High", "Critical"},
    },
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


def class_dist_table(series: pd.Series) -> pd.DataFrame:
    """Return Class | Count | % DataFrame."""
    vc = series.value_counts().sort_index()
    pct = (vc / vc.sum()) * 100.0
    return pd.DataFrame(
        {
            "Class": [str(k) for k in vc.index],
            "Count": vc.values.astype(int),
            "%": [f"{p:.2f}%" for p in pct.values],
        }
    )


def select_best_group_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float,
    target_first_ratio: float,
    seed: int,
    overall_dist: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically evaluate GroupShuffleSplit candidates for class & size balance."""
    gss = GroupShuffleSplit(
        n_splits=N_CANDIDATES, test_size=test_size, random_state=seed
    )
    groups = df["Text Group ID"]
    y = df[target_col]

    best_score = float("inf")
    best_pair = None

    for idx_a, idx_b in gss.split(df, y, groups):
        dist_a = y.iloc[idx_a].value_counts(normalize=True).reindex(overall_dist.index, fill_value=0.0)
        dist_b = y.iloc[idx_b].value_counts(normalize=True).reindex(overall_dist.index, fill_value=0.0)

        max_class_dev = max(
            float((dist_a - overall_dist).abs().max()),
            float((dist_b - overall_dist).abs().max()),
        )
        ratio_dev = abs(len(idx_a) / len(df) - target_first_ratio)
        score = max_class_dev + 0.5 * ratio_dev

        if score < best_score:
            best_score = score
            best_pair = (idx_a, idx_b)

    assert best_pair is not None
    return best_pair


def validate_splits(
    task: str,
    df_full: pd.DataFrame,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    target_col: str,
    valid_classes: set[str],
) -> dict:
    """Enforce all leakage, completeness, and integrity checks."""
    # C. Missing rows check
    if len(df_train) + len(df_val) + len(df_test) != len(df_full):
        raise ValueError(f"[{task}] Row count mismatch after splitting.")

    # D. Duplicate IDs within splits
    for split_name, part in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        if part["Ticket ID"].isna().any():
            raise ValueError(f"[{task}] Missing Ticket IDs in {split_name}.")
        if part["Ticket ID"].duplicated().any():
            raise ValueError(f"[{task}] Duplicate Ticket IDs in {split_name}.")
        if part["text"].isna().any() or (part["text"].astype(str).str.strip() == "").any():
            raise ValueError(f"[{task}] Empty text found in {split_name}.")
        bad_labels = set(part[target_col].unique()) - valid_classes
        if bad_labels:
            raise ValueError(f"[{task}] Invalid target labels in {split_name}: {bad_labels}")

    # A. Group leakage check
    g_tr = set(df_train["Text Group ID"])
    g_va = set(df_val["Text Group ID"])
    g_te = set(df_test["Text Group ID"])
    g_tr_va = len(g_tr & g_va)
    g_tr_te = len(g_tr & g_te)
    g_va_te = len(g_va & g_te)
    if g_tr_va or g_tr_te or g_va_te:
        raise ValueError(
            f"[{task}] Group leakage detected! Overlaps: tr&va={g_tr_va}, tr&te={g_tr_te}, va&te={g_va_te}"
        )

    # B. Ticket ID leakage check
    id_tr = set(df_train["Ticket ID"])
    id_va = set(df_val["Ticket ID"])
    id_te = set(df_test["Ticket ID"])
    id_tr_va = len(id_tr & id_va)
    id_tr_te = len(id_tr & id_te)
    id_va_te = len(id_va & id_te)
    if id_tr_va or id_tr_te or id_va_te:
        raise ValueError(
            f"[{task}] Ticket ID leakage detected! Overlaps: tr&va={id_tr_va}, tr&te={id_tr_te}, va&te={id_va_te}"
        )

    return {
        "group_overlap_train_val": g_tr_va,
        "group_overlap_train_test": g_tr_te,
        "group_overlap_val_test": g_va_te,
        "ticket_id_overlap_train_val": id_tr_va,
        "ticket_id_overlap_train_test": id_tr_te,
        "ticket_id_overlap_val_test": id_va_te,
    }


def main() -> int:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_parts = []
    summary_data = {"seed": RANDOM_STATE, "tasks": {}}
    report_sections = []

    for task_idx, (task, cfg) in enumerate(TASK_CONFIGS.items()):
        in_path = PROCESSED_DIR / cfg["input_file"]
        target_col = cfg["target_col"]
        valid_classes = cfg["valid_classes"]

        df = pd.read_csv(in_path)
        logger.info("Loaded %s: %d rows x %d cols", task, *df.shape)

        overall_dist = df[target_col].value_counts(normalize=True)

        # Stage 1: ~70% train vs ~30% temp
        train_idx, temp_idx = select_best_group_split(
            df=df,
            target_col=target_col,
            test_size=TARGET_VAL_RATIO + TARGET_TEST_RATIO,
            target_first_ratio=TARGET_TRAIN_RATIO,
            seed=RANDOM_STATE + task_idx * 100,
            overall_dist=overall_dist,
        )
        df_train = df.iloc[train_idx].copy()
        df_temp = df.iloc[temp_idx].copy().reset_index(drop=True)

        # Stage 2: ~50/50 split of temp -> ~15% val, ~15% test
        val_idx, test_idx = select_best_group_split(
            df=df_temp,
            target_col=target_col,
            test_size=0.50,
            target_first_ratio=0.50,
            seed=RANDOM_STATE + 1000 + task_idx * 100,
            overall_dist=overall_dist,
        )
        df_val = df_temp.iloc[val_idx].copy()
        df_test = df_temp.iloc[test_idx].copy()

        # Validate
        leakage = validate_splits(task, df, df_train, df_val, df_test, target_col, valid_classes)

        # Save split CSVs
        df_train.to_csv(SPLITS_DIR / f"{task}_train.csv", index=False)
        df_val.to_csv(SPLITS_DIR / f"{task}_validation.csv", index=False)
        df_test.to_csv(SPLITS_DIR / f"{task}_test.csv", index=False)

        # Manifest entries
        for split_name, part in [("train", df_train), ("validation", df_val), ("test", df_test)]:
            m = part[["Ticket ID", "Text Group ID"]].copy()
            m["Task"] = task
            m["Split"] = split_name
            manifest_parts.append(m)

        # Summary JSON entry
        n_total = len(df)
        summary_data["tasks"][task] = {
            "total_rows": n_total,
            "train_rows": len(df_train),
            "validation_rows": len(df_val),
            "test_rows": len(df_test),
            "total_groups": int(df["Text Group ID"].nunique()),
            "train_groups": int(df_train["Text Group ID"].nunique()),
            "validation_groups": int(df_val["Text Group ID"].nunique()),
            "test_groups": int(df_test["Text Group ID"].nunique()),
            "class_counts": {
                "overall": {str(k): int(v) for k, v in df[target_col].value_counts().items()},
                "train": {str(k): int(v) for k, v in df_train[target_col].value_counts().items()},
                "validation": {str(k): int(v) for k, v in df_val[target_col].value_counts().items()},
                "test": {str(k): int(v) for k, v in df_test[target_col].value_counts().items()},
            },
            "leakage_checks": leakage,
        }

        # Print verification
        print(f"\n=== {task.upper()} SPLIT VERIFICATION ===")
        print(f"Rows: {n_total} == {len(df_train)} + {len(df_val)} + {len(df_test)} ({len(df_train)+len(df_val)+len(df_test)})")
        print(
            f"Groups: total={df['Text Group ID'].nunique()}, "
            f"train={df_train['Text Group ID'].nunique()}, "
            f"val={df_val['Text Group ID'].nunique()}, "
            f"test={df_test['Text Group ID'].nunique()}"
        )
        print(f"Group overlaps: {leakage['group_overlap_train_val']}, {leakage['group_overlap_train_test']}, {leakage['group_overlap_val_test']}")
        print(f"Ticket ID overlaps: {leakage['ticket_id_overlap_train_val']}, {leakage['ticket_id_overlap_train_test']}, {leakage['ticket_id_overlap_val_test']}")

        # Report section
        sec = [
            f"## {task.capitalize()} Split (`{target_col}`)\n",
            f"- **Total rows:** {n_total:,} | **Total Text Groups:** {df['Text Group ID'].nunique():,}",
            f"- **Train:** {len(df_train):,} ({len(df_train)/n_total*100:.2f}%), {df_train['Text Group ID'].nunique():,} groups",
            f"- **Validation:** {len(df_val):,} ({len(df_val)/n_total*100:.2f}%), {df_val['Text Group ID'].nunique():,} groups",
            f"- **Test:** {len(df_test):,} ({len(df_test)/n_total*100:.2f}%), {df_test['Text Group ID'].nunique():,} groups",
            "- **Cross-split `Text Group ID` overlap:** `0` | **Cross-split `Ticket ID` overlap:** `0`\n",
            "### Overall distribution\n" + df_to_md(class_dist_table(df[target_col])) + "\n",
            "### Train\n" + df_to_md(class_dist_table(df_train[target_col])) + "\n",
            "### Validation\n" + df_to_md(class_dist_table(df_val[target_col])) + "\n",
            "### Test\n" + df_to_md(class_dist_table(df_test[target_col])) + "\n",
        ]
        report_sections.append("\n".join(sec))

    # Save manifest & JSON summary
    manifest_df = pd.concat(manifest_parts, axis=0, ignore_index=True)
    manifest_df.to_csv(MANIFEST_PATH, index=False)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

    # Save markdown report
    md = [
        "# Step 6 — Group-Aware Leakage-Safe Split Report\n",
        "## A. Methodology\n",
        "- **Why row-level splitting is unsafe:** Identical normalized ticket descriptions (`Text Group ID`) appear multiple times in the dataset; row-level random splitting would place identical text in both train and test sets, inflating evaluation metrics via memorization.",
        "- **Group isolation:** All records sharing a `Text Group ID` are assigned to exactly one split (`train`, `validation`, or `test`) within each task.",
        "- **Cross-task overlap:** The same `Ticket ID` may appear in different task datasets (e.g., Category and Priority) because tasks are modeled independently; isolation is enforced strictly *within* each task.",
        f"- **Candidate-selection strategy:** Deterministic `GroupShuffleSplit` (`n_splits={N_CANDIDATES}`, base `random_state={RANDOM_STATE}`) selecting the candidate split that minimizes maximum class-proportion deviation from the overall distribution while staying close to 70% / 15% / 15%.\n",
        *report_sections,
        "## E. Leakage Validation Summary\n",
        "- **All tasks (`category`, `sentiment`, `priority`):** Cross-split `Text Group ID` overlap = **0**; Cross-split `Ticket ID` overlap = **0**.\n",
        "## F. Reproducibility\n",
        "- **Script:** `src/data/06_create_leakage_safe_splits.py`",
        f"- **Base Seed:** `{RANDOM_STATE}`",
        "- **Outputs:** `data/splits/{category,sentiment,priority}_{train,validation,test}.csv`, `data/splits/split_manifest.csv`, `reports/step_06_split_summary.json`\n",
    ]
    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    logger.info("Saved split report: %s", REPORT_PATH)
    logger.info("Saved split summary JSON: %s", SUMMARY_JSON_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
