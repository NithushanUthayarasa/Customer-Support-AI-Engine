"""Step 5: ML Dataset Construction & Leakage-Safe Preparation.

Neirah Tech Solution — Customer Support Intelligence

Reads the Step 4 annotated dataset (``data/processed/customer_support_4000_annotated.csv``),
enforces an intake-time leakage policy, constructs deterministic modeling text,
builds three task-specific ML datasets (without splitting or model training):
- ``data/processed/ml_category_dataset.csv``
- ``data/processed/ml_sentiment_dataset.csv``
- ``data/processed/ml_priority_dataset.csv``

And generates:
- ``reports/step_05_feature_policy.md``
- ``reports/step_05_ml_dataset_report.md``
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

EXPECTED_SOURCE_ROWS = 4000
EXPECTED_SOURCE_COLS = 41

# Columns strictly forbidden from appearing in any ML dataset as features
FORBIDDEN_LEAKAGE_AND_PII_COLS = {
    "Resolution",
    "Time to Resolution",
    "Customer Satisfaction Rating",
    "First Response Time",
    "Ticket Status",
    "Customer Name",
    "Customer Email",
    "Date of Purchase",
    "Date of Purchase Parsed",
    "Ticket Type",
    "Ticket Priority",
    "Ticket Description",
    "Category_Annotation_Method",
    "Category_Review_Status",
    "Category_Annotation_Reason",
    "Sentiment_Annotation_Method",
    "Sentiment_Review_Status",
    "Priority_Annotation_Method",
    "Priority_Review_Status",
    "Priority_Conflict_Flag",
    "Text_Group_Size",
    "Text_Group_Conflict_Flag",
    "Text_Group_Conflict_Reason",
}

INTAKE_FEATURE_COLS = [
    "text",
    "Ticket Subject",
    "Ticket Description Clean",
    "Product Purchased",
    "Ticket Channel",
    "Customer Age",
    "Customer Gender",
]
TRACE_COLS = ["Ticket ID", "Text Group ID"]

VALID_CATEGORY_CLASSES = {"Billing", "Technical", "Account", "Service", "General"}
VALID_SENTIMENT_CLASSES = {"Positive", "Neutral", "Negative"}
VALID_PRIORITY_CLASSES = {"Low", "Medium", "High", "Critical"}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "data" / "processed" / "customer_support_4000_annotated.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

CAT_OUT_PATH = PROCESSED_DIR / "ml_category_dataset.csv"
SENT_OUT_PATH = PROCESSED_DIR / "ml_sentiment_dataset.csv"
PRIO_OUT_PATH = PROCESSED_DIR / "ml_priority_dataset.csv"

FEATURE_POLICY_PATH = REPORTS_DIR / "step_05_feature_policy.md"
DATASET_REPORT_PATH = REPORTS_DIR / "step_05_ml_dataset_report.md"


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


def build_intake_text(df: pd.DataFrame) -> pd.Series:
    """Construct deterministic intake-time modeling text."""
    subj = df["Ticket Subject"].fillna("").astype(str).str.strip()
    desc = df["Ticket Description Clean"].fillna("").astype(str).str.strip()
    return "Subject: " + subj + "\nDescription: " + desc


def validate_task_dataset(
    df_task: pd.DataFrame,
    target_col: str,
    valid_classes: set[str],
    other_target_cols: set[str],
    source_ids: set[int],
) -> None:
    """Validate task dataset integrity, target validity, and leakage rules."""
    if df_task.empty:
        raise ValueError(f"Task dataset for {target_col} is empty.")
    if df_task["Ticket ID"].isna().any():
        raise ValueError(f"Missing Ticket IDs in {target_col} dataset.")
    if df_task["Ticket ID"].duplicated().any():
        raise ValueError(f"Duplicate Ticket IDs in {target_col} dataset.")
    if not set(df_task["Ticket ID"]).issubset(source_ids):
        raise ValueError(f"Untraceable Ticket IDs in {target_col} dataset.")
    if df_task["text"].isna().any() or (df_task["text"].str.strip() == "").any():
        raise ValueError(f"Empty text found in {target_col} dataset.")

    forbidden_present = (FORBIDDEN_LEAKAGE_AND_PII_COLS | other_target_cols) & set(df_task.columns)
    if forbidden_present:
        raise ValueError(
            f"Forbidden leakage/PII columns found in {target_col} dataset: {forbidden_present}"
        )

    observed_targets = set(df_task[target_col].dropna().unique())
    if not observed_targets.issubset(valid_classes):
        raise ValueError(
            f"Invalid target values in {target_col}: {observed_targets - valid_classes}"
        )
    if df_task[target_col].isna().any():
        raise ValueError(f"Null target values found in {target_col} dataset.")


def write_feature_policy() -> None:
    """Write reports/step_05_feature_policy.md covering all fields."""
    rows = [
        ("Ticket Subject", "Intake text", "Yes", "Available at ticket creation; combined into `text`."),
        ("Ticket Description Clean", "Intake text", "Yes", "Placeholder-cleaned intake text; combined into `text`."),
        ("Ticket Description", "Raw intake text", "No (Traceability only)", "Contains `{product_purchased}` template artifacts; replaced by `Ticket Description Clean`."),
        ("Product Purchased", "Intake metadata", "Yes", "Available at ticket creation; optional categorical feature."),
        ("Ticket Channel", "Intake metadata", "Yes", "Channel of ticket submission (Email, Phone, Chat, Social media)."),
        ("Customer Age", "Intake customer metadata", "Yes (Optional)", "Available at intake; numeric demographic feature."),
        ("Customer Gender", "Intake customer metadata", "Yes (Optional)", "Available at intake; categorical demographic feature."),
        ("Date of Purchase", "Historical purchase date", "No", "Excluded from baseline intake models (no ticket creation timestamp to compute tenure safely)."),
        ("Resolution", "Post-outcome", "No", "Target leakage: created after ticket resolution."),
        ("Time to Resolution", "Post-outcome", "No", "Target leakage: post-resolution timestamp."),
        ("Customer Satisfaction Rating", "Post-outcome", "No", "Target leakage: post-resolution survey (used only as Step 4 sentiment proxy target)."),
        ("First Response Time", "Post-triage", "No", "Leakage: occurs after intake/triage."),
        ("Ticket Status", "Process state", "No", "Leakage: post-intake lifecycle state."),
        ("Customer Name", "PII", "No", "Privacy risk and non-generalizable identifier."),
        ("Customer Email", "PII", "No", "Privacy risk and non-generalizable identifier."),
        ("Ticket ID", "Identifier", "No (Traceability only)", "Unique row key retained only for record traceability."),
        ("Text Group ID", "Grouping key", "No (Splitting key only)", "Used in Step 6 for leakage-safe group splitting."),
        ("Ticket Type / Ticket Priority (raw)", "Source targets", "No", "Source label columns; replaced by task-specific targets."),
        ("Ticket_Category / Sentiment / Ticket_Priority", "Targets", "No", "Prediction targets; never used as input features."),
        ("Annotation & Review / Conflict Flags", "Annotation metadata", "No", "Post-annotation metadata; excluded from ML inputs."),
    ]
    df_pol = pd.DataFrame(rows, columns=["Field", "Role", "Allowed as Feature?", "Reason"])
    content = (
        "# Step 5 — Intake-Time Feature & Leakage Policy\n\n"
        "**Project:** Neirah Tech Solution — Customer Support Intelligence  \n"
        "**Principle:** All models predict at **ticket intake time**. Post-outcome fields, PII, identifiers, and annotation metadata are strictly excluded from model inputs.\n\n"
        + df_to_md(df_pol)
        + "\n"
    )
    FEATURE_POLICY_PATH.write_text(content, encoding="utf-8")


def dist_table(series: pd.Series, col_name: str) -> pd.DataFrame:
    """Return count and percentage distribution DataFrame."""
    vc = series.value_counts()
    pct = series.value_counts(normalize=True) * 100.0
    return pd.DataFrame(
        {
            col_name: [str(k) for k in vc.index],
            "Count": vc.values,
            "Percentage": [f"{p:.2f}%" for p in pct.values],
        }
    )


def write_dataset_report(
    df_src: pd.DataFrame,
    df_cat: pd.DataFrame,
    df_sent: pd.DataFrame,
    df_prio: pd.DataFrame,
    cat_excluded: int,
    sent_excluded: int,
    prio_excluded: int,
) -> None:
    """Write reports/step_05_ml_dataset_report.md."""
    n_src = len(df_src)

    def group_stats(d: pd.DataFrame) -> tuple[int, int, int]:
        u_ids = int(d["Ticket ID"].nunique())
        u_grps = int(d["Text Group ID"].nunique())
        multi = int((d["Text Group ID"].value_counts() > 1).sum())
        return u_ids, u_grps, multi

    c_ids, c_grps, c_multi = group_stats(df_cat)
    s_ids, s_grps, s_multi = group_stats(df_sent)
    p_ids, p_grps, p_multi = group_stats(df_prio)

    md = [
        "# Step 5 — ML Dataset Construction Report\n",
        "## 1. Dataset Overview\n",
        f"- **Source dataset:** `{SOURCE_PATH}` ({n_src:,} rows × {df_src.shape[1]} columns)",
        f"- **Category dataset (`ml_category_dataset.csv`):** {len(df_cat):,} rows × {df_cat.shape[1]} columns (excluded `NEEDS_REVIEW`: {cat_excluded:,})",
        f"- **Sentiment dataset (`ml_sentiment_dataset.csv`):** {len(df_sent):,} rows × {df_sent.shape[1]} columns (excluded `NEEDS_REVIEW`: {sent_excluded:,})",
        f"- **Priority dataset (`ml_priority_dataset.csv`):** {len(df_prio):,} rows × {df_prio.shape[1]} columns (excluded `Priority_Conflict_Flag=True`: {prio_excluded:,})\n",
        "## 2. Category Dataset (`Ticket_Category`)\n",
        df_to_md(dist_table(df_cat["Ticket_Category"], "Ticket_Category")) + "\n",
        f"- **Note:** `NEEDS_REVIEW` records ({cat_excluded:,} rows from `Cancellation request` and `Product inquiry`) were excluded rather than silently mapped.\n",
        "## 3. Sentiment Dataset (`Sentiment`)\n",
        "> **Proxy Label Warning:** `Sentiment` labels in this dataset are derived from post-resolution `Customer Satisfaction Rating` (1–2 Negative, 3 Neutral, 4–5 Positive) and are **proxy labels**, not human-annotated intake linguistic sentiment.\n",
        df_to_md(dist_table(df_sent["Sentiment"], "Sentiment")) + "\n",
        f"- **Excluded `NEEDS_REVIEW` (missing CSAT):** {sent_excluded:,} rows.\n",
        "## 4. Priority Dataset (`Ticket_Priority`)\n",
        df_to_md(dist_table(df_prio["Ticket_Priority"], "Ticket_Priority")) + "\n",
        f"- **Excluded priority-conflicting text-group records:** {prio_excluded:,} rows.\n",
        "## 5. Text Construction\n",
        "- **Format:** `Subject: <Ticket Subject>\\nDescription: <Ticket Description Clean>`",
        "- **Placeholder policy:** Uses `Ticket Description Clean` (template placeholders removed in Step 3) while preserving raw `Ticket Description` in earlier artifacts for traceability.\n",
        "## 6. Leakage Prevention & PII Protection\n",
        "- **Excluded post-outcome / leakage fields:** `Resolution`, `Time to Resolution`, `Customer Satisfaction Rating`, `First Response Time`, `Ticket Status`, `Date of Purchase`, and all annotation/review metadata.",
        "- **Excluded PII:** `Customer Name` and `Customer Email` are confirmed absent from all three ML datasets.",
        "- **Target isolation:** Each task dataset contains only its own target column.\n",
        "## 7. Duplicate / Text Group Information\n",
        "Duplicate `Text Group ID`s are intentionally retained (except priority-conflicting groups in the Priority dataset) so that **Step 6 (Group-Aware Splitting)** can prevent cross-split leakage:\n",
        f"- **Category dataset:** {c_ids:,} unique Ticket IDs, {c_grps:,} unique Text Group IDs, {c_multi} multi-record text groups.",
        f"- **Sentiment dataset:** {s_ids:,} unique Ticket IDs, {s_grps:,} unique Text Group IDs, {s_multi} multi-record text groups.",
        f"- **Priority dataset:** {p_ids:,} unique Ticket IDs, {p_grps:,} unique Text Group IDs, {p_multi} multi-record text groups.\n",
        "## 8. Next Step\n",
        "- **Step 6 — Group-Aware Leakage-Safe Train/Validation/Test Splitting** (no splits or models created in Step 5).\n",
    ]
    DATASET_REPORT_PATH.write_text("\n".join(md), encoding="utf-8")


def main() -> int:
    logger.info("Loading Step 4 annotated dataset: %s", SOURCE_PATH)
    df = pd.read_csv(SOURCE_PATH)
    if df.shape != (EXPECTED_SOURCE_ROWS, EXPECTED_SOURCE_COLS):
        raise ValueError(
            f"Unexpected shape {df.shape}; expected ({EXPECTED_SOURCE_ROWS}, {EXPECTED_SOURCE_COLS})."
        )
    if df["Ticket ID"].nunique() != EXPECTED_SOURCE_ROWS:
        raise ValueError("Source dataset has duplicate Ticket IDs.")

    source_ids = set(df["Ticket ID"])
    df = df.copy()
    df["text"] = build_intake_text(df)

    base_cols = TRACE_COLS + INTAKE_FEATURE_COLS

    # 1. Category dataset
    df_cat = df[df["Ticket_Category"].isin(VALID_CATEGORY_CLASSES)][
        base_cols + ["Ticket_Category"]
    ].copy()
    cat_excluded = len(df) - len(df_cat)

    # 2. Sentiment dataset
    df_sent = df[df["Sentiment"].isin(VALID_SENTIMENT_CLASSES)][
        base_cols + ["Sentiment"]
    ].copy()
    sent_excluded = len(df) - len(df_sent)

    # 3. Priority dataset (exclude Priority_Conflict_Flag == True)
    df_prio = df[~df["Priority_Conflict_Flag"].astype(bool)][
        base_cols + ["Ticket_Priority"]
    ].copy()
    prio_excluded = len(df) - len(df_prio)

    # Validate all three datasets
    validate_task_dataset(
        df_cat, "Ticket_Category", VALID_CATEGORY_CLASSES, {"Sentiment", "Ticket_Priority"}, source_ids
    )
    validate_task_dataset(
        df_sent, "Sentiment", VALID_SENTIMENT_CLASSES, {"Ticket_Category", "Ticket_Priority"}, source_ids
    )
    validate_task_dataset(
        df_prio, "Ticket_Priority", VALID_PRIORITY_CLASSES, {"Ticket_Category", "Sentiment"}, source_ids
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_cat.to_csv(CAT_OUT_PATH, index=False)
    df_sent.to_csv(SENT_OUT_PATH, index=False)
    df_prio.to_csv(PRIO_OUT_PATH, index=False)

    write_feature_policy()
    write_dataset_report(df, df_cat, df_sent, df_prio, cat_excluded, sent_excluded, prio_excluded)

    print(f"Category: rows={len(df_cat)}, excluded={cat_excluded}, counts={df_cat['Ticket_Category'].value_counts().to_dict()}")
    print(f"Sentiment: rows={len(df_sent)}, excluded={sent_excluded}, counts={df_sent['Sentiment'].value_counts().to_dict()}")
    print(f"Priority: rows={len(df_prio)}, excluded={prio_excluded}, counts={df_prio['Ticket_Priority'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
