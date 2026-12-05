"""Step 4: Annotation & Label Construction.

Neirah Tech Solution — Customer Support Intelligence

Reads the Step 3 clean-base dataset (``data/processed/customer_support_4000_clean_base.csv``),
constructs conservative, auditable intake-time labels and review flags for:
- ``Ticket_Category`` (taxonomy: Billing, Technical, Account, Service, General, or NEEDS_REVIEW)
- ``Sentiment`` (proxy from Customer Satisfaction Rating where available; NEEDS_REVIEW when missing)
- ``Ticket_Priority`` (preserved from original Ticket Priority with conflict flagging)
- ``Text Group ID`` conflict metadata

Validates all outputs and writes:
- ``data/processed/customer_support_4000_annotated.csv``
- ``reports/step_04_annotation_report.md``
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

EXPECTED_ROWS = 4000
ALLOWED_CATEGORIES = {
    "Billing",
    "Technical",
    "Account",
    "Service",
    "General",
    "NEEDS_REVIEW",
}
ALLOWED_SENTIMENTS = {"Positive", "Neutral", "Negative", "NEEDS_REVIEW"}
ALLOWED_PRIORITIES = {"Low", "Medium", "High", "Critical"}

HIGH_CONFIDENCE_CATEGORY_MAP: dict[str, tuple[str, str]] = {
    "Billing inquiry": (
        "Billing",
        "Direct semantic match: Ticket Type 'Billing inquiry' maps to Billing.",
    ),
    "Technical issue": (
        "Technical",
        "Direct semantic match: Ticket Type 'Technical issue' maps to Technical.",
    ),
    "Refund request": (
        "Billing",
        "High-confidence financial mapping: Ticket Type 'Refund request' maps to Billing.",
    ),
}

AMBIGUOUS_CATEGORY_REASONS: dict[str, str] = {
    "Cancellation request": (
        "Ambiguous intake intent: 'Cancellation request' may map to Account or Service "
        "and requires manual/text-level review."
    ),
    "Product inquiry": (
        "Ambiguous intake intent: 'Product inquiry' may map to General, Technical, or Service "
        "and requires manual/text-level review."
    ),
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_BASE_PATH = PROJECT_ROOT / "data" / "processed" / "customer_support_4000_clean_base.csv"
ANNOTATED_PATH = PROJECT_ROOT / "data" / "processed" / "customer_support_4000_annotated.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "step_04_annotation_report.md"


def df_to_md(df: pd.DataFrame, max_cell_len: int = 120) -> str:
    """Convert a DataFrame to a GitHub-flavored markdown table."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for val in row:
            text = "NaN" if pd.isna(val) else str(val)
            text = text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")
            if len(text) > max_cell_len:
                text = text[: max_cell_len - 3] + "..."
            cells.append(text)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def assign_category_row(ticket_type: str) -> tuple[str, str, str, str]:
    """Map Ticket Type to intake Ticket_Category without using post-outcome fields."""
    if ticket_type in HIGH_CONFIDENCE_CATEGORY_MAP:
        cat, reason = HIGH_CONFIDENCE_CATEGORY_MAP[ticket_type]
        return cat, "DETERMINISTIC_MAPPING", "APPROVED", reason

    reason = AMBIGUOUS_CATEGORY_REASONS.get(
        ticket_type,
        f"Unclear Ticket Type '{ticket_type}' requires manual review.",
    )
    return "NEEDS_REVIEW", "MANUAL_REVIEW_REQUIRED", "NEEDS_REVIEW", reason


def assign_sentiment_row(csat: float) -> tuple[str, str, str]:
    """Derive Sentiment proxy from Customer Satisfaction Rating; never default NaN to Neutral."""
    if pd.isna(csat):
        return "NEEDS_REVIEW", "NO_SATISFACTION_PROXY_NEEDS_REVIEW", "NEEDS_REVIEW"
    if csat in (1.0, 2.0):
        return "Negative", "SATISFACTION_RATING_PROXY", "APPROVED_PROXY"
    if csat == 3.0:
        return "Neutral", "SATISFACTION_RATING_PROXY", "APPROVED_PROXY"
    if csat in (4.0, 5.0):
        return "Positive", "SATISFACTION_RATING_PROXY", "APPROVED_PROXY"
    raise ValueError(f"Unexpected Customer Satisfaction Rating value: {csat}")


def compute_text_group_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """Compute group size and conflict flags/reasons per Text Group ID."""
    grp_sizes = df.groupby("Text Group ID")["Ticket ID"].transform("count")
    type_nunique = df.groupby("Text Group ID")["Ticket Type"].transform("nunique")
    prio_nunique = df.groupby("Text Group ID")["Ticket Priority"].transform("nunique")
    cat_nunique = df.groupby("Text Group ID")["Ticket_Category"].transform("nunique")

    df["Text_Group_Size"] = grp_sizes.astype(int)
    df["Priority_Conflict_Flag"] = prio_nunique > 1

    conflict_flags = []
    conflict_reasons = []
    for t_n, p_n, c_n in zip(type_nunique, prio_nunique, cat_nunique):
        reasons = []
        if t_n > 1:
            reasons.append("CONFLICTING_TICKET_TYPE")
        if p_n > 1:
            reasons.append("CONFLICTING_PRIORITY")
        if c_n > 1:
            reasons.append("CONFLICTING_CATEGORY")
        if len(reasons) > 1:
            reasons.append("MULTIPLE_LABELS_IN_TEXT_GROUP")

        if reasons:
            conflict_flags.append(True)
            conflict_reasons.append("|".join(reasons))
        else:
            conflict_flags.append(False)
            conflict_reasons.append("NONE")

    df["Text_Group_Conflict_Flag"] = conflict_flags
    df["Text_Group_Conflict_Reason"] = conflict_reasons
    return df


def validate_annotated_dataset(df_orig: pd.DataFrame, df_ann: pd.DataFrame) -> None:
    """Run strict integrity and consistency checks before saving outputs."""
    if len(df_ann) != EXPECTED_ROWS:
        raise ValueError(f"Row count mismatch: expected {EXPECTED_ROWS}, got {len(df_ann)}")
    if df_ann["Ticket ID"].isna().any():
        raise ValueError("Missing Ticket IDs detected.")
    if df_ann["Ticket ID"].nunique() != EXPECTED_ROWS:
        raise ValueError("Duplicate Ticket IDs detected.")
    if df_ann["Text Group ID"].isna().any():
        raise ValueError("Missing Text Group IDs detected.")

    # Verify original fields were not modified
    for col in df_orig.columns:
        if not df_orig[col].equals(df_ann[col]):
            raise ValueError(f"Original column '{col}' was modified unexpectedly.")

    # Allowed label value checks
    bad_cats = set(df_ann["Ticket_Category"].unique()) - ALLOWED_CATEGORIES
    if bad_cats:
        raise ValueError(f"Unexpected Ticket_Category values: {bad_cats}")

    bad_sents = set(df_ann["Sentiment"].unique()) - ALLOWED_SENTIMENTS
    if bad_sents:
        raise ValueError(f"Unexpected Sentiment values: {bad_sents}")

    bad_prios = set(df_ann["Ticket_Priority"].unique()) - ALLOWED_PRIORITIES
    if bad_prios:
        raise ValueError(f"Unexpected Ticket_Priority values: {bad_prios}")

    # Verify rating-derived sentiment mapping & missing rating handling
    na_mask = df_ann["Customer Satisfaction Rating"].isna()
    if not (df_ann.loc[na_mask, "Sentiment"] == "NEEDS_REVIEW").all():
        raise ValueError("Missing CSAT ratings were not mapped to NEEDS_REVIEW.")
    if not (df_ann.loc[na_mask, "Sentiment_Review_Status"] == "NEEDS_REVIEW").all():
        raise ValueError("Missing CSAT ratings must have Sentiment_Review_Status=NEEDS_REVIEW.")

    for rating, expected_sent in [(1.0, "Negative"), (2.0, "Negative"), (3.0, "Neutral"), (4.0, "Positive"), (5.0, "Positive")]:
        r_mask = df_ann["Customer Satisfaction Rating"] == rating
        if not (df_ann.loc[r_mask, "Sentiment"] == expected_sent).all():
            raise ValueError(f"CSAT {rating} did not map to {expected_sent}.")


def build_report(df_ann: pd.DataFrame) -> str:
    """Generate the Step 4 annotation markdown report."""
    n_rows, n_cols = df_ann.shape

    def count_pct_df(series: pd.Series, col_name: str) -> pd.DataFrame:
        vc = series.value_counts(dropna=False)
        pct = series.value_counts(normalize=True, dropna=False) * 100.0
        return pd.DataFrame(
            {
                col_name: [str(k) for k in vc.index],
                "Count": vc.values,
                "Percentage": [f"{p:.2f}%" for p in pct.values],
            }
        )

    cat_dist = count_pct_df(df_ann["Ticket_Category"], "Ticket_Category")
    tt_dist = count_pct_df(df_ann["Ticket Type"], "Original Ticket Type")
    cat_method_dist = count_pct_df(df_ann["Category_Annotation_Method"], "Category_Annotation_Method")
    cat_review_dist = count_pct_df(df_ann["Category_Review_Status"], "Category_Review_Status")
    cat_map_ct = pd.crosstab(df_ann["Ticket Type"], df_ann["Ticket_Category"]).reset_index()

    sent_dist = count_pct_df(df_ann["Sentiment"], "Sentiment")
    sent_method_dist = count_pct_df(df_ann["Sentiment_Annotation_Method"], "Sentiment_Annotation_Method")
    sent_review_dist = count_pct_df(df_ann["Sentiment_Review_Status"], "Sentiment_Review_Status")

    prio_dist = count_pct_df(df_ann["Ticket_Priority"], "Ticket_Priority")
    prio_review_dist = count_pct_df(df_ann["Priority_Review_Status"], "Priority_Review_Status")
    prio_conflict_count = int(df_ann["Priority_Conflict_Flag"].sum())

    # Group-level counts
    grp_df = df_ann.groupby("Text Group ID").agg(
        size=("Ticket ID", "count"),
        type_n=("Ticket Type", "nunique"),
        prio_n=("Ticket Priority", "nunique"),
        conflict=("Text_Group_Conflict_Flag", "any"),
    )
    total_groups = int(len(grp_df))
    multi_groups = int((grp_df["size"] > 1).sum())
    conflicting_groups = int(grp_df["conflict"].sum())
    type_conf_groups = int((grp_df["type_n"] > 1).sum())
    prio_conf_groups = int((grp_df["prio_n"] > 1).sum())

    md = [
        "# Step 4 — Annotation & Label Construction Report\n",
        "## A. Input\n",
        f"- **Input filename:** `{CLEAN_BASE_PATH}`",
        f"- **Number of records:** {n_rows:,}",
        f"- **Number of input columns:** 27 (output columns: {n_cols})\n",
        "## B. Category Annotation (`Ticket_Category`)\n",
        "### Final `Ticket_Category` Distribution\n" + df_to_md(cat_dist) + "\n",
        "### Original `Ticket Type` Distribution\n" + df_to_md(tt_dist) + "\n",
        "### Mapping Table (`Ticket Type` → `Ticket_Category`)\n" + df_to_md(cat_map_ct) + "\n",
        "### Category Annotation Method & Review Status\n"
        + df_to_md(cat_method_dist)
        + "\n\n"
        + df_to_md(cat_review_dist)
        + "\n",
        "- **Ambiguous cases:** `Cancellation request` (801) and `Product inquiry` (775) are marked `NEEDS_REVIEW` (`MANUAL_REVIEW_REQUIRED`) because their intake intent spans multiple target taxonomy categories (`Account`/`Service` and `General`/`Technical`/`Service`), and Step 2–3 showed weak text-to-type separation.",
        "- **Text-group conflicts:** Deterministic mappings that belong to a `Text Group ID` with conflicting `Ticket Type`s are flagged with `Category_Review_Status = NEEDS_REVIEW` while preserving the deterministic category candidate.\n",
        "## C. Sentiment Annotation (`Sentiment`)\n",
        "> **IMPORTANT PROXY WARNING:** `Customer Satisfaction Rating` is a post-resolution outcome proxy, **NOT** human-annotated linguistic sentiment at ticket intake.\n",
        "### `Sentiment` Distribution\n" + df_to_md(sent_dist) + "\n",
        "### Sentiment Annotation Method & Review Status\n"
        + df_to_md(sent_method_dist)
        + "\n\n"
        + df_to_md(sent_review_dist)
        + "\n",
        f"- **With satisfaction-rating proxy:** {int(df_ann['Customer Satisfaction Rating'].notna().sum()):,} ({df_ann['Customer Satisfaction Rating'].notna().mean()*100:.2f}%)",
        f"- **Without rating (`NEEDS_REVIEW`):** {int(df_ann['Customer Satisfaction Rating'].isna().sum()):,} ({df_ann['Customer Satisfaction Rating'].isna().mean()*100:.2f}%)\n",
        "## D. Priority Annotation (`Ticket_Priority`)\n",
        "### `Ticket_Priority` Distribution\n" + df_to_md(prio_dist) + "\n",
        "### Priority Review Status\n" + df_to_md(prio_review_dist) + "\n",
        f"- **Original labels preserved:** {n_rows:,} (100.00%)",
        f"- **Records in priority-conflicting text groups (`Priority_Conflict_Flag = True`):** {prio_conflict_count:,} ({prio_conflict_count / n_rows * 100:.2f}%)\n",
        "## E. Text-Group Conflicts\n",
        f"- **Total unique `Text Group ID`s:** {total_groups:,}",
        f"- **Multi-record text groups (`Text_Group_Size > 1`):** {multi_groups:,}",
        f"- **Conflicting text groups:** {conflicting_groups:,}",
        f"- **Groups with conflicting `Ticket Type`:** {type_conf_groups:,}",
        f"- **Groups with conflicting `Ticket Priority`:** {prio_conf_groups:,}\n",
        "## F. Annotation Quality Risks\n",
        "- **Proxy labels:** CSAT-derived sentiment reflects post-resolution satisfaction rather than intake emotional tone.",
        "- **Ambiguous category mapping:** 39.40% of rows (`Cancellation request`, `Product inquiry`) cannot be deterministically mapped without human/LLM-verified text review.",
        "- **Synthetic/template-generated text & duplicate conflicts:** Identical normalized descriptions carry conflicting `Ticket Type` and `Ticket Priority` labels.",
        "- **Lack of human annotation:** All labels are weak-supervision / rule-derived; human adjudication is required before treating them as gold ground truth.\n",
        "## G. Recommended Manual Review\n",
        f"- **Category review (`Category_Review_Status = NEEDS_REVIEW`):** {int((df_ann['Category_Review_Status'] == 'NEEDS_REVIEW').sum()):,} records",
        f"- **Sentiment review (`Sentiment_Review_Status = NEEDS_REVIEW`):** {int((df_ann['Sentiment_Review_Status'] == 'NEEDS_REVIEW').sum()):,} records",
        f"- **Priority conflict review (`Priority_Review_Status = NEEDS_REVIEW`):** {int((df_ann['Priority_Review_Status'] == 'NEEDS_REVIEW').sum()):,} records\n",
        "## H. Reproducibility\n",
        "- **Script:** `src/data/04_annotate_labels.py`",
        "- **Input:** `data/processed/customer_support_4000_clean_base.csv`",
        "- **Outputs:** `data/processed/customer_support_4000_annotated.csv`, `reports/step_04_annotation_report.md`",
        "- **Randomness:** Fully deterministic (no random sampling used in Step 4).\n",
    ]
    return "\n".join(md)


def main() -> int:
    logger.info("Loading Step 3 clean-base dataset: %s", CLEAN_BASE_PATH)
    if not CLEAN_BASE_PATH.exists():
        raise FileNotFoundError(f"Clean-base dataset not found: {CLEAN_BASE_PATH}")

    df_orig = pd.read_csv(CLEAN_BASE_PATH)
    df_ann = df_orig.copy()

    # 1. Category annotation
    cat_results = df_ann["Ticket Type"].astype(str).apply(assign_category_row)
    df_ann["Ticket_Category"] = [r[0] for r in cat_results]
    df_ann["Category_Annotation_Method"] = [r[1] for r in cat_results]
    df_ann["Category_Review_Status"] = [r[2] for r in cat_results]
    df_ann["Category_Annotation_Reason"] = [r[3] for r in cat_results]

    # 2. Sentiment annotation
    sent_results = df_ann["Customer Satisfaction Rating"].apply(assign_sentiment_row)
    df_ann["Sentiment"] = [r[0] for r in sent_results]
    df_ann["Sentiment_Annotation_Method"] = [r[1] for r in sent_results]
    df_ann["Sentiment_Review_Status"] = [r[2] for r in sent_results]

    # 3. Priority preservation
    df_ann["Ticket_Priority"] = df_ann["Ticket Priority"]
    df_ann["Priority_Annotation_Method"] = "ORIGINAL_DATASET_LABEL"

    # 4. Text-group conflict detection
    df_ann = compute_text_group_conflicts(df_ann)
    df_ann["Priority_Review_Status"] = df_ann["Priority_Conflict_Flag"].map(
        lambda c: "NEEDS_REVIEW" if c else "APPROVED"
    )

    # Flag deterministic category mappings that sit in conflicting Ticket Type groups
    type_conflict_mask = df_ann["Text_Group_Conflict_Reason"].str.contains(
        "CONFLICTING_TICKET_TYPE", na=False
    )
    det_conflict_mask = type_conflict_mask & (
        df_ann["Category_Annotation_Method"] == "DETERMINISTIC_MAPPING"
    )
    df_ann.loc[det_conflict_mask, "Category_Review_Status"] = "NEEDS_REVIEW"
    df_ann.loc[det_conflict_mask, "Category_Annotation_Reason"] = (
        df_ann.loc[det_conflict_mask, "Category_Annotation_Reason"]
        + " [Flagged: Text Group ID has conflicting Ticket Type labels.]"
    )

    # 5. Validate before writing
    logger.info("Validating annotated dataset...")
    validate_annotated_dataset(df_orig, df_ann)

    ANNOTATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df_ann.to_csv(ANNOTATED_PATH, index=False)
    REPORT_PATH.write_text(build_report(df_ann), encoding="utf-8")

    logger.info("Saved annotated dataset: %s (%d rows x %d cols)", ANNOTATED_PATH, *df_ann.shape)
    logger.info("Saved annotation report: %s", REPORT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
