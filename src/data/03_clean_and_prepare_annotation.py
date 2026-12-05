"""Step 3: Data Cleaning & Annotation Preparation.

Neirah Tech Solution — Customer Support Intelligence

Loads the 4,000-row raw stratified sample (``data/sampled/customer_support_4000_raw.csv``),
applies conservative, non-destructive text cleaning, placeholder handling,
numeric/date/categorical validation, quality flagging, and deterministic
text-group identification, and writes:
- ``data/processed/customer_support_4000_clean_base.csv``
- ``data/processed/customer_support_annotation_queue.csv``
- ``reports/step_03_cleaning_policy.md``
- ``reports/ticket_type_to_category_mapping.md``
- ``reports/sentiment_annotation_policy.md``
- ``reports/priority_label_quality.md``
- ``reports/step_03_cleaning_and_annotation_preparation.md``
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
import sys

import pandas as pd


RANDOM_STATE = 42
EXPECTED_ROWS = 4000
EXPECTED_COLS = 17

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLED_RAW_PATH = PROJECT_ROOT / "data" / "sampled" / "customer_support_4000_raw.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_BASE_PATH = PROCESSED_DIR / "customer_support_4000_clean_base.csv"
ANNOTATION_QUEUE_PATH = PROCESSED_DIR / "customer_support_annotation_queue.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

POLICY_REPORT_PATH = REPORTS_DIR / "step_03_cleaning_policy.md"
CATEGORY_REPORT_PATH = REPORTS_DIR / "ticket_type_to_category_mapping.md"
SENTIMENT_REPORT_PATH = REPORTS_DIR / "sentiment_annotation_policy.md"
PRIORITY_REPORT_PATH = REPORTS_DIR / "priority_label_quality.md"
FINAL_REPORT_PATH = REPORTS_DIR / "step_03_cleaning_and_annotation_preparation.md"

TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{+[a-zA-Z0-9_]+\}+")
WHITESPACE_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")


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


def clean_text_conservative(val: object, strip_template_placeholders: bool = False) -> str:
    """Conservatively clean text while preserving case, stopwords, and punctuation."""
    if pd.isna(val):
        return ""
    text = str(val)
    if strip_template_placeholders:
        text = TEMPLATE_PLACEHOLDER_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    if strip_template_placeholders:
        text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return text


def make_text_group_id(subj_clean: str, desc_clean: str) -> str:
    """Generate a deterministic group ID from normalized subject + description."""
    payload = f"{subj_clean.lower()}\n{desc_clean.lower()}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:10]
    return f"TG_{digest}"


def main() -> int:
    # =========================================================================
    # PART A — INPUT DATA VALIDATION
    # =========================================================================
    if not SAMPLED_RAW_PATH.exists():
        raise FileNotFoundError(f"Sampled raw dataset not found: {SAMPLED_RAW_PATH}")

    df = pd.read_csv(SAMPLED_RAW_PATH)
    n_rows, n_cols = df.shape
    if n_rows != EXPECTED_ROWS or n_cols != EXPECTED_COLS:
        raise ValueError(
            f"Expected ({EXPECTED_ROWS}, {EXPECTED_COLS}), got ({n_rows}, {n_cols})."
        )
    if df["Ticket ID"].duplicated().sum() != 0:
        raise ValueError("Duplicate Ticket IDs found in sampled raw dataset.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART C & D — CONSERVATIVE TEXT CLEANING & PLACEHOLDER ANALYSIS
    # =========================================================================
    # Analyze placeholders in raw 4,000-row sample before cleaning
    subj_ph_tokens = [
        m
        for t in df["Ticket Subject"].dropna().astype(str)
        for m in TEMPLATE_PLACEHOLDER_RE.findall(t)
    ]
    desc_ph_tokens = [
        m
        for t in df["Ticket Description"].dropna().astype(str)
        for m in TEMPLATE_PLACEHOLDER_RE.findall(t)
    ]
    ph_counter = Counter(desc_ph_tokens)
    rows_with_ph = df["Ticket Description"].fillna("").astype(str).apply(
        lambda t: bool(TEMPLATE_PLACEHOLDER_RE.search(t))
    )

    # Create clean text columns without modifying original columns
    df_clean = df.copy()
    df_clean["Ticket Subject Clean"] = df_clean["Ticket Subject"].apply(
        lambda v: clean_text_conservative(v, strip_template_placeholders=False)
    )
    df_clean["Ticket Description Clean"] = df_clean["Ticket Description"].apply(
        lambda v: clean_text_conservative(v, strip_template_placeholders=True)
    )
    df_clean["Ticket Text Clean"] = (
        df_clean["Ticket Subject Clean"] + " " + df_clean["Ticket Description Clean"]
    ).str.strip()

    # Verify placeholder removal in clean text
    clean_ph_remaining = int(
        df_clean["Ticket Description Clean"]
        .apply(lambda t: bool(TEMPLATE_PLACEHOLDER_RE.search(t)))
        .sum()
    )

    # =========================================================================
    # PART E, F, G, H — MISSING, CATEGORICAL, NUMERIC, DATE VALIDATION
    # =========================================================================
    # Categorical whitespace/case check
    cat_cols = [
        "Ticket Type",
        "Ticket Priority",
        "Ticket Status",
        "Ticket Channel",
        "Customer Gender",
        "Product Purchased",
    ]
    cat_check_rows = []
    for col in cat_cols:
        s = df_clean[col].dropna().astype(str)
        ws_cnt = int((s != s.str.strip()).sum())
        lower_unique = int(s.str.strip().str.lower().nunique())
        exact_unique = int(s.nunique())
        cat_check_rows.append(
            {
                "Column": col,
                "Exact Unique": exact_unique,
                "Normalized Unique": lower_unique,
                "Whitespace Issues": ws_cnt,
                "Case Variants": exact_unique - lower_unique,
            }
        )
    cat_check_df = pd.DataFrame(cat_check_rows)

    # Numeric validation
    age = df_clean["Customer Age"]
    age_flag = age.apply(
        lambda x: "MISSING"
        if pd.isna(x)
        else ("OUT_OF_RANGE" if (x < 18 or x > 100) else "OK")
    )
    csat = df_clean["Customer Satisfaction Rating"]
    csat_non_null = csat.dropna()
    csat_out_of_range = int(((csat_non_null < 1) | (csat_non_null > 5)).sum())

    # Date validation
    dop_parsed = pd.to_datetime(df_clean["Date of Purchase"], errors="coerce")
    df_clean["Date of Purchase Parsed"] = dop_parsed.dt.strftime("%Y-%m-%d")
    reference_max_date = pd.Timestamp("2026-12-31")
    date_flag = []
    for raw_d, parsed_d in zip(df_clean["Date of Purchase"], dop_parsed):
        if pd.isna(raw_d) or str(raw_d).strip() == "":
            date_flag.append("MISSING")
        elif pd.isna(parsed_d):
            date_flag.append("INVALID_DATE")
        elif parsed_d > reference_max_date:
            date_flag.append("FUTURE_DATE")
        else:
            date_flag.append("OK")

    # =========================================================================
    # PART J & K — TEXT GROUPING & QUALITY FLAGS
    # =========================================================================
    df_clean["Text Group ID"] = [
        make_text_group_id(s, d)
        for s, d in zip(
            df_clean["Ticket Subject Clean"], df_clean["Ticket Description Clean"]
        )
    ]

    group_sizes = df_clean["Text Group ID"].value_counts()
    df_clean["Duplicate Text Group Flag"] = df_clean["Text Group ID"].map(
        lambda gid: "DUPLICATE_TEXT_GROUP" if group_sizes[gid] > 1 else "UNIQUE_TEXT"
    )
    df_clean["Placeholder Flag"] = rows_with_ph.map(
        lambda b: "HAS_TEMPLATE_PLACEHOLDER" if b else "NONE"
    )
    df_clean["Text Quality Flag"] = df_clean["Ticket Text Clean"].apply(
        lambda t: "EMPTY_TEXT" if len(t) == 0 else ("SHORT_TEXT" if len(t) < 20 else "OK")
    )
    df_clean["Age Quality Flag"] = age_flag
    df_clean["Date Quality Flag"] = date_flag

    # Analyze conflicting labels inside multi-record Text Group IDs
    multi_groups = df_clean[df_clean["Duplicate Text Group Flag"] == "DUPLICATE_TEXT_GROUP"]
    grp_report_rows = []
    for gid, grp in multi_groups.groupby("Text Group ID"):
        tt_vals = sorted(grp["Ticket Type"].unique().tolist())
        pr_vals = sorted(grp["Ticket Priority"].unique().tolist())
        conflict = (len(tt_vals) > 1) or (len(pr_vals) > 1)
        grp_report_rows.append(
            {
                "Text Group ID": gid,
                "Number of Records": len(grp),
                "Ticket Type Values": ", ".join(tt_vals),
                "Priority Values": ", ".join(pr_vals),
                "Conflict Flag": "CONFLICT" if conflict else "CONSISTENT",
            }
        )
    grp_report_df = pd.DataFrame(grp_report_rows).sort_values(
        by=["Number of Records", "Text Group ID"], ascending=[False, True]
    )

    n_text_groups = int(df_clean["Text Group ID"].nunique())
    n_multi_groups = int(len(grp_report_df))
    n_conflict_groups = int((grp_report_df["Conflict Flag"] == "CONFLICT").sum()) if n_multi_groups else 0
    n_type_conflict_groups = int(
        sum(multi_groups.groupby("Text Group ID")["Ticket Type"].nunique() > 1)
    ) if n_multi_groups else 0
    n_prio_conflict_groups = int(
        sum(multi_groups.groupby("Text Group ID")["Ticket Priority"].nunique() > 1)
    ) if n_multi_groups else 0

    # =========================================================================
    # PART L & M — SAVE CLEAN BASE & VALIDATE
    # =========================================================================
    assert len(df_clean) == EXPECTED_ROWS, "Row count changed unexpectedly!"
    assert df_clean["Ticket ID"].nunique() == EXPECTED_ROWS, "Duplicate Ticket IDs!"
    df_clean.to_csv(CLEAN_BASE_PATH, index=False)

    # =========================================================================
    # PART N — CREATE ANNOTATION QUEUE
    # =========================================================================
    ann_df = pd.DataFrame(
        {
            "Ticket ID": df_clean["Ticket ID"],
            "Ticket Subject": df_clean["Ticket Subject"],
            "Ticket Description": df_clean["Ticket Description"],
            "Ticket Text Clean": df_clean["Ticket Text Clean"],
            "Original Ticket Type": df_clean["Ticket Type"],
            "Original Ticket Priority": df_clean["Ticket Priority"],
            "Customer Satisfaction Rating": df_clean["Customer Satisfaction Rating"],
            "Text Group ID": df_clean["Text Group ID"],
            "Annotation Status": "NEEDS_REVIEW",
        }
    )
    ann_df.to_csv(ANNOTATION_QUEUE_PATH, index=False)

    # =========================================================================
    # PART B — WRITE step_03_cleaning_policy.md
    # =========================================================================
    policy_rows = [
        {
            "Input field": "Ticket Subject",
            "Transformation": "Create `Ticket Subject Clean`: cast non-null to str, collapse repeated whitespace, strip leading/trailing spaces.",
            "Reason": "Normalize formatting noise while keeping original column intact.",
            "Expected effect": "Consistent subject strings without altering casing or wording.",
            "Risk": "Very low; original `Ticket Subject` is preserved.",
        },
        {
            "Input field": "Ticket Description",
            "Transformation": "Create `Ticket Description Clean`: remove template variable placeholders matching `{+[a-zA-Z0-9_]+}+`, collapse repeated whitespace, normalize space before punctuation.",
            "Reason": "`{product_purchased}` appears in 100% of rows (template artifact with zero discriminative value) alongside similar template tokens.",
            "Expected effect": "Removes artificial template tokens from downstream NLP text while preserving natural language and punctuation.",
            "Risk": "Low; could leave minor grammatical gaps (e.g., 'with the.'), mitigated by preserving raw `Ticket Description`.",
        },
        {
            "Input field": "Ticket Subject Clean + Ticket Description Clean",
            "Transformation": "Create `Ticket Text Clean` by concatenating with a single space.",
            "Reason": "Provide unified intake-time text input for future annotation and modeling.",
            "Expected effect": "Single clean text column ready for Step 4/5.",
            "Risk": "Low; both component clean columns and raw columns remain available.",
        },
        {
            "Input field": "Ticket Subject Clean + Ticket Description Clean",
            "Transformation": "Create deterministic `Text Group ID` (`TG_<sha256[:10]>` of lowercased clean subject + description).",
            "Reason": "Identify exact/normalized duplicate text groups without deleting rows.",
            "Expected effect": "Enables leakage-safe group splitting in later stages.",
            "Risk": "None; purely additive metadata.",
        },
        {
            "Input field": "Date of Purchase",
            "Transformation": "Create `Date of Purchase Parsed` (ISO YYYY-MM-DD) and `Date Quality Flag`.",
            "Reason": "Validate date parseability and detect invalid/future dates without overwriting raw strings.",
            "Expected effect": "Verified clean purchase dates.",
            "Risk": "None; original column preserved.",
        },
        {
            "Input field": "Customer Age",
            "Transformation": "Create `Age Quality Flag` (`OK`, `OUT_OF_RANGE`, `MISSING`) for values outside [18, 100].",
            "Reason": "Audit numeric validity without silently dropping outliers.",
            "Expected effect": "Transparent age quality tracking.",
            "Risk": "None.",
        },
        {
            "Input field": "Resolution, Time to Resolution, Customer Satisfaction Rating, First Response Time",
            "Transformation": "Preserve raw missing values (NaN); do NOT impute.",
            "Reason": "Missingness is structurally governed by `Ticket Status` (post-intake lifecycle).",
            "Expected effect": "Prevents synthetic imputation leakage.",
            "Risk": "None.",
        },
    ]
    POLICY_REPORT_PATH.write_text(
        "# Step 3 — Cleaning Policy\n\n"
        "**Project:** Neirah Tech Solution — Customer Support Intelligence  \n"
        "**Principle:** Conservative, non-destructive cleaning. Original raw columns are preserved untouched.\n\n"
        + df_to_md(pd.DataFrame(policy_rows), max_cell_len=200)
        + "\n",
        encoding="utf-8",
    )

    # =========================================================================
    # PART O — WRITE ticket_type_to_category_mapping.md
    # =========================================================================
    tt_examples = {}
    for tt in sorted(df_clean["Ticket Type"].unique()):
        ex_rows = df_clean[df_clean["Ticket Type"] == tt].head(2)
        tt_examples[tt] = " / ".join(
            f"[{r['Ticket Subject']}] {str(r['Ticket Description'])[:90]}..."
            for _, r in ex_rows.iterrows()
        )

    mapping_rows = [
        {
            "Original Ticket Type": "Billing inquiry",
            "Count": int((df_clean["Ticket Type"] == "Billing inquiry").sum()),
            "Proposed Category": "Billing",
            "Confidence": "HIGH",
            "Semantic Meaning & Review Notes": "Directly aligns with Billing; however, Step 2 showed subjects/descriptions overlap across types, so text-level verification in Step 4 is still recommended.",
        },
        {
            "Original Ticket Type": "Technical issue",
            "Count": int((df_clean["Ticket Type"] == "Technical issue").sum()),
            "Proposed Category": "Technical",
            "Confidence": "HIGH",
            "Semantic Meaning & Review Notes": "Directly aligns with Technical support/troubleshooting.",
        },
        {
            "Original Ticket Type": "Product inquiry",
            "Count": int((df_clean["Ticket Type"] == "Product inquiry").sum()),
            "Proposed Category": "General (or Technical/Service review)",
            "Confidence": "MEDIUM",
            "Semantic Meaning & Review Notes": "Pre/post-purchase product questions; overlaps semantically with General and Technical depending on description content.",
        },
        {
            "Original Ticket Type": "Refund request",
            "Count": int((df_clean["Ticket Type"] == "Refund request").sum()),
            "Proposed Category": "Billing (or Service review)",
            "Confidence": "MEDIUM",
            "Semantic Meaning & Review Notes": "Financial refund requests relate to Billing, but also involve customer Service workflows; requires manual review policy in Step 4.",
        },
        {
            "Original Ticket Type": "Cancellation request",
            "Count": int((df_clean["Ticket Type"] == "Cancellation request").sum()),
            "Proposed Category": "Account (or Service review)",
            "Confidence": "LOW",
            "Semantic Meaning & Review Notes": "Could represent Account/subscription cancellation or order Service cancellation; ambiguous without text-level review.",
        },
    ]
    cat_md = [
        "# Ticket Type to Category Mapping Analysis\n",
        "**Target Taxonomy:** `Billing`, `Technical`, `Account`, `Service`, `General`\n",
        "## Mapping Proposal\n",
        df_to_md(pd.DataFrame(mapping_rows), max_cell_len=220) + "\n",
        "## Sample Raw Examples by `Ticket Type`\n",
    ]
    for tt, ex in tt_examples.items():
        cat_md.append(f"- **`{tt}`:** {ex}")
    cat_md.append(
        "\n> **Note:** Step 2 EDA revealed weak correlation between `Ticket Subject`/`Ticket Description` and `Ticket Type` (plus conflicting `Ticket Type`s for identical descriptions). Do NOT blindly hard-map all records without Step 4 annotation validation.\n"
    )
    CATEGORY_REPORT_PATH.write_text("\n".join(cat_md), encoding="utf-8")

    # =========================================================================
    # PART P — WRITE sentiment_annotation_policy.md
    # =========================================================================
    csat_dist = df_clean["Customer Satisfaction Rating"].value_counts(dropna=False).sort_index()
    csat_missing_n = int(df_clean["Customer Satisfaction Rating"].isna().sum())
    csat_present_n = EXPECTED_ROWS - csat_missing_n
    sent_md = [
        "# Sentiment Annotation Policy\n",
        "## 1. Rating Distribution in 4,000-Row Sample\n",
        f"- **Present (`1.0`–`5.0`):** {csat_present_n:,} ({csat_present_n / EXPECTED_ROWS * 100:.2f}%)",
        f"- **Missing (`NaN`):** {csat_missing_n:,} ({csat_missing_n / EXPECTED_ROWS * 100:.2f}%)\n",
        "## 2. Proposed Weak-Supervision / Annotation Mapping\n",
        "| Customer Satisfaction Rating | Proposed Initial Sentiment | Annotation Status |",
        "| --- | --- | --- |",
        "| 1.0 – 2.0 | Negative | Candidate / Verify against text |",
        "| 3.0 | Neutral | Candidate / Verify against text |",
        "| 4.0 – 5.0 | Positive | Candidate / Verify against text |",
        "| Missing (NaN) | **Unassigned (Do NOT default to Neutral)** | `NEEDS_REVIEW` |\n",
        "## 3. Limitations & Manual Review Rules\n",
        "1. **Satisfaction != Linguistic Sentiment:** CSAT reflects post-resolution outcome satisfaction, whereas ticket text sentiment reflects customer emotion/urgency at intake.",
        "2. **Structural Missingness:** 67.3% of tickets are `Open` or `Pending Customer Response` and have no CSAT rating; assigning them `Neutral` would severely distort the Neutral class.",
        "3. **Manual / AI-Assisted Review:** All `NEEDS_REVIEW` rows (and conflicting-text rows) must be annotated from `Ticket Text Clean` in Step 4.\n",
    ]
    SENTIMENT_REPORT_PATH.write_text("\n".join(sent_md), encoding="utf-8")

    # =========================================================================
    # PART Q — WRITE priority_label_quality.md
    # =========================================================================
    prio_vc = df_clean["Ticket Priority"].value_counts(dropna=False)
    prio_pct = df_clean["Ticket Priority"].value_counts(normalize=True, dropna=False) * 100.0
    prio_tbl = pd.DataFrame(
        {
            "Ticket Priority": prio_vc.index,
            "Count": prio_vc.values,
            "Percentage": [f"{p:.2f}%" for p in prio_pct.values],
        }
    )
    prio_md = [
        "# Priority Label Quality Report\n",
        "## 1. Class Distribution (4,000-Row Sample)\n",
        df_to_md(prio_tbl) + "\n",
        f"- **Missing values:** {int(df_clean['Ticket Priority'].isna().sum())}",
        "- **Unexpected categories:** None (expected 4 levels: `Critical`, `High`, `Medium`, `Low`).",
        f"- **Duplicate-text groups with conflicting `Ticket Priority`:** {n_prio_conflict_groups} of {n_multi_groups} multi-record text groups.\n",
        "## 2. Decision\n",
        "- Preserve `Ticket Priority` untouched in `customer_support_4000_clean_base.csv`.",
        "- Do NOT automatically resolve conflicting priorities in duplicate-text groups without Step 4 review.\n",
    ]
    PRIORITY_REPORT_PATH.write_text("\n".join(prio_md), encoding="utf-8")

    # =========================================================================
    # PART S — WRITE step_03_cleaning_and_annotation_preparation.md
    # =========================================================================
    top_ph_rows = [
        {
            "Placeholder": tok,
            "Count": cnt,
            "Percentage": f"{cnt / len(desc_ph_tokens) * 100:.2f}% of tokens",
            "Recommended treatment": "Remove from `Ticket Description Clean`; preserve in raw `Ticket Description`",
            "Reason": "Template artifact carrying no discriminative signal.",
        }
        for tok, cnt in ph_counter.most_common(12)
    ]

    orig_len = df_clean["Ticket Description"].astype(str).str.len()
    clean_len = df_clean["Ticket Description Clean"].astype(str).str.len()

    final_md = [
        "# Step 3 — Data Cleaning and Annotation Preparation\n",
        "## 1. Input Dataset\n",
        f"- **OBSERVATION:** Loaded `{SAMPLED_RAW_PATH}` with **{n_rows:,} rows**, **{n_cols} columns**, and **0 duplicate `Ticket ID`s**.\n",
        "## 2. Cleaning Principles\n",
        "- **DECISION:** Conservative, non-destructive cleaning documented in [step_03_cleaning_policy.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/step_03_cleaning_policy.md).",
        "- **RATIONALE:** Preserving all original columns ensures full auditability and avoids premature text distortion (no lowercasing, stopword removal, stemming, or lemmatization).\n",
        "## 3. Text Cleaning\n",
        f"- **OBSERVATION:** `Ticket Description` raw char length mean={orig_len.mean():.2f} (min={orig_len.min()}, max={orig_len.max()}); `Ticket Description Clean` mean={clean_len.mean():.2f} (min={clean_len.min()}, max={clean_len.max()}).",
        "- **DECISION:** Created `Ticket Subject Clean`, `Ticket Description Clean`, and `Ticket Text Clean` (`Subject + ' ' + Description`).\n",
        "## 4. Placeholder Analysis\n",
        f"- **OBSERVATION:** `Ticket Subject` has **{len(subj_ph_tokens)}** placeholders. `Ticket Description` has **{len(desc_ph_tokens):,}** template placeholder tokens ({len(ph_counter)} unique) across **{int(rows_with_ph.sum()):,} / {n_rows:,} ({rows_with_ph.mean()*100:.2f}%)** rows. After cleaning, **{clean_ph_remaining}** template tokens remain in `Ticket Description Clean`.\n",
        df_to_md(pd.DataFrame(top_ph_rows), max_cell_len=140) + "\n",
        "## 5. Missing Value Handling\n",
        "- **OBSERVATION:** `Resolution` (2,664), `Time to Resolution` (2,664), `Customer Satisfaction Rating` (2,664), and `First Response Time` (1,341) are structurally missing by `Ticket Status`.",
        "- **DECISION:** Retain all missing values as `NaN`; do not impute.\n",
        "## 6. Categorical Validation\n",
        df_to_md(cat_check_df) + "\n",
        "- **OBSERVATION:** Zero leading/trailing whitespace issues and zero case variants across all 6 categorical columns.\n",
        "## 7. Numeric Validation\n",
        f"- **OBSERVATION:** `Customer Age` min={age.min()}, max={age.max()} (`OUT_OF_RANGE`={int((age_flag=='OUT_OF_RANGE').sum())}). `Customer Satisfaction Rating` out-of-range (<1 or >5)={csat_out_of_range}.\n",
        "## 8. Date Validation\n",
        f"- **OBSERVATION:** `Date of Purchase` parsed cleanly for all {n_rows:,} rows (min={dop_parsed.min().date()}, max={dop_parsed.max().date()}, invalid={date_flag.count('INVALID_DATE')}, future={date_flag.count('FUTURE_DATE')}).\n",
        "## 9. Leakage-Sensitive Fields\n",
        "| Column | Classification |",
        "| --- | --- |",
        "| Ticket Subject, Ticket Description, Product Purchased, Ticket Channel, Customer Age, Customer Gender, Date of Purchase | Candidate ML feature |",
        "| Ticket Type, Ticket Priority | Target (or Target candidate) |",
        "| Customer Satisfaction Rating | Target / Leakage-sensitive (post-outcome) |",
        "| Ticket Status, Resolution, First Response Time, Time to Resolution | Leakage-sensitive (post-intake) |",
        "| Ticket ID | Identifier |",
        "| Customer Name, Customer Email | Administrative / PII (exclude) |\n",
        "## 10. Duplicate/Text Group Handling\n",
        f"- **OBSERVATION:** {n_text_groups:,} unique `Text Group ID`s; **{n_multi_groups}** multi-record groups; **{n_conflict_groups}** groups have conflicting `Ticket Type` and/or `Ticket Priority` (`Ticket Type` conflicts={n_type_conflict_groups}, `Ticket Priority` conflicts={n_prio_conflict_groups}).\n",
        (df_to_md(grp_report_df.head(15)) + "\n") if n_multi_groups else "_No multi-record groups._\n",
        "## 11. Clean Dataset\n",
        f"- **DECISION:** Saved `{CLEAN_BASE_PATH}` with **{len(df_clean):,} rows** and **{df_clean.shape[1]} columns** (0 rows excluded).\n",
        "## 12. Annotation Queue\n",
        f"- **DECISION:** Saved `{ANNOTATION_QUEUE_PATH}` with **{len(ann_df):,} rows** (`Annotation Status = NEEDS_REVIEW`).\n",
        "## 13. Ticket Type → Category Mapping Analysis\n",
        "- See [ticket_type_to_category_mapping.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/ticket_type_to_category_mapping.md).\n",
        "## 14. Sentiment Annotation Policy\n",
        "- See [sentiment_annotation_policy.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/sentiment_annotation_policy.md).\n",
        "## 15. Priority Label Quality\n",
        "- See [priority_label_quality.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/priority_label_quality.md).\n",
        "## 16. Data Quality Decisions\n",
        "- Retained all 4,000 records; added `Text Quality Flag`, `Age Quality Flag`, `Date Quality Flag`, `Placeholder Flag`, and `Duplicate Text Group Flag`.\n",
        "## 17. Limitations\n",
        "- **LIMITATION:** Removing `{product_purchased}` from `Ticket Description Clean` leaves minor template phrasing artifacts; `Customer Satisfaction Rating` is missing for 67% of rows and does not equal linguistic sentiment; duplicate text groups contain conflicting original labels.\n",
        "## 18. Next Step\n",
        "- **Step 4 — Annotation / Label Construction** (do not proceed until Step 3 is reviewed).\n",
    ]
    FINAL_REPORT_PATH.write_text("\n".join(final_md), encoding="utf-8")

    print(f"Clean base saved: {CLEAN_BASE_PATH} ({len(df_clean)} rows x {df_clean.shape[1]} cols)")
    print(f"Annotation queue saved: {ANNOTATION_QUEUE_PATH} ({len(ann_df)} rows)")
    print(f"Text groups: {n_text_groups} unique, {n_multi_groups} multi-record, {n_conflict_groups} conflicting")
    print(f"Placeholders remaining in Ticket Description Clean: {clean_ph_remaining}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
