"""Step 1: Raw Dataset Discovery & Baseline Profiling.

Neirah Tech Solution — Customer Support Intelligence

This script discovers CSV files in ``raw/``, loads the main customer-support
dataset without modifying any raw data, computes baseline profiling statistics,
prints key findings to stdout, and writes ``reports/step_01_raw_dataset_profile.md``.
"""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_DIR / "step_01_raw_dataset_profile.md"


def format_bytes(num_bytes: int) -> str:
    """Format byte count into human-readable units."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.2f} KB ({num_bytes:,} bytes)"
    return f"{num_bytes / (1024**2):.2f} MB ({num_bytes:,} bytes)"


def discover_csv_files(raw_dir: Path) -> list[dict]:
    """Find all CSV files in raw_dir and return metadata sorted by name."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    csv_paths = sorted(raw_dir.glob("*.csv"))
    files_info = []
    for p in csv_paths:
        stat = p.stat()
        files_info.append(
            {
                "name": p.name,
                "path": p,
                "size_bytes": stat.st_size,
                "size_human": format_bytes(stat.st_size),
            }
        )
    return files_info


def select_main_csv(files_info: list[dict]) -> dict:
    """Select the main customer-support CSV without hardcoding a filename."""
    if not files_info:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")
    if len(files_info) == 1:
        return files_info[0]

    # Prefer files whose name suggests customer support/tickets, otherwise largest CSV.
    support_keywords = ("support", "ticket", "customer")
    candidates = [
        f
        for f in files_info
        if any(kw in f["name"].lower() for kw in support_keywords)
    ]
    pool = candidates if candidates else files_info
    return max(pool, key=lambda f: f["size_bytes"])


def df_to_markdown_table(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a clean GitHub-flavored markdown table."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for val in row:
            text = "NaN" if pd.isna(val) else str(val)
            text = text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")
            if len(text) > 120:
                text = text[:117] + "..."
            cells.append(text)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def compute_text_stats(series: pd.Series) -> dict:
    """Compute raw text statistics without modifying or cleaning text."""
    missing_count = int(series.isna().sum())
    non_null = series.dropna().astype(str)
    empty_count = int((non_null == "").sum())
    whitespace_only_count = int((non_null.str.strip() == "").sum())
    lengths = non_null.str.len()

    return {
        "non_null_count": int(len(non_null)),
        "missing_count": missing_count,
        "empty_string_count": empty_count,
        "whitespace_only_count": whitespace_only_count,
        "avg_length": float(lengths.mean()) if len(lengths) else 0.0,
        "min_length": int(lengths.min()) if len(lengths) else 0,
        "median_length": float(lengths.median()) if len(lengths) else 0.0,
        "max_length": int(lengths.max()) if len(lengths) else 0,
        "examples": non_null.head(3).tolist(),
    }


def main() -> int:
    files_info = discover_csv_files(RAW_DIR)
    selected = select_main_csv(files_info)
    csv_path: Path = selected["path"]

    df = pd.read_csv(csv_path)
    n_rows, n_cols = df.shape
    mem_bytes = int(df.memory_usage(deep=True).sum())

    # Column profile
    profile_rows = []
    for idx, col in enumerate(df.columns, start=1):
        s = df[col]
        missing_cnt = int(s.isna().sum())
        missing_pct = (missing_cnt / n_rows * 100.0) if n_rows else 0.0
        nunique = int(s.nunique(dropna=True))
        profile_rows.append(
            {
                "#": idx,
                "Column": col,
                "Dtype": str(s.dtype),
                "Non-Null Count": int(n_rows - missing_cnt),
                "Missing Count": missing_cnt,
                "Missing %": f"{missing_pct:.2f}%",
                "Unique Values": nunique,
            }
        )
    profile_df = pd.DataFrame(profile_rows)

    # Identify important fields dynamically from actual columns
    col_set = set(df.columns)
    field_mapping = [
        ("Ticket ID / Identifier", ["Ticket ID"] if "Ticket ID" in col_set else []),
        (
            "Customer-Related Fields",
            [
                c
                for c in [
                    "Customer Name",
                    "Customer Email",
                    "Customer Age",
                    "Customer Gender",
                ]
                if c in col_set
            ],
        ),
        (
            "Product / Purchase Fields",
            [c for c in ["Product Purchased", "Date of Purchase"] if c in col_set],
        ),
        ("Ticket Type", ["Ticket Type"] if "Ticket Type" in col_set else []),
        ("Ticket Subject", ["Ticket Subject"] if "Ticket Subject" in col_set else []),
        (
            "Ticket Description",
            ["Ticket Description"] if "Ticket Description" in col_set else [],
        ),
        (
            "Ticket Priority",
            ["Ticket Priority"] if "Ticket Priority" in col_set else [],
        ),
        ("Ticket Status", ["Ticket Status"] if "Ticket Status" in col_set else []),
        ("Ticket Channel", ["Ticket Channel"] if "Ticket Channel" in col_set else []),
        (
            "Customer Satisfaction Rating",
            ["Customer Satisfaction Rating"]
            if "Customer Satisfaction Rating" in col_set
            else [],
        ),
        ("Resolution", ["Resolution"] if "Resolution" in col_set else []),
        (
            "Response / Resolution Timing",
            [
                c
                for c in ["First Response Time", "Time to Resolution"]
                if c in col_set
            ],
        ),
        (
            "Date / Time Fields",
            [
                c
                for c in [
                    "Date of Purchase",
                    "First Response Time",
                    "Time to Resolution",
                ]
                if c in col_set
            ],
        ),
    ]

    # Categorical distributions
    cat_cols_full = [
        c
        for c in [
            "Ticket Type",
            "Ticket Priority",
            "Ticket Status",
            "Ticket Channel",
            "Customer Gender",
            "Customer Satisfaction Rating",
        ]
        if c in col_set
    ]
    cat_cols_summary = [
        c for c in ["Product Purchased", "Ticket Subject"] if c in col_set
    ]

    cat_distributions = {}
    for col in cat_cols_full:
        vc = df[col].value_counts(dropna=False)
        pct = df[col].value_counts(normalize=True, dropna=False) * 100.0
        dist_df = pd.DataFrame(
            {
                "Value": [
                    "NaN (Missing)" if pd.isna(k) else str(k) for k in vc.index
                ],
                "Count": vc.values,
                "Percentage": [f"{p:.2f}%" for p in pct.values],
            }
        )
        cat_distributions[col] = {
            "nunique": int(df[col].nunique(dropna=True)),
            "table": dist_df,
        }

    cat_top_summaries = {}
    for col in cat_cols_summary:
        vc = df[col].value_counts(dropna=False)
        pct = df[col].value_counts(normalize=True, dropna=False) * 100.0
        top_n = 15
        dist_df = pd.DataFrame(
            {
                "Value": [
                    "NaN (Missing)" if pd.isna(k) else str(k)
                    for k in vc.index[:top_n]
                ],
                "Count": vc.values[:top_n],
                "Percentage": [f"{p:.2f}%" for p in pct.values[:top_n]],
            }
        )
        cat_top_summaries[col] = {
            "nunique": int(df[col].nunique(dropna=True)),
            "showing_top": min(top_n, len(vc)),
            "table": dist_df,
        }

    # Text statistics
    text_cols = [
        c
        for c in ["Ticket Subject", "Ticket Description", "Resolution"]
        if c in col_set
    ]
    text_stats = {col: compute_text_stats(df[col]) for col in text_cols}

    # Duplicate analysis
    exact_dup_rows = int(df.duplicated().sum())
    dup_id_count = (
        int(df["Ticket ID"].duplicated().sum()) if "Ticket ID" in col_set else None
    )
    dup_subject_count = (
        int(df["Ticket Subject"].duplicated().sum())
        if "Ticket Subject" in col_set
        else None
    )
    dup_desc_count = (
        int(df["Ticket Description"].duplicated().sum())
        if "Ticket Description" in col_set
        else None
    )
    dup_subj_desc_count = (
        int(df.duplicated(subset=["Ticket Subject", "Ticket Description"]).sum())
        if {"Ticket Subject", "Ticket Description"}.issubset(col_set)
        else None
    )

    # Numeric & date quick sanity checks for data quality observations
    numeric_summary_lines = []
    if "Customer Age" in col_set:
        numeric_summary_lines.append(
            f"- `Customer Age`: min={df['Customer Age'].min()}, max={df['Customer Age'].max()}, mean={df['Customer Age'].mean():.2f}"
        )
    if "Customer Satisfaction Rating" in col_set:
        csat_non_null = df["Customer Satisfaction Rating"].dropna()
        numeric_summary_lines.append(
            f"- `Customer Satisfaction Rating`: non-null={len(csat_non_null):,}, min={csat_non_null.min()}, max={csat_non_null.max()}, mean={csat_non_null.mean():.2f}"
        )

    # Check template placeholders in Ticket Description
    placeholder_count = 0
    if "Ticket Description" in col_set:
        placeholder_count = int(
            df["Ticket Description"]
            .dropna()
            .astype(str)
            .str.contains(r"\{[a-zA-Z0-9_]+\}", regex=True)
            .sum()
        )

    # Check missingness alignment with Ticket Status
    status_missing_note = ""
    if {"Ticket Status", "Resolution", "Customer Satisfaction Rating", "Time to Resolution"}.issubset(col_set):
        by_status = df.groupby("Ticket Status")[
            ["Resolution", "Time to Resolution", "Customer Satisfaction Rating", "First Response Time"]
        ].apply(lambda g: g.notna().sum())
        status_missing_note = df_to_markdown_table(by_status.reset_index())

    # Potential leakage table
    leakage_rows = [
        {
            "Column": "Resolution",
            "Why it may be leakage": "Text written after or at ticket resolution; directly encodes outcome and is only populated for closed/resolved tickets.",
            "Possible safe usage": "Exclude from intake-time predictive features; usable only as post-hoc analysis or target/outcome metadata.",
        },
        {
            "Column": "Time to Resolution",
            "Why it may be leakage": "Recorded when a ticket is resolved; unavailable at ticket creation/triage time and directly reveals resolution.",
            "Possible safe usage": "Exclude from intake-time features; usable as a regression/SLA target or post-resolution analytics.",
        },
        {
            "Column": "Customer Satisfaction Rating",
            "Why it may be leakage": "Post-resolution survey score collected after the support interaction finishes; missing for non-closed tickets.",
            "Possible safe usage": "Exclude from predictive inputs; use as a supervised target if predicting CSAT (on closed tickets).",
        },
        {
            "Column": "First Response Time",
            "Why it may be leakage": "Timestamp created after agent triage/first response; not available at initial ticket submission.",
            "Possible safe usage": "Exclude for strict submission-time models; only safe for post-first-response escalation/SLA models.",
        },
        {
            "Column": "Ticket Status",
            "Why it may be leakage": "Reflects lifecycle state (e.g., Closed, Pending, Open) updated after intake; strongly correlated with resolution and CSAT availability.",
            "Possible safe usage": "Exclude from intake-time classification/priority models; use only for cohort filtering (e.g., closed tickets for CSAT).",
        },
    ]
    leakage_df = pd.DataFrame(leakage_rows)

    # Build Markdown Report
    md = []
    md.append("# Step 1 — Raw Dataset Discovery & Baseline Profile\n")
    md.append("**Project:** Neirah Tech Solution — Customer Support Intelligence  ")
    md.append(f"**Source Directory:** `{RAW_DIR}`  ")
    md.append(f"**Selected Dataset:** `{selected['name']}`\n")

    md.append("## 1. Dataset File Information\n")
    md.append(f"- **Number of CSV files found in `raw/`:** {len(files_info)}")
    for f in files_info:
        md.append(f"- **File:** `{f['name']}` — **Size:** {f['size_human']}")
    md.append(
        f"- **Selected main customer-support dataset:** `{selected['name']}`\n"
    )

    md.append("## 2. Exact Dataset Shape & Preview\n")
    md.append(f"- **Exact Row Count:** {n_rows:,} (`{n_rows}`)")
    md.append(f"- **Exact Column Count:** {n_cols}")
    md.append(f"- **Memory Usage (deep):** {format_bytes(mem_bytes)}\n")

    md.append("### First 5 Rows\n")
    md.append(df_to_markdown_table(df.head(5)) + "\n")

    md.append("### Last 5 Rows\n")
    md.append(df_to_markdown_table(df.tail(5)) + "\n")

    md.append("## 3. Column Inventory, Data Types & Missing-Value Analysis\n")
    md.append(df_to_markdown_table(profile_df) + "\n")

    md.append("## 4. Important Customer-Support Fields\n")
    md.append(
        "Only columns actually present in the dataset are listed below:\n"
    )
    for role, cols in field_mapping:
        cols_str = ", ".join(f"`{c}`" for c in cols) if cols else "_None found_"
        md.append(f"- **{role}:** {cols_str}")
    md.append("")

    md.append("## 5. Missing-Value Analysis Summary\n")
    missing_only = profile_df[profile_df["Missing Count"] > 0]
    if missing_only.empty:
        md.append("No missing values were found in any column.\n")
    else:
        md.append(
            f"{len(missing_only)} of {n_cols} columns contain missing values:\n"
        )
        md.append(
            df_to_markdown_table(
                missing_only[["Column", "Dtype", "Missing Count", "Missing %"]]
            )
            + "\n"
        )
    if status_missing_note:
        md.append("### Non-Null Counts by `Ticket Status`\n")
        md.append(status_missing_note + "\n")

    md.append("## 6. Unique-Value Analysis\n")
    md.append(
        df_to_markdown_table(profile_df[["Column", "Dtype", "Unique Values"]])
        + "\n"
    )

    md.append("## 7. Important Categorical Distributions\n")
    for col, info in cat_distributions.items():
        md.append(f"### `{col}` (Unique non-null values: {info['nunique']})\n")
        md.append(df_to_markdown_table(info["table"]) + "\n")

    for col, info in cat_top_summaries.items():
        md.append(
            f"### `{col}` (Unique non-null values: {info['nunique']}, showing top {info['showing_top']})\n"
        )
        md.append(df_to_markdown_table(info["table"]) + "\n")

    md.append("## 8. Text-Field Statistics (Raw, Uncleaned)\n")
    for col, stats in text_stats.items():
        md.append(f"### `{col}`\n")
        md.append(f"- **Non-null count:** {stats['non_null_count']:,}")
        md.append(f"- **Missing count:** {stats['missing_count']:,}")
        md.append(f"- **Empty string count (`\"\"`):** {stats['empty_string_count']:,}")
        md.append(
            f"- **Whitespace-only count:** {stats['whitespace_only_count']:,}"
        )
        md.append(f"- **Average character length:** {stats['avg_length']:.2f}")
        md.append(f"- **Minimum character length:** {stats['min_length']}")
        md.append(f"- **Median character length:** {stats['median_length']:.1f}")
        md.append(f"- **Maximum character length:** {stats['max_length']}\n")
        md.append("**Raw examples:**\n")
        for i, ex in enumerate(stats["examples"], start=1):
            snippet = ex.replace("\r\n", " ").replace("\n", " ")
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            md.append(f"{i}. `{snippet}`")
        md.append("")

    md.append("## 9. Duplicate Analysis\n")
    md.append(f"- **Exact duplicate rows:** {exact_dup_rows:,}")
    if dup_id_count is not None:
        md.append(f"- **Duplicate `Ticket ID` values:** {dup_id_count:,}")
    if dup_subject_count is not None:
        md.append(
            f"- **Duplicate `Ticket Subject` values (extra occurrences beyond unique subjects):** {dup_subject_count:,}"
        )
    if dup_desc_count is not None:
        md.append(
            f"- **Duplicate `Ticket Description` values (extra occurrences beyond unique descriptions):** {dup_desc_count:,}"
        )
    if dup_subj_desc_count is not None:
        md.append(
            f"- **Duplicate (`Ticket Subject`, `Ticket Description`) combinations:** {dup_subj_desc_count:,}"
        )
    md.append("")

    md.append("## 10. Potential Leakage Fields\n")
    md.append(df_to_markdown_table(leakage_df) + "\n")

    md.append("## 11. Initial Data-Quality Observations\n")
    for line in numeric_summary_lines:
        md.append(line)
    md.append(
        f"- **Template placeholders in `Ticket Description`:** {placeholder_count:,} rows contain curly-brace placeholders (e.g., `{{product_purchased}}`)."
    )
    md.append(
        "- **Missingness pattern:** Missing values occur in post-intake lifecycle columns (`First Response Time`, `Time to Resolution`, `Resolution`, `Customer Satisfaction Rating`), which aligns with `Ticket Status`."
    )
    md.append(
        "- **Repeated text / low subject cardinality:** `Ticket Subject` has only "
        f"{df['Ticket Subject'].nunique(dropna=True)} unique values across {n_rows:,} rows, and `Ticket Description` has {dup_desc_count:,} duplicate occurrences, indicating templated/synthetic text patterns that must be checked for train/val/test leakage."
    )
    md.append(
        "- **Identifier & PII columns:** `Ticket ID`, `Customer Name`, and `Customer Email` are identifiers/PII and should not be used as predictive features."
    )
    md.append(
        "- **Date/time stored as strings:** `Date of Purchase`, `First Response Time`, and `Time to Resolution` are currently loaded as string (`str`) columns and will need datetime parsing and consistency validation in Step 2.\n"
    )

    md.append("## 12. Conclusion\n")
    md.append(
        f"- **What is the exact raw dataset size?** {n_rows:,} rows (`{n_rows}`) and {n_cols} columns (`{selected['size_human']}`)."
    )
    md.append(
        "- **What columns are available?** "
        + ", ".join(f"`{c}`" for c in df.columns)
        + "."
    )
    md.append(
        "- **Which columns are likely useful for ML?** Intake-available features such as `Ticket Subject`, `Ticket Description`, `Product Purchased`, `Ticket Channel`, `Customer Age`, `Customer Gender`, and `Date of Purchase` (engineered), with `Ticket Type` and `Ticket Priority` (or `Customer Satisfaction Rating` on closed tickets) serving as candidate targets depending on the task."
    )
    md.append(
        "- **Which columns may cause leakage?** `Resolution`, `Time to Resolution`, `Customer Satisfaction Rating`, `First Response Time`, and `Ticket Status` (all post-intake/post-resolution fields)."
    )
    md.append(
        f"- **Are there duplicates?** Exact duplicate rows: {exact_dup_rows}; duplicate `Ticket ID`s: {dup_id_count}; duplicate `Ticket Subject`s: {dup_subject_count:,}; duplicate `Ticket Description`s: {dup_desc_count:,}; duplicate (`Ticket Subject`, `Ticket Description`) pairs: {dup_subj_desc_count:,}."
    )
    md.append(
        "- **Are there missing values?** Yes, in `First Response Time`, `Time to Resolution`, `Resolution`, and `Customer Satisfaction Rating` (see Section 5 for exact counts and percentages)."
    )
    md.append(
        "- **What needs to be investigated in Step 2?** Detailed EDA on target class balance, datetime parsing and ordering (`Date of Purchase` <= `First Response Time` <= `Time to Resolution`), template placeholder prevalence in `Ticket Description`, exact/near-duplicate text grouping to prevent split leakage, and a statistically sound sampling strategy (e.g., 4,000-row stratified/group-aware sample if required).\n"
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")

    # Print concise summary to stdout
    print(f"CSV files found in {RAW_DIR}: {len(files_info)}")
    for f in files_info:
        print(f"  - {f['name']} ({f['size_human']})")
    print(f"Selected dataset: {selected['name']}")
    print(f"Exact shape: {n_rows} rows x {n_cols} columns")
    print(f"Memory usage: {format_bytes(mem_bytes)}")
    print("\nMissing values:")
    if missing_only.empty:
        print("  None")
    else:
        for _, r in missing_only.iterrows():
            print(f"  - {r['Column']}: {r['Missing Count']} ({r['Missing %']})")
    print("\nDuplicates:")
    print(f"  - Exact duplicate rows: {exact_dup_rows}")
    print(f"  - Duplicate Ticket IDs: {dup_id_count}")
    print(f"  - Duplicate Ticket Subjects: {dup_subject_count}")
    print(f"  - Duplicate Ticket Descriptions: {dup_desc_count}")
    print(f"  - Duplicate Subject + Description pairs: {dup_subj_desc_count}")
    print(f"\nReport written to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
