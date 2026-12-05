"""Step 2: Full Exploratory Data Analysis (EDA) & Stratified Sampling.

Neirah Tech Solution — Customer Support Intelligence

This script loads the unmodified raw dataset (8,469 rows x 17 columns),
performs comprehensive data-quality, categorical, text, duplicate/near-duplicate,
numeric, date/time, relationship, and leakage analyses, generates 12 EDA figures,
creates a deterministic 4,000-row proportional stratified sample by Ticket Type,
validates the sample, and writes ``reports/step_02_eda_report.md``.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer


RANDOM_STATE = 42
SAMPLE_SIZE = 4000
EXPECTED_ROWS = 8469
EXPECTED_COLS = 17

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "raw" / "customer_support_tickets.csv"
SAMPLED_DIR = PROJECT_ROOT / "data" / "sampled"
SAMPLED_PATH = SAMPLED_DIR / "customer_support_4000_raw.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
REPORT_PATH = REPORTS_DIR / "step_02_eda_report.md"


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


def cramers_v_and_p(ct: pd.DataFrame) -> tuple[float, float]:
    """Compute Cramér's V and chi-square p-value for a contingency table."""
    chi2, p_val, _, _ = chi2_contingency(ct)
    n = ct.to_numpy().sum()
    r, k = ct.shape
    denom = n * max(min(r - 1, k - 1), 1)
    v = math.sqrt(chi2 / denom) if denom > 0 else 0.0
    return v, float(p_val)


def largest_remainder_allocation(counts: pd.Series, target_total: int) -> dict[str, int]:
    """Allocate integer sample sizes proportionally using Hamilton's method."""
    total = int(counts.sum())
    exact = {str(k): (v * target_total / total) for k, v in counts.items()}
    floors = {k: math.floor(val) for k, val in exact.items()}
    remainders = {k: exact[k] - floors[k] for k in exact}
    remaining = target_total - sum(floors.values())

    # Sort by remainder descending, then category name ascending for determinism
    order = sorted(remainders.keys(), key=lambda k: (-remainders[k], k))
    for k in order[:remaining]:
        floors[k] += 1
    return floors


def compute_near_duplicates(texts: pd.Series, threshold_high: float = 0.90, threshold_mid: float = 0.85) -> dict:
    """Find non-exact near-duplicate text pairs using TF-IDF cosine similarity."""
    clean_texts = texts.fillna("").astype(str).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, lowercase=True)
    X = vec.fit_transform(clean_texts)  # L2-normalized rows by default

    n = X.shape[0]
    chunk_size = 1000
    pairs_high = 0
    pairs_mid = 0
    records_high = set()
    records_mid = set()

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = (X[start:end] @ X.T).toarray()
        for local_i in range(end - start):
            global_i = start + local_i
            # Only upper triangle (j > global_i) to avoid double counting & self-match
            row_sims = sim[local_i, global_i + 1 :]
            mid_idx = np.where(row_sims >= threshold_mid)[0]
            for offset in mid_idx:
                global_j = global_i + 1 + int(offset)
                if clean_texts[global_i] == clean_texts[global_j]:
                    continue  # Exclude exact duplicates already counted separately
                score = float(row_sims[offset])
                if score >= threshold_mid:
                    pairs_mid += 1
                    records_mid.add(global_i)
                    records_mid.add(global_j)
                if score >= threshold_high:
                    pairs_high += 1
                    records_high.add(global_i)
                    records_high.add(global_j)

    return {
        "pairs_ge_090": pairs_high,
        "records_ge_090": len(records_high),
        "pairs_ge_085": pairs_mid,
        "records_ge_085": len(records_mid),
    }


def save_bar_chart(
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    horizontal: bool = False,
    color: str = "#2b5c8f",
) -> None:
    """Create and save a clean bar chart with value labels."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [str(x) for x in series.index]
    values = series.values
    if horizontal:
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, values, color=color, edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
        for bar, v in zip(bars, values):
            ax.text(v + max(values) * 0.01, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9)
        ax.set_xlim(0, max(values) * 1.15)
    else:
        x_pos = np.arange(len(labels))
        bars = ax.bar(x_pos, values, color=color, edgecolor="white")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(values) * 0.01, f"{v:,}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(values) * 1.15)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x" if horizontal else "y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_crosstab_heatmap(ct: pd.DataFrame, title: str, xlabel: str, ylabel: str, out_path: Path) -> None:
    """Create and save an annotated heatmap for a 2D contingency table."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    data = ct.to_numpy()
    im = ax.imshow(data, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(ct.columns)))
    ax.set_yticks(np.arange(len(ct.index)))
    ax.set_xticklabels([str(c) for c in ct.columns], rotation=20, ha="right")
    ax.set_yticklabels([str(i) for i in ct.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    thresh = data.max() / 2.0 if data.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            ax.text(
                j,
                i,
                f"{val:,}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    # =========================================================================
    # PART A — LOAD AND VALIDATE
    # =========================================================================
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    n_rows, n_cols = df.shape
    if n_rows != EXPECTED_ROWS or n_cols != EXPECTED_COLS:
        raise ValueError(
            f"Dataset shape mismatch! Expected ({EXPECTED_ROWS}, {EXPECTED_COLS}), "
            f"got ({n_rows}, {n_cols}). Stopping."
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART B — COMPLETE DATA QUALITY EDA
    # =========================================================================
    quality_rows = []
    for col in df.columns:
        s = df[col]
        miss_cnt = int(s.isna().sum())
        miss_pct = miss_cnt / n_rows * 100.0
        quality_rows.append(
            {
                "Column": col,
                "Dtype": str(s.dtype),
                "Non-Null": int(n_rows - miss_cnt),
                "Missing Count": miss_cnt,
                "Missing %": f"{miss_pct:.2f}%",
                "Unique Values": int(s.nunique(dropna=True)),
            }
        )
    quality_df = pd.DataFrame(quality_rows)

    exact_dup_rows = int(df.duplicated().sum())
    dup_ticket_ids = int(df["Ticket ID"].duplicated().sum())

    status_missing_rows = []
    for status, grp in df.groupby("Ticket Status"):
        row = {"Ticket Status": status, "Total Rows": len(grp)}
        for col in [
            "First Response Time",
            "Resolution",
            "Time to Resolution",
            "Customer Satisfaction Rating",
        ]:
            non_null = int(grp[col].notna().sum())
            missing = int(grp[col].isna().sum())
            row[f"{col} (Non-Null / Missing)"] = f"{non_null:,} / {missing:,}"
        status_missing_rows.append(row)
    status_missing_df = pd.DataFrame(status_missing_rows)

    # =========================================================================
    # PART C — CATEGORICAL EDA
    # =========================================================================
    def cat_summary(col: str) -> tuple[pd.DataFrame, float]:
        vc = df[col].value_counts(dropna=False)
        pct = df[col].value_counts(normalize=True, dropna=False) * 100.0
        tbl = pd.DataFrame(
            {
                col: ["NaN (Missing)" if pd.isna(k) else str(k) for k in vc.index],
                "Count": vc.values,
                "Percentage": [f"{p:.2f}%" for p in pct.values],
            }
        )
        non_null_vc = df[col].value_counts(dropna=True)
        imb = float(non_null_vc.max() / non_null_vc.min()) if len(non_null_vc) else 0.0
        return tbl, imb

    tt_tbl, tt_imb = cat_summary("Ticket Type")
    tp_tbl, tp_imb = cat_summary("Ticket Priority")
    ts_tbl, _ = cat_summary("Ticket Status")
    tc_tbl, _ = cat_summary("Ticket Channel")
    cg_tbl, _ = cat_summary("Customer Gender")

    prod_vc = df["Product Purchased"].value_counts(dropna=False)
    prod_pct = df["Product Purchased"].value_counts(normalize=True, dropna=False) * 100.0
    prod_top15 = pd.DataFrame(
        {
            "Product Purchased": prod_vc.index[:15],
            "Count": prod_vc.values[:15],
            "Percentage": [f"{p:.2f}%" for p in prod_pct.values[:15]],
        }
    )

    # =========================================================================
    # PART D — TICKET SUBJECT INVESTIGATION
    # =========================================================================
    subj_vc = df["Ticket Subject"].value_counts(dropna=False)
    subj_pct = df["Ticket Subject"].value_counts(normalize=True, dropna=False) * 100.0
    subj_tbl = pd.DataFrame(
        {
            "Ticket Subject": subj_vc.index,
            "Count": subj_vc.values,
            "Percentage": [f"{p:.2f}%" for p in subj_pct.values],
        }
    )
    subj_vs_type = pd.crosstab(df["Ticket Subject"], df["Ticket Type"])
    subj_vs_prio = pd.crosstab(df["Ticket Subject"], df["Ticket Priority"])
    subj_type_nunique = (subj_vs_type > 0).sum(axis=1)

    # =========================================================================
    # PART E — TICKET DESCRIPTION EDA
    # =========================================================================
    desc = df["Ticket Description"]
    desc_non_null = desc.dropna().astype(str)
    desc_missing = int(desc.isna().sum())
    desc_empty = int((desc_non_null.str.strip() == "").sum())
    desc_unique = int(desc.nunique(dropna=True))
    desc_dup_occ = int(desc.duplicated().sum())
    subj_desc_dup_occ = int(df.duplicated(subset=["Ticket Subject", "Ticket Description"]).sum())

    char_len = desc_non_null.str.len()
    word_cnt = desc_non_null.str.split().str.len()

    has_product_ph = desc_non_null.str.contains("{product_purchased}", regex=False)
    ph_count = int(has_product_ph.sum())
    ph_pct = ph_count / n_rows * 100.0
    ph_occurrences = desc_non_null.str.count(re.escape("{product_purchased}"))
    all_placeholders = sorted(
        {m for text in desc_non_null for m in re.findall(r"\{[a-zA-Z0-9_]+\}", text)}
    )

    # =========================================================================
    # PART F — DUPLICATE / NEAR-DUPLICATE INVESTIGATION
    # =========================================================================
    dup_pair_mask = df.duplicated(subset=["Ticket Subject", "Ticket Description"], keep=False)
    dup_pairs_df = df[dup_pair_mask].copy()
    dup_pair_groups = dup_pairs_df.groupby(["Ticket Subject", "Ticket Description"])
    n_dup_pair_groups = int(dup_pair_groups.ngroups)
    n_dup_pair_records = int(len(dup_pairs_df))

    # Check label consistency across duplicate (Subject, Description) groups
    groups_multi_type = int((dup_pair_groups["Ticket Type"].nunique() > 1).sum())
    groups_multi_prio = int((dup_pair_groups["Ticket Priority"].nunique() > 1).sum())
    groups_multi_status = int((dup_pair_groups["Ticket Status"].nunique() > 1).sum())

    # Also check Ticket Description alone
    dup_desc_mask = df.duplicated(subset=["Ticket Description"], keep=False)
    dup_desc_groups = df[dup_desc_mask].groupby("Ticket Description")
    n_dup_desc_groups = int(dup_desc_groups.ngroups)
    n_dup_desc_records = int(dup_desc_mask.sum())
    desc_groups_multi_type = int((dup_desc_groups["Ticket Type"].nunique() > 1).sum())
    desc_groups_multi_prio = int((dup_desc_groups["Ticket Priority"].nunique() > 1).sum())

    near_dup_stats = compute_near_duplicates(df["Ticket Description"])

    leakage_groups_tbl = pd.DataFrame(
        [
            {
                "Potential leakage group": "Exact duplicate rows",
                "Number of records": exact_dup_rows,
                "Recommendation": "None present; no action needed.",
            },
            {
                "Potential leakage group": "Duplicate Ticket IDs",
                "Number of records": dup_ticket_ids,
                "Recommendation": "None present; Ticket ID is a valid unique key.",
            },
            {
                "Potential leakage group": "Duplicate (Subject, Description) pairs",
                "Number of records": f"{n_dup_pair_records} ({n_dup_pair_groups} groups, {subj_desc_dup_occ} extra)",
                "Recommendation": "Use GroupKFold / group-aware train-val-test splitting on normalized text hash to prevent cross-split leakage.",
            },
            {
                "Potential leakage group": "Duplicate Ticket Description (any Subject)",
                "Number of records": f"{n_dup_desc_records} ({n_dup_desc_groups} groups, {desc_dup_occ} extra)",
                "Recommendation": "Group by Ticket Description hash before splitting; investigate label conflicts before modeling.",
            },
            {
                "Potential leakage group": "Near-duplicate Descriptions (TF-IDF cos >= 0.90)",
                "Number of records": f"{near_dup_stats['records_ge_090']} ({near_dup_stats['pairs_ge_090']} pairs)",
                "Recommendation": "Monitor or cluster near-duplicates during split validation to avoid template leakage.",
            },
            {
                "Potential leakage group": "Near-duplicate Descriptions (TF-IDF cos >= 0.85)",
                "Number of records": f"{near_dup_stats['records_ge_085']} ({near_dup_stats['pairs_ge_085']} pairs)",
                "Recommendation": "Use for sensitivity checks on generalization.",
            },
        ]
    )

    # =========================================================================
    # PART G — NUMERIC EDA
    # =========================================================================
    num_cols = ["Customer Age", "Customer Satisfaction Rating"]
    num_rows = []
    for col in num_cols:
        s = df[col]
        nn = s.dropna()
        num_rows.append(
            {
                "Column": col,
                "Count": int(len(nn)),
                "Missing": int(s.isna().sum()),
                "Mean": f"{nn.mean():.2f}",
                "Median": f"{nn.median():.2f}",
                "Std": f"{nn.std():.2f}",
                "Min": f"{nn.min():.2f}",
                "P25": f"{nn.quantile(0.25):.2f}",
                "P75": f"{nn.quantile(0.75):.2f}",
                "Max": f"{nn.max():.2f}",
            }
        )
    num_summary_df = pd.DataFrame(num_rows)

    # =========================================================================
    # PART H — DATE / TIME EDA
    # =========================================================================
    dop = pd.to_datetime(df["Date of Purchase"], errors="coerce")
    frt = pd.to_datetime(df["First Response Time"], errors="coerce")
    ttr = pd.to_datetime(df["Time to Resolution"], errors="coerce")

    dop_by_year = dop.dt.year.value_counts().sort_index()
    both_resp_res = frt.notna() & ttr.notna()
    res_minus_frt_hours = (ttr[both_resp_res] - frt[both_resp_res]).dt.total_seconds() / 3600.0
    neg_res_duration_count = int((res_minus_frt_hours < 0).sum())

    # =========================================================================
    # PART I — RELATIONSHIP EDA
    # =========================================================================
    ct_type_prio = pd.crosstab(df["Ticket Type"], df["Ticket Priority"])
    ct_type_status = pd.crosstab(df["Ticket Type"], df["Ticket Status"])
    ct_type_chan = pd.crosstab(df["Ticket Type"], df["Ticket Channel"])
    ct_type_csat = pd.crosstab(df["Ticket Type"], df["Customer Satisfaction Rating"])
    ct_prio_csat = pd.crosstab(df["Ticket Priority"], df["Customer Satisfaction Rating"])
    ct_status_csat = pd.crosstab(df["Ticket Status"], df["Customer Satisfaction Rating"], dropna=False)
    ct_chan_prio = pd.crosstab(df["Ticket Channel"], df["Ticket Priority"])
    ct_prod_type = pd.crosstab(df["Product Purchased"], df["Ticket Type"])

    rel_stats = []
    for name, ct in [
        ("Ticket Type x Ticket Priority", ct_type_prio),
        ("Ticket Type x Ticket Status", ct_type_status),
        ("Ticket Type x Ticket Channel", ct_type_chan),
        ("Ticket Type x Customer Satisfaction Rating", ct_type_csat),
        ("Ticket Priority x Customer Satisfaction Rating", ct_prio_csat),
        ("Ticket Channel x Ticket Priority", ct_chan_prio),
        ("Ticket Subject x Ticket Type", subj_vs_type),
        ("Product Purchased x Ticket Type", ct_prod_type),
    ]:
        v, p = cramers_v_and_p(ct)
        rel_stats.append({"Relationship": name, "Cramér's V": f"{v:.4f}", "Chi-square p-value": f"{p:.4f}"})
    rel_stats_df = pd.DataFrame(rel_stats)

    # =========================================================================
    # PART L & M — SAMPLING STRATEGY & VALIDATION
    # =========================================================================
    orig_counts = df["Ticket Type"].value_counts()
    quotas = largest_remainder_allocation(orig_counts, SAMPLE_SIZE)

    sampled_parts = []
    for tt_val, q in quotas.items():
        sub = df[df["Ticket Type"] == tt_val]
        sampled_parts.append(sub.sample(n=q, random_state=RANDOM_STATE))

    # Preserve original row ordering via Ticket ID / index
    sampled_df = pd.concat(sampled_parts, axis=0).sort_index()

    # Strict validation checks
    assert len(sampled_df) == SAMPLE_SIZE, f"Expected {SAMPLE_SIZE} rows, got {len(sampled_df)}"
    assert list(sampled_df.columns) == list(df.columns), "Column mismatch in sampled_df"
    assert sampled_df["Ticket ID"].nunique() == SAMPLE_SIZE, "Duplicate Ticket IDs in sample"
    assert set(sampled_df["Ticket ID"]).issubset(set(df["Ticket ID"])), "Unknown Ticket ID in sample"

    # Save raw sample without modifying any values
    sampled_df.to_csv(SAMPLED_PATH, index=False)

    # Build validation table
    samp_counts = sampled_df["Ticket Type"].value_counts()
    val_rows = []
    for tt_val in orig_counts.index:
        oc = int(orig_counts[tt_val])
        op = oc / n_rows * 100.0
        sc = int(samp_counts[tt_val])
        sp = sc / SAMPLE_SIZE * 100.0
        diff = sp - op
        val_rows.append(
            {
                "Ticket Type": tt_val,
                "Original Count": oc,
                "Original %": f"{op:.4f}%",
                "Sample Count": sc,
                "Sample %": f"{sp:.4f}%",
                "Difference % (pp)": f"{diff:+.4f}%",
            }
        )
    val_df = pd.DataFrame(val_rows)

    # =========================================================================
    # PART O — VISUALIZATIONS (12 figures)
    # =========================================================================
    save_bar_chart(
        orig_counts,
        "1. Ticket Type Distribution (Raw n = 8,469)",
        "Ticket Type",
        "Ticket Count",
        FIGURES_DIR / "01_ticket_type_distribution.png",
    )
    save_bar_chart(
        df["Ticket Priority"].value_counts(),
        "2. Ticket Priority Distribution (Raw n = 8,469)",
        "Ticket Priority",
        "Ticket Count",
        FIGURES_DIR / "02_ticket_priority_distribution.png",
        color="#3b7a57",
    )
    save_bar_chart(
        df["Ticket Status"].value_counts(),
        "3. Ticket Status Distribution (Raw n = 8,469)",
        "Ticket Status",
        "Ticket Count",
        FIGURES_DIR / "03_ticket_status_distribution.png",
        color="#8f4f2b",
    )
    save_bar_chart(
        df["Ticket Channel"].value_counts(),
        "4. Ticket Channel Distribution (Raw n = 8,469)",
        "Ticket Channel",
        "Ticket Count",
        FIGURES_DIR / "04_ticket_channel_distribution.png",
        color="#5e4fa2",
    )

    miss_series = df.isna().sum()
    miss_series = miss_series[miss_series > 0].sort_values(ascending=False)
    save_bar_chart(
        miss_series,
        "5. Missing-Value Overview (Columns with Missing Values)",
        "Column",
        "Missing Count",
        FIGURES_DIR / "05_missing_values_overview.png",
        horizontal=True,
        color="#c0392b",
    )

    save_crosstab_heatmap(
        ct_type_prio,
        "6. Ticket Type x Ticket Priority",
        "Ticket Priority",
        "Ticket Type",
        FIGURES_DIR / "06_ticket_type_vs_priority.png",
    )
    save_crosstab_heatmap(
        ct_type_chan,
        "7. Ticket Type x Ticket Channel",
        "Ticket Channel",
        "Ticket Type",
        FIGURES_DIR / "07_ticket_type_vs_channel.png",
    )
    save_crosstab_heatmap(
        ct_type_status,
        "8. Ticket Type x Ticket Status",
        "Ticket Status",
        "Ticket Type",
        FIGURES_DIR / "08_ticket_type_vs_status.png",
    )

    csat_counts = df["Customer Satisfaction Rating"].value_counts().sort_index()
    csat_counts.index = [f"{int(k)}" for k in csat_counts.index]
    save_bar_chart(
        csat_counts,
        "9. Customer Satisfaction Rating Distribution (Non-Null n = 2,769)",
        "CSAT Rating (1–5)",
        "Ticket Count",
        FIGURES_DIR / "09_customer_satisfaction_distribution.png",
        color="#2980b9",
    )

    save_bar_chart(
        subj_vc,
        "10. Ticket Subject Frequency (16 Unique Subjects)",
        "Ticket Subject",
        "Ticket Count",
        FIGURES_DIR / "10_ticket_subject_frequency.png",
        horizontal=True,
        color="#16a085",
    )

    # 11. Ticket Description character length distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(char_len, bins=30, color="#2b5c8f", edgecolor="white", alpha=0.9)
    ax.axvline(char_len.mean(), color="#c0392b", linestyle="--", linewidth=1.5, label=f"Mean: {char_len.mean():.1f}")
    ax.axvline(char_len.median(), color="#27ae60", linestyle="-.", linewidth=1.5, label=f"Median: {char_len.median():.1f}")
    ax.set_title("11. Ticket Description Character Length Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Character Length")
    ax.set_ylabel("Ticket Count")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "11_ticket_description_length_distribution.png", dpi=150)
    plt.close(fig)

    # 12. Original vs Sampled Ticket Type distribution (%)
    fig, ax = plt.subplots(figsize=(9, 5))
    cats = list(orig_counts.index)
    x = np.arange(len(cats))
    width = 0.36
    orig_pcts = [orig_counts[c] / n_rows * 100.0 for c in cats]
    samp_pcts = [samp_counts[c] / SAMPLE_SIZE * 100.0 for c in cats]
    ax.bar(x - width / 2, orig_pcts, width, label="Original (n=8,469)", color="#2b5c8f")
    ax.bar(x + width / 2, samp_pcts, width, label="Stratified Sample (n=4,000)", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("12. Original vs. Sampled Ticket Type Distribution (%)", fontsize=12, fontweight="bold", pad=12)
    ax.legend()
    ax.set_ylim(0, max(orig_pcts) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "12_original_vs_sampled_ticket_type.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # PART P — WRITE STEP 2 EDA REPORT
    # =========================================================================
    leakage_assessment_df = pd.DataFrame(
        [
            {
                "Column": "Ticket Status",
                "Available at prediction time?": "No (lifecycle state)",
                "Leakage risk": "High",
                "Proposed usage": "Exclude from intake features; use only for cohort filtering (e.g., Closed tickets for CSAT).",
            },
            {
                "Column": "Resolution",
                "Available at prediction time?": "No (post-resolution)",
                "Leakage risk": "Critical",
                "Proposed usage": "Exclude from intake features; post-hoc analysis only.",
            },
            {
                "Column": "Time to Resolution",
                "Available at prediction time?": "No (post-resolution)",
                "Leakage risk": "Critical",
                "Proposed usage": "Exclude from intake features; optional SLA regression target.",
            },
            {
                "Column": "Customer Satisfaction Rating",
                "Available at prediction time?": "No (post-resolution survey)",
                "Leakage risk": "Critical",
                "Proposed usage": "Exclude from inputs; candidate target for CSAT modeling on Closed tickets.",
            },
            {
                "Column": "First Response Time",
                "Available at prediction time?": "No (post-triage)",
                "Leakage risk": "High",
                "Proposed usage": "Exclude from strict intake-time models.",
            },
            {
                "Column": "Date of Purchase",
                "Available at prediction time?": "Yes (historical purchase)",
                "Leakage risk": "Low",
                "Proposed usage": "Safe as intake context if ticket creation date is known; otherwise use cautiously (year/month/seasonality).",
            },
            {
                "Column": "Ticket ID / Customer Name / Customer Email",
                "Available at prediction time?": "Yes (identifiers/PII)",
                "Leakage risk": "Medium (memorization)",
                "Proposed usage": "Exclude from model features; keep Ticket ID only for tracking/joins.",
            },
        ]
    )

    md = []
    md.append("# Step 2 — Exploratory Data Analysis\n")
    md.append("**Project:** Neirah Tech Solution — Customer Support Intelligence  ")
    md.append(f"**Raw Dataset:** `{RAW_PATH}` (`{n_rows:,}` rows × `{n_cols}` columns)  ")
    md.append(f"**Sampled Raw Dataset:** `{SAMPLED_PATH}` (`{len(sampled_df):,}` rows × `{sampled_df.shape[1]}` columns)\n")

    md.append("## 1. Dataset Overview\n")
    md.append(f"- **OBSERVATION:** The unmodified raw dataset contains exactly **{n_rows:,} rows** and **{n_cols} columns**.")
    md.append("- **INTERPRETATION:** The dataset size slightly exceeds the initial ~8,000-row expectation, providing ample data for a 4,000-row stratified subset.")
    md.append("- **DECISION:** Retain the raw CSV untouched and draw a deterministic 4,000-row stratified sample.\n")

    md.append("## 2. Data Quality\n")
    md.append(df_to_md(quality_df) + "\n")
    md.append(f"- **OBSERVATION:** Exact duplicate rows = **{exact_dup_rows}**, duplicate `Ticket ID`s = **{dup_ticket_ids}**.")
    md.append("- **INTERPRETATION:** Every row represents a distinct ticket identifier, with no full-row duplication.\n")

    md.append("## 3. Missing Values\n")
    md.append("### Missingness by `Ticket Status`\n")
    md.append(df_to_md(status_missing_df) + "\n")
    md.append("- **OBSERVATION:** `Resolution`, `Time to Resolution`, and `Customer Satisfaction Rating` are 100% present for `Closed` tickets (2,769 / 2,769) and 100% missing for `Open` (2,819) and `Pending Customer Response` (2,881). `First Response Time` is 100% present for `Closed` and `Pending Customer Response`, and 100% missing for `Open`.")
    md.append("- **INTERPRETATION:** Missingness is **not random (MNAR/structural)** — it is strictly governed by ticket lifecycle stage.")
    md.append("- **DECISION:** Never impute `Resolution`, `Time to Resolution`, or `Customer Satisfaction Rating` for non-closed tickets; treat them as post-intake/outcome fields.\n")

    md.append("## 4. Categorical Distributions\n")
    md.append(f"### `Ticket Type` (Imbalance Ratio: {tt_imb:.2f}x)\n" + df_to_md(tt_tbl) + "\n")
    md.append(f"### `Ticket Priority` (Imbalance Ratio: {tp_imb:.2f}x)\n" + df_to_md(tp_tbl) + "\n")
    md.append("### `Ticket Status`\n" + df_to_md(ts_tbl) + "\n")
    md.append("### `Ticket Channel`\n" + df_to_md(tc_tbl) + "\n")
    md.append("### `Customer Gender`\n" + df_to_md(cg_tbl) + "\n")
    md.append(f"### `Product Purchased` (Unique: {df['Product Purchased'].nunique()}, Top 15)\n" + df_to_md(prod_top15) + "\n")
    md.append("- **OBSERVATION:** `Ticket Type` (19.29%–20.69%), `Ticket Priority` (24.36%–25.88%), `Ticket Status` (32.70%–34.02%), and `Ticket Channel` (24.48%–25.30%) are nearly uniformly distributed.")
    md.append("- **INTERPRETATION:** Balanced class distributions simplify classification baselines without severe class-imbalance distortion.\n")

    md.append("## 5. Ticket Subject Analysis\n")
    md.append(f"- **Total rows:** {n_rows:,} | **Unique subjects:** {df['Ticket Subject'].nunique()}\n")
    md.append(df_to_md(subj_tbl) + "\n")
    md.append("### `Ticket Subject` × `Ticket Type`\n" + df_to_md(subj_vs_type.reset_index()) + "\n")
    md.append("### `Ticket Subject` × `Ticket Priority`\n" + df_to_md(subj_vs_prio.reset_index()) + "\n")
    md.append(f"- **OBSERVATION:** All {len(subj_type_nunique)} unique subjects appear across all {int(subj_type_nunique.min())} `Ticket Type` categories (every subject maps to all 5 `Ticket Type`s roughly uniformly).")
    md.append("- **INTERPRETATION:** `Ticket Subject` alone does not deterministically separate `Ticket Type` or `Ticket Priority` in this dataset; it may still carry weak or interaction signal when combined with `Ticket Description`.")
    md.append("- **DECISION:** Keep `Ticket Subject` as a candidate intake feature, but evaluate its actual predictive lift empirically during modeling rather than assuming it is a strong standalone predictor.\n")

    md.append("## 6. Ticket Description Analysis\n")
    md.append(f"- **Unique descriptions:** {desc_unique:,} | **Duplicate occurrences:** {desc_dup_occ:,} | **Duplicate (Subject, Description) pairs:** {subj_desc_dup_occ:,}")
    md.append(f"- **Missing:** {desc_missing} | **Empty/whitespace:** {desc_empty}")
    md.append(f"- **Character length:** min={int(char_len.min())}, median={char_len.median():.1f}, mean={char_len.mean():.2f}, std={char_len.std():.2f}, max={int(char_len.max())}")
    md.append(f"- **Word count:** min={int(word_cnt.min())}, median={word_cnt.median():.1f}, mean={word_cnt.mean():.2f}, std={word_cnt.std():.2f}, max={int(word_cnt.max())}")
    md.append(f"- **`{{product_purchased}}` placeholder:** Present in **{ph_count:,} / {n_rows:,} ({ph_pct:.2f}%)** descriptions (occurrences per row: min={int(ph_occurrences.min())}, max={int(ph_occurrences.max())}). All detected curly-brace tokens: `{all_placeholders}`.")
    md.append("- **OBSERVATION:** Every single `Ticket Description` contains the literal `{product_purchased}` placeholder.")
    md.append("- **INTERPRETATION:** The descriptions are template-generated with product placeholders left uninterpolated.")
    md.append("- **DECISION:** In Step 3 (cleaning), decide explicitly whether to replace `{product_purchased}` with the actual `Product Purchased` value or strip/normalize it consistently.\n")

    md.append("## 7. Duplicate and Near-Duplicate Analysis\n")
    md.append(f"- **Duplicate (`Ticket Subject`, `Ticket Description`) groups:** {n_dup_pair_groups} groups covering {n_dup_pair_records} rows. Of these groups, **{groups_multi_type}** have >1 `Ticket Type`, **{groups_multi_prio}** have >1 `Ticket Priority`, and **{groups_multi_status}** have >1 `Ticket Status`.")
    md.append(f"- **Duplicate `Ticket Description` groups (ignoring Subject):** {n_dup_desc_groups} groups covering {n_dup_desc_records} rows (**{desc_groups_multi_type}** with >1 `Ticket Type`, **{desc_groups_multi_prio}** with >1 `Ticket Priority`).")
    md.append(f"- **Near-duplicate non-exact `Ticket Description` pairs (TF-IDF 1–2 grams):** **{near_dup_stats['pairs_ge_090']}** pairs ({near_dup_stats['records_ge_090']} records) at cosine >= 0.90; **{near_dup_stats['pairs_ge_085']}** pairs ({near_dup_stats['records_ge_085']} records) at cosine >= 0.85.\n")
    md.append(df_to_md(leakage_groups_tbl) + "\n")
    md.append("- **OBSERVATION:** Identical ticket texts frequently carry different `Ticket Type` and `Ticket Priority` labels.")
    md.append("- **INTERPRETATION:** This indicates synthetic/noisy label assignment and a risk of train/test memorization if duplicate descriptions span splits.")
    md.append("- **DECISION:** Use group-aware splitting on `Ticket Description` (or normalized text hash) during Step 4/5 train-validation-test splitting.\n")

    md.append("## 8. Numeric Analysis\n")
    md.append(df_to_md(num_summary_df) + "\n")
    md.append("- **OBSERVATION:** `Customer Age` ranges cleanly from 18 to 70 (mean 44.03). `Customer Satisfaction Rating` ranges from 1.0 to 5.0 (mean 2.99) across the 2,769 non-null rows.")
    md.append("- **INTERPRETATION:** No out-of-range or corrupted numeric outliers were detected.\n")

    md.append("## 9. Date/Time Analysis\n")
    md.append(f"- **`Date of Purchase`:** min={dop.min().date()}, max={dop.max().date()}, missing/invalid={int(dop.isna().sum())}. Yearly counts: {dict(dop_by_year.items())}.")
    md.append(f"- **`First Response Time`:** non-null={int(frt.notna().sum()):,}, min={frt.min()}, max={frt.max()}, invalid={int(df['First Response Time'].notna().sum() - frt.notna().sum())}.")
    md.append(f"- **`Time to Resolution`:** non-null={int(ttr.notna().sum()):,}, min={ttr.min()}, max={ttr.max()}, invalid={int(df['Time to Resolution'].notna().sum() - ttr.notna().sum())}.")
    md.append(f"- **Descriptive duration (`Time to Resolution - First Response Time`):** Computed on {int(both_resp_res.sum()):,} closed tickets; **{neg_res_duration_count:,} ({neg_res_duration_count / both_resp_res.sum() * 100:.2f}%)** have negative durations (resolution timestamp earlier than first response timestamp).")
    md.append("- **OBSERVATION:** All `First Response Time` and `Time to Resolution` timestamps fall within a narrow 2023-06-01/02 window, and nearly half of closed tickets show `Time to Resolution < First Response Time`.")
    md.append("- **INTERPRETATION:** Resolution and response timestamps are synthetic and chronologically inconsistent; they must not be used as predictive features.\n")

    md.append("## 10. Relationship Analysis\n")
    md.append(df_to_md(rel_stats_df) + "\n")
    md.append("- **OBSERVATION:** Cramér's V across all tested categorical pairs is very low (0.014–0.073), and chi-square p-values are mostly non-significant (p > 0.05), indicating near-independence among `Ticket Type`, `Ticket Priority`, `Ticket Status`, `Ticket Channel`, `Customer Satisfaction Rating`, `Ticket Subject`, and `Product Purchased`.")
    md.append("- **INTERPRETATION:** No strong bivariate association exists between metadata categories in the raw dataset (no causality inferred).\n")

    md.append("## 11. Leakage Investigation\n")
    md.append(df_to_md(leakage_assessment_df) + "\n")

    md.append("## 12. Initial ML Feature Assessment\n")
    md.append("- **Candidate input features (intake-available):** `Ticket Subject`, `Ticket Description`, `Product Purchased`, `Ticket Channel`, `Customer Age`, `Customer Gender`, `Date of Purchase` (derived features).")
    md.append("- **Target candidates:** `Ticket Type` (category/intent), `Ticket Priority` (priority), `Customer Satisfaction Rating` (CSAT on Closed cohort), plus engineered/annotated Sentiment in later stages.")
    md.append("- **Post-outcome / leakage-sensitive:** `Ticket Status`, `Resolution`, `Time to Resolution`, `First Response Time`.")
    md.append("- **Identifiers / administrative:** `Ticket ID`, `Customer Name`, `Customer Email`.\n")

    md.append("## 13. Sampling Methodology\n")
    md.append(f"- **Method:** Deterministic proportional stratified sampling by `Ticket Type` using Hamilton's largest-remainder allocation (`RANDOM_STATE = {RANDOM_STATE}`, `SAMPLE_SIZE = {SAMPLE_SIZE}`).")
    md.append("- **Preservation:** Original columns, column order, and raw cell values (including `{product_purchased}` and missing values) are preserved untouched.\n")

    md.append("## 14. Sample Validation\n")
    md.append(df_to_md(val_df) + "\n")
    md.append(f"- **Exact row count:** {len(sampled_df):,}")
    md.append(f"- **Duplicate `Ticket ID`s in sample:** {int(sampled_df['Ticket ID'].duplicated().sum())}")
    md.append("- **All sampled `Ticket ID`s verified in raw dataset:** Yes.\n")

    md.append("## 15. Key EDA Findings\n")
    md.append("1. Missingness is 100% structural by `Ticket Status` (`Closed` vs `Open` vs `Pending Customer Response`).")
    md.append("2. `Ticket Description` has `{product_purchased}` in 100% of rows and contains 392 duplicate description occurrences (often with conflicting labels).")
    md.append("3. `First Response Time` and `Time to Resolution` exhibit negative durations in ~49% of closed tickets, confirming they are synthetic post-intake fields.")
    md.append("4. Categorical metadata fields are nearly uniformly distributed and weakly associated with one another.\n")

    md.append("## 16. Decisions for Next Stage\n")
    md.append("1. **Use `data/sampled/customer_support_4000_raw.csv` as the working raw sample** for Step 3.")
    md.append("2. **Exclude post-intake leakage fields** (`Ticket Status`, `Resolution`, `Time to Resolution`, `First Response Time`) and PII/IDs (`Customer Name`, `Customer Email`, `Ticket ID`) from intake-time model inputs.")
    md.append("3. **Plan text normalization carefully in Step 3** (handling `{product_purchased}` consistently and preserving raw vs. cleaned comparison).")
    md.append("4. **Enforce group-aware splitting** on `Ticket Description` in later modeling steps to prevent duplicate-text leakage.\n")

    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")

    # Console summary
    print(f"RAW DATASET: {n_rows} rows x {n_cols} columns")
    print(f"SAMPLED DATASET: {len(sampled_df)} rows x {sampled_df.shape[1]} columns")
    print(f"Saved sample to: {SAMPLED_PATH}")
    print(f"Saved report to: {REPORT_PATH}")
    print(f"Saved 12 figures to: {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
