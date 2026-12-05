# Customer-Support-AI-Engine

**Neirah Tech Solution — Customer Support Intelligence**

An end-to-end machine-learning engineering project for customer-support ticket intelligence, built sequentially with reproducible pipelines and stage-by-stage validation.

## Current Project Stage

> **Status:** Currently in the **Dataset Profiling / EDA Stage** (`Step 1 — Raw Dataset Discovery & Baseline Profiling` complete).  
> No sampling, data cleaning, feature engineering, or model training has been performed yet.

### Completed Milestones

- **Step 1 — Raw Dataset Discovery & Baseline Profiling**
  - Discovered and profiled the local raw dataset (`8,469` rows × `17` columns) without modifying any raw files.
  - Audited schema, data types, missingness patterns, categorical distributions, raw text statistics, duplicate patterns, and potential target-leakage fields.
  - Script: `src/data/01_profile_raw_dataset.py`
  - Report: `reports/step_01_raw_dataset_profile.md`

### Upcoming Milestones

- **Step 2 — Raw Dataset Statistics + EDA + Sampling Strategy** *(Next)*

## Repository Structure

```text
.
├── raw/                                  # Local raw datasets (gitignored; never committed)
├── reports/
│   └── step_01_raw_dataset_profile.md    # Step 1 baseline profiling report
├── src/
│   └── data/
│       └── 01_profile_raw_dataset.py     # Reproducible Step 1 profiling script
├── .gitignore
├── README.md
└── requirements.txt
```

## Reproducing Step 1

1. Place the raw customer-support CSV file inside `raw/` (excluded from version control for data privacy).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Step 1 profiling script:
   ```bash
   python src/data/01_profile_raw_dataset.py
   ```
