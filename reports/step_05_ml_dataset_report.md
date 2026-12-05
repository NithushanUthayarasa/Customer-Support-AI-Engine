# Step 5 — ML Dataset Construction Report

## 1. Dataset Overview

- **Source dataset:** `D:\AIML Engineering Internship Nithushan\data\processed\customer_support_4000_annotated.csv` (4,000 rows × 42 columns)
- **Category dataset (`ml_category_dataset.csv`):** 2,424 rows × 10 columns (excluded `NEEDS_REVIEW`: 1,576)
- **Sentiment dataset (`ml_sentiment_dataset.csv`):** 1,310 rows × 10 columns (excluded `NEEDS_REVIEW`: 2,690)
- **Priority dataset (`ml_priority_dataset.csv`):** 3,957 rows × 10 columns (excluded `Priority_Conflict_Flag=True`: 43)

## 2. Category Dataset (`Ticket_Category`)

| Ticket_Category | Count | Percentage |
| --- | --- | --- |
| Billing | 1599 | 65.97% |
| Technical | 825 | 34.03% |

- **Note:** `NEEDS_REVIEW` records (1,576 rows from `Cancellation request` and `Product inquiry`) were excluded rather than silently mapped.

## 3. Sentiment Dataset (`Sentiment`)

> **Proxy Label Warning:** `Sentiment` labels in this dataset are derived from post-resolution `Customer Satisfaction Rating` (1–2 Negative, 3 Neutral, 4–5 Positive) and are **proxy labels**, not human-annotated intake linguistic sentiment.

| Sentiment | Count | Percentage |
| --- | --- | --- |
| Negative | 527 | 40.23% |
| Positive | 509 | 38.85% |
| Neutral | 274 | 20.92% |

- **Excluded `NEEDS_REVIEW` (missing CSAT):** 2,690 rows.

## 4. Priority Dataset (`Ticket_Priority`)

| Ticket_Priority | Count | Percentage |
| --- | --- | --- |
| Medium | 1025 | 25.90% |
| High | 990 | 25.02% |
| Low | 971 | 24.54% |
| Critical | 971 | 24.54% |

- **Excluded priority-conflicting text-group records:** 43 rows.

## 5. Text Construction

- **Format:** `Subject: <Ticket Subject>\nDescription: <Ticket Description Clean>`
- **Placeholder policy:** Uses `Ticket Description Clean` (template placeholders removed in Step 3) while preserving raw `Ticket Description` in earlier artifacts for traceability.

## 6. Leakage Prevention & PII Protection

- **Excluded post-outcome / leakage fields:** `Resolution`, `Time to Resolution`, `Customer Satisfaction Rating`, `First Response Time`, `Ticket Status`, `Date of Purchase`, and all annotation/review metadata.
- **Excluded PII:** `Customer Name` and `Customer Email` are confirmed absent from all three ML datasets.
- **Target isolation:** Each task dataset contains only its own target column.

## 7. Duplicate / Text Group Information

Duplicate `Text Group ID`s are intentionally retained (except priority-conflicting groups in the Priority dataset) so that **Step 6 (Group-Aware Splitting)** can prevent cross-split leakage:

- **Category dataset:** 2,424 unique Ticket IDs, 2,411 unique Text Group IDs, 11 multi-record text groups.
- **Sentiment dataset:** 1,310 unique Ticket IDs, 1,305 unique Text Group IDs, 5 multi-record text groups.
- **Priority dataset:** 3,957 unique Ticket IDs, 3,951 unique Text Group IDs, 6 multi-record text groups.

## 8. Next Step

- **Step 6 — Group-Aware Leakage-Safe Train/Validation/Test Splitting** (no splits or models created in Step 5).
