# Step 3 — Data Cleaning and Annotation Preparation

## 1. Input Dataset

- **OBSERVATION:** Loaded `D:\AIML Engineering Internship Nithushan\data\sampled\customer_support_4000_raw.csv` with **4,000 rows**, **17 columns**, and **0 duplicate `Ticket ID`s**.

## 2. Cleaning Principles

- **DECISION:** Conservative, non-destructive cleaning documented in [step_03_cleaning_policy.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/step_03_cleaning_policy.md).
- **RATIONALE:** Preserving all original columns ensures full auditability and avoids premature text distortion (no lowercasing, stopword removal, stemming, or lemmatization).

## 3. Text Cleaning

- **OBSERVATION:** `Ticket Description` raw char length mean=290.34 (min=151, max=397); `Ticket Description Clean` mean=254.76 (min=120, max=346).
- **DECISION:** Created `Ticket Subject Clean`, `Ticket Description Clean`, and `Ticket Text Clean` (`Subject + ' ' + Description`).

## 4. Placeholder Analysis

- **OBSERVATION:** `Ticket Subject` has **0** placeholders. `Ticket Description` has **6,950** template placeholder tokens (126 unique) across **4,000 / 4,000 (100.00%)** rows. After cleaning, **0** template tokens remain in `Ticket Description Clean`.

| Placeholder | Count | Percentage | Recommended treatment | Reason |
| --- | --- | --- | --- | --- |
| {product_purchased} | 6540 | 94.10% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {error_message} | 225 | 3.24% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {product_name} | 15 | 0.22% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {product_id} | 13 | 0.19% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {Product_purchased} | 9 | 0.13% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {Product} | 5 | 0.07% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {product} | 3 | 0.04% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {{product_price}} | 3 | 0.04% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {id} | 3 | 0.04% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {item} | 2 | 0.03% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {product_product_purchased} | 2 | 0.03% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |
| {product_purchased_value} | 2 | 0.03% of tokens | Remove from `Ticket Description Clean`; preserve in raw `Ticket Description` | Template artifact carrying no discriminative signal. |

## 5. Missing Value Handling

- **OBSERVATION:** `Resolution` (2,664), `Time to Resolution` (2,664), `Customer Satisfaction Rating` (2,664), and `First Response Time` (1,341) are structurally missing by `Ticket Status`.
- **DECISION:** Retain all missing values as `NaN`; do not impute.

## 6. Categorical Validation

| Column | Exact Unique | Normalized Unique | Whitespace Issues | Case Variants |
| --- | --- | --- | --- | --- |
| Ticket Type | 5 | 5 | 0 | 0 |
| Ticket Priority | 4 | 4 | 0 | 0 |
| Ticket Status | 3 | 3 | 0 | 0 |
| Ticket Channel | 4 | 4 | 0 | 0 |
| Customer Gender | 3 | 3 | 0 | 0 |
| Product Purchased | 42 | 42 | 0 | 0 |

- **OBSERVATION:** Zero leading/trailing whitespace issues and zero case variants across all 6 categorical columns.

## 7. Numeric Validation

- **OBSERVATION:** `Customer Age` min=18, max=70 (`OUT_OF_RANGE`=0). `Customer Satisfaction Rating` out-of-range (<1 or >5)=0.

## 8. Date Validation

- **OBSERVATION:** `Date of Purchase` parsed cleanly for all 4,000 rows (min=2020-01-01, max=2021-12-30, invalid=0, future=0).

## 9. Leakage-Sensitive Fields

| Column | Classification |
| --- | --- |
| Ticket Subject, Ticket Description, Product Purchased, Ticket Channel, Customer Age, Customer Gender, Date of Purchase | Candidate ML feature |
| Ticket Type, Ticket Priority | Target (or Target candidate) |
| Customer Satisfaction Rating | Target / Leakage-sensitive (post-outcome) |
| Ticket Status, Resolution, First Response Time, Time to Resolution | Leakage-sensitive (post-intake) |
| Ticket ID | Identifier |
| Customer Name, Customer Email | Administrative / PII (exclude) |

## 10. Duplicate/Text Group Handling

- **OBSERVATION:** 3,971 unique `Text Group ID`s; **26** multi-record groups; **23** groups have conflicting `Ticket Type` and/or `Ticket Priority` (`Ticket Type` conflicts=18, `Ticket Priority` conflicts=20).

| Text Group ID | Number of Records | Ticket Type Values | Priority Values | Conflict Flag |
| --- | --- | --- | --- | --- |
| TG_9959753703 | 4 | Billing inquiry, Refund request, Technical issue | Critical, High, Low, Medium | CONFLICT |
| TG_d4c4a75364 | 3 | Billing inquiry, Product inquiry, Refund request | Critical, Low | CONFLICT |
| TG_014109faf3 | 2 | Cancellation request, Product inquiry | High, Medium | CONFLICT |
| TG_0994d15881 | 2 | Refund request | Low, Medium | CONFLICT |
| TG_1047687a31 | 2 | Billing inquiry, Technical issue | High | CONFLICT |
| TG_11eda41d48 | 2 | Cancellation request | Low, Medium | CONFLICT |
| TG_14f50821dd | 2 | Billing inquiry, Refund request | Low, Medium | CONFLICT |
| TG_50226e8993 | 2 | Billing inquiry, Product inquiry | High, Low | CONFLICT |
| TG_524043fea1 | 2 | Billing inquiry, Cancellation request | Critical, High | CONFLICT |
| TG_59a707a086 | 2 | Product inquiry, Technical issue | High, Low | CONFLICT |
| TG_5bbc438b21 | 2 | Cancellation request | Critical, Low | CONFLICT |
| TG_5c62d9686c | 2 | Billing inquiry | Low | CONSISTENT |
| TG_632847f1ea | 2 | Cancellation request, Technical issue | Medium | CONFLICT |
| TG_865af3de8f | 2 | Cancellation request, Refund request | High, Medium | CONFLICT |
| TG_8aea77a582 | 2 | Cancellation request, Refund request | Low, Medium | CONFLICT |

## 11. Clean Dataset

- **DECISION:** Saved `D:\AIML Engineering Internship Nithushan\data\processed\customer_support_4000_clean_base.csv` with **4,000 rows** and **27 columns** (0 rows excluded).

## 12. Annotation Queue

- **DECISION:** Saved `D:\AIML Engineering Internship Nithushan\data\processed\customer_support_annotation_queue.csv` with **4,000 rows** (`Annotation Status = NEEDS_REVIEW`).

## 13. Ticket Type → Category Mapping Analysis

- See [ticket_type_to_category_mapping.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/ticket_type_to_category_mapping.md).

## 14. Sentiment Annotation Policy

- See [sentiment_annotation_policy.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/sentiment_annotation_policy.md).

## 15. Priority Label Quality

- See [priority_label_quality.md](file:///D:/AIML%20Engineering%20Internship%20Nithushan/reports/priority_label_quality.md).

## 16. Data Quality Decisions

- Retained all 4,000 records; added `Text Quality Flag`, `Age Quality Flag`, `Date Quality Flag`, `Placeholder Flag`, and `Duplicate Text Group Flag`.

## 17. Limitations

- **LIMITATION:** Removing `{product_purchased}` from `Ticket Description Clean` leaves minor template phrasing artifacts; `Customer Satisfaction Rating` is missing for 67% of rows and does not equal linguistic sentiment; duplicate text groups contain conflicting original labels.

## 18. Next Step

- **Step 4 — Annotation / Label Construction** (do not proceed until Step 3 is reviewed).
