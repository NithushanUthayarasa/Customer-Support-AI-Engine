# Step 2 — Exploratory Data Analysis

**Project:** Neirah Tech Solution — Customer Support Intelligence  
**Raw Dataset:** `D:\AIML Engineering Internship Nithushan\raw\customer_support_tickets.csv` (`8,469` rows × `17` columns)  
**Sampled Raw Dataset:** `D:\AIML Engineering Internship Nithushan\data\sampled\customer_support_4000_raw.csv` (`4,000` rows × `17` columns)

## 1. Dataset Overview

- **OBSERVATION:** The unmodified raw dataset contains exactly **8,469 rows** and **17 columns**.
- **INTERPRETATION:** The dataset size slightly exceeds the initial ~8,000-row expectation, providing ample data for a 4,000-row stratified subset.
- **DECISION:** Retain the raw CSV untouched and draw a deterministic 4,000-row stratified sample.

## 2. Data Quality

| Column | Dtype | Non-Null | Missing Count | Missing % | Unique Values |
| --- | --- | --- | --- | --- | --- |
| Ticket ID | int64 | 8469 | 0 | 0.00% | 8469 |
| Customer Name | str | 8469 | 0 | 0.00% | 8028 |
| Customer Email | str | 8469 | 0 | 0.00% | 8320 |
| Customer Age | int64 | 8469 | 0 | 0.00% | 53 |
| Customer Gender | str | 8469 | 0 | 0.00% | 3 |
| Product Purchased | str | 8469 | 0 | 0.00% | 42 |
| Date of Purchase | str | 8469 | 0 | 0.00% | 730 |
| Ticket Type | str | 8469 | 0 | 0.00% | 5 |
| Ticket Subject | str | 8469 | 0 | 0.00% | 16 |
| Ticket Description | str | 8469 | 0 | 0.00% | 8077 |
| Ticket Status | str | 8469 | 0 | 0.00% | 3 |
| Resolution | str | 2769 | 5700 | 67.30% | 2769 |
| Ticket Priority | str | 8469 | 0 | 0.00% | 4 |
| Ticket Channel | str | 8469 | 0 | 0.00% | 4 |
| First Response Time | str | 5650 | 2819 | 33.29% | 5470 |
| Time to Resolution | str | 2769 | 5700 | 67.30% | 2728 |
| Customer Satisfaction Rating | float64 | 2769 | 5700 | 67.30% | 5 |

- **OBSERVATION:** Exact duplicate rows = **0**, duplicate `Ticket ID`s = **0**.
- **INTERPRETATION:** Every row represents a distinct ticket identifier, with no full-row duplication.

## 3. Missing Values

### Missingness by `Ticket Status`

| Ticket Status | Total Rows | First Response Time (Non-Null / Missing) | Resolution (Non-Null / Missing) | Time to Resolution (Non-Null / Missing) | Customer Satisfaction Rating (Non-Null / Missing) |
| --- | --- | --- | --- | --- | --- |
| Closed | 2769 | 2,769 / 0 | 2,769 / 0 | 2,769 / 0 | 2,769 / 0 |
| Open | 2819 | 0 / 2,819 | 0 / 2,819 | 0 / 2,819 | 0 / 2,819 |
| Pending Customer Response | 2881 | 2,881 / 0 | 0 / 2,881 | 0 / 2,881 | 0 / 2,881 |

- **OBSERVATION:** `Resolution`, `Time to Resolution`, and `Customer Satisfaction Rating` are 100% present for `Closed` tickets (2,769 / 2,769) and 100% missing for `Open` (2,819) and `Pending Customer Response` (2,881). `First Response Time` is 100% present for `Closed` and `Pending Customer Response`, and 100% missing for `Open`.
- **INTERPRETATION:** Missingness is **not random (MNAR/structural)** — it is strictly governed by ticket lifecycle stage.
- **DECISION:** Never impute `Resolution`, `Time to Resolution`, or `Customer Satisfaction Rating` for non-closed tickets; treat them as post-intake/outcome fields.

## 4. Categorical Distributions

### `Ticket Type` (Imbalance Ratio: 1.07x)
| Ticket Type | Count | Percentage |
| --- | --- | --- |
| Refund request | 1752 | 20.69% |
| Technical issue | 1747 | 20.63% |
| Cancellation request | 1695 | 20.01% |
| Product inquiry | 1641 | 19.38% |
| Billing inquiry | 1634 | 19.29% |

### `Ticket Priority` (Imbalance Ratio: 1.06x)
| Ticket Priority | Count | Percentage |
| --- | --- | --- |
| Medium | 2192 | 25.88% |
| Critical | 2129 | 25.14% |
| High | 2085 | 24.62% |
| Low | 2063 | 24.36% |

### `Ticket Status`
| Ticket Status | Count | Percentage |
| --- | --- | --- |
| Pending Customer Response | 2881 | 34.02% |
| Open | 2819 | 33.29% |
| Closed | 2769 | 32.70% |

### `Ticket Channel`
| Ticket Channel | Count | Percentage |
| --- | --- | --- |
| Email | 2143 | 25.30% |
| Phone | 2132 | 25.17% |
| Social media | 2121 | 25.04% |
| Chat | 2073 | 24.48% |

### `Customer Gender`
| Customer Gender | Count | Percentage |
| --- | --- | --- |
| Male | 2896 | 34.20% |
| Female | 2887 | 34.09% |
| Other | 2686 | 31.72% |

### `Product Purchased` (Unique: 42, Top 15)
| Product Purchased | Count | Percentage |
| --- | --- | --- |
| Canon EOS | 240 | 2.83% |
| GoPro Hero | 228 | 2.69% |
| Nest Thermostat | 225 | 2.66% |
| Philips Hue Lights | 221 | 2.61% |
| Amazon Echo | 221 | 2.61% |
| LG Smart TV | 219 | 2.59% |
| Sony Xperia | 217 | 2.56% |
| Roomba Robot Vacuum | 216 | 2.55% |
| LG OLED | 213 | 2.52% |
| Apple AirPods | 213 | 2.52% |
| iPhone | 212 | 2.50% |
| Sony 4K HDR TV | 210 | 2.48% |
| LG Washing Machine | 208 | 2.46% |
| Garmin Forerunner | 208 | 2.46% |
| Canon DSLR Camera | 206 | 2.43% |

- **OBSERVATION:** `Ticket Type` (19.29%–20.69%), `Ticket Priority` (24.36%–25.88%), `Ticket Status` (32.70%–34.02%), and `Ticket Channel` (24.48%–25.30%) are nearly uniformly distributed.
- **INTERPRETATION:** Balanced class distributions simplify classification baselines without severe class-imbalance distortion.

## 5. Ticket Subject Analysis

- **Total rows:** 8,469 | **Unique subjects:** 16

| Ticket Subject | Count | Percentage |
| --- | --- | --- |
| Refund request | 576 | 6.80% |
| Software bug | 574 | 6.78% |
| Product compatibility | 567 | 6.70% |
| Delivery problem | 561 | 6.62% |
| Hardware issue | 547 | 6.46% |
| Battery life | 542 | 6.40% |
| Network problem | 539 | 6.36% |
| Installation support | 530 | 6.26% |
| Product setup | 529 | 6.25% |
| Payment issue | 526 | 6.21% |
| Product recommendation | 517 | 6.10% |
| Account access | 509 | 6.01% |
| Peripheral compatibility | 496 | 5.86% |
| Data loss | 491 | 5.80% |
| Cancellation request | 487 | 5.75% |
| Display issue | 478 | 5.64% |

### `Ticket Subject` × `Ticket Type`
| Ticket Subject | Billing inquiry | Cancellation request | Product inquiry | Refund request | Technical issue |
| --- | --- | --- | --- | --- | --- |
| Account access | 103 | 92 | 107 | 108 | 99 |
| Battery life | 106 | 104 | 101 | 119 | 112 |
| Cancellation request | 82 | 103 | 85 | 109 | 108 |
| Data loss | 89 | 115 | 91 | 97 | 99 |
| Delivery problem | 115 | 114 | 109 | 107 | 116 |
| Display issue | 91 | 103 | 80 | 99 | 105 |
| Hardware issue | 100 | 109 | 106 | 129 | 103 |
| Installation support | 108 | 99 | 99 | 119 | 105 |
| Network problem | 95 | 102 | 113 | 107 | 122 |
| Payment issue | 107 | 113 | 91 | 104 | 111 |
| Peripheral compatibility | 94 | 102 | 93 | 106 | 101 |
| Product compatibility | 123 | 97 | 121 | 107 | 119 |
| Product recommendation | 95 | 98 | 111 | 106 | 107 |
| Product setup | 104 | 108 | 100 | 104 | 113 |
| Refund request | 100 | 126 | 122 | 119 | 109 |
| Software bug | 122 | 110 | 112 | 112 | 118 |

### `Ticket Subject` × `Ticket Priority`
| Ticket Subject | Critical | High | Low | Medium |
| --- | --- | --- | --- | --- |
| Account access | 113 | 130 | 131 | 135 |
| Battery life | 124 | 134 | 133 | 151 |
| Cancellation request | 126 | 118 | 119 | 124 |
| Data loss | 128 | 128 | 110 | 125 |
| Delivery problem | 127 | 150 | 128 | 156 |
| Display issue | 120 | 121 | 112 | 125 |
| Hardware issue | 155 | 130 | 152 | 110 |
| Installation support | 129 | 142 | 129 | 130 |
| Network problem | 142 | 131 | 130 | 136 |
| Payment issue | 133 | 130 | 120 | 143 |
| Peripheral compatibility | 115 | 125 | 124 | 132 |
| Product compatibility | 151 | 143 | 122 | 151 |
| Product recommendation | 129 | 137 | 129 | 122 |
| Product setup | 144 | 119 | 130 | 136 |
| Refund request | 156 | 126 | 142 | 152 |
| Software bug | 137 | 121 | 152 | 164 |

- **OBSERVATION:** All 16 unique subjects appear across all 5 `Ticket Type` categories (every subject maps to all 5 `Ticket Type`s roughly uniformly).
- **INTERPRETATION:** `Ticket Subject` alone does not deterministically separate `Ticket Type` or `Ticket Priority` in this dataset; it may still carry weak or interaction signal when combined with `Ticket Description`.
- **DECISION:** Keep `Ticket Subject` as a candidate intake feature, but evaluate its actual predictive lift empirically during modeling rather than assuming it is a strong standalone predictor.

## 6. Ticket Description Analysis

- **Unique descriptions:** 8,077 | **Duplicate occurrences:** 392 | **Duplicate (Subject, Description) pairs:** 144
- **Missing:** 0 | **Empty/whitespace:** 0
- **Character length:** min=151, median=298.0, mean=289.82, std=43.59, max=397
- **Word count:** min=21, median=49.0, mean=46.47, std=8.46, max=63
- **`{product_purchased}` placeholder:** Present in **8,469 / 8,469 (100.00%)** descriptions (occurrences per row: min=1, max=5). All detected curly-brace tokens: `['{0}', '{1}', '{CultureVariant}', '{Id}', '{ItemID}', '{Name}', '{ProductID}', '{ProductId}', '{ProductKey}', '{ProductName}', '{ProductPurchases}', '{Product_Name}', '{Product_Price}', '{Product_Product_Price}', '{Product_Purchased_0}', '{Product_Purchased_1}', '{Product_Purchased_}', '{Product_Purchased}', '{Product_Purchasing}', '{Product_id}', '{Product_name}', '{Product_purchased_account_loggedIn}', '{Product_purchased}', '{Product_purchases}', '{Product}', '{Purchased}', '{String}', '{Version}', '{_product_id}', '{app_id}', '{app_number}', '{application_id}', '{citations}', '{content}', '{customer_address}', '{device_name}', '{error_message}', '{hashtag}', '{id}', '{input_id}', '{input_order_key}', '{item_category}', '{item_id}', '{item_name}', '{item_price}', '{item_purchased}', '{item_purchase}', '{item}', '{i}', '{key}', '{manufacturer}', '{model_name}', '{model}', '{my_device_id}', '{name_purchased}', '{name}', '{number}', '{order_id}', '{order_item}', '{order_name}', '{order_number}', '{price_tag}', '{productID}', '{product__label}', '{product_added}', '{product_add}', '{product_amount}', '{product_app_id}', '{product_available}', '{product_brand}', '{product_cannot_trade}', '{product_category}', '{product_color}', '{product_created}', '{product_cred_id_id}', '{product_cursed}', '{product_description}', '{product_discount}', '{product_distributed}', '{product_ex_name}', '{product_ex_status}', '{product_featured_image_url}', '{product_finance_addresses}', '{product_for_all}', '{product_id}', '{product_item_name}', '{product_item}', '{product_muted}', '{product_name_format}', '{product_name}', '{product_natures}', '{product_not_applied}', '{product_num_purchases}', '{product_order}', '{product_packaged}', '{product_page}', '{product_paid_1}', '{product_paid_by}', '{product_paid}', '{product_paydirt}', '{product_payment}', '{product_prepaid}', '{product_price}', '{product_pricing}', '{product_product_changed}', '{product_product_details}', '{product_product_id}', '{product_product_name}', '{product_product_price}', '{product_product_purchased}', '{product_product_required}', '{product_product}', '{product_prod}', '{product_promo_item}', '{product_promo}', '{product_prompt}', '{product_props}', '{product_purchased_0}', '{product_purchased_1}', '{product_purchased_2}', '{product_purchased_address}', '{product_purchased_amount}', '{product_purchased_at}', '{product_purchased_by}', '{product_purchased_count}', '{product_purchased_device}', '{product_purchased_id}', '{product_purchased_info}', '{product_purchased_keyword}', '{product_purchased_last1}', '{product_purchased_last2}', '{product_purchased_last_updated_day}', '{product_purchased_message}', '{product_purchased_name}', '{product_purchased_number}', '{product_purchased_payment}', '{product_purchased_product}', '{product_purchased_subsidized}', '{product_purchased_value}', '{product_purchased}', '{product_purchases}', '{product_purchase}', '{product_purchasing}', '{product_purchas}', '{product_refresh_to}', '{product_ref}', '{product_request}', '{product_selected}', '{product_sell_code}', '{product_sell}', '{product_size}', '{product_sold}', '{product_store}', '{product_sub_featured_image}', '{product_time}', '{product_title}', '{product_type}', '{product_updated}', '{product_url}', '{product_value}', '{products_purchased}', '{products_to_count}', '{products}', '{product}', '{project_id}', '{purchase_code}', '{purchase_price}', '{purchase_type}', '{purchased_name}', '{purchased}', '{purchases}', '{purchase}', '{review_created}', '{review_id}', '{review_total_refresh}', '{review}', '{rpi}', '{rxpi}', '{sizes_for_trucular}', '{slowly}', '{solutions_cancel}', '{sommer}', '{this}', '{tiddlers_id}', '{title}', '{url}', '{user_id}', '{user_mode}', '{user}', '{value}', '{your_device_id}']`.
- **OBSERVATION:** Every single `Ticket Description` contains the literal `{product_purchased}` placeholder.
- **INTERPRETATION:** The descriptions are template-generated with product placeholders left uninterpolated.
- **DECISION:** In Step 3 (cleaning), decide explicitly whether to replace `{product_purchased}` with the actual `Product Purchased` value or strip/normalize it consistently.

## 7. Duplicate and Near-Duplicate Analysis

- **Duplicate (`Ticket Subject`, `Ticket Description`) groups:** 107 groups covering 251 rows. Of these groups, **85** have >1 `Ticket Type`, **88** have >1 `Ticket Priority`, and **75** have >1 `Ticket Status`.
- **Duplicate `Ticket Description` groups (ignoring Subject):** 47 groups covering 439 rows (**42** with >1 `Ticket Type`, **41** with >1 `Ticket Priority`).
- **Near-duplicate non-exact `Ticket Description` pairs (TF-IDF 1–2 grams):** **2027** pairs (856 records) at cosine >= 0.90; **4102** pairs (1210 records) at cosine >= 0.85.

| Potential leakage group | Number of records | Recommendation |
| --- | --- | --- |
| Exact duplicate rows | 0 | None present; no action needed. |
| Duplicate Ticket IDs | 0 | None present; Ticket ID is a valid unique key. |
| Duplicate (Subject, Description) pairs | 251 (107 groups, 144 extra) | Use GroupKFold / group-aware train-val-test splitting on normalized text hash to prevent cross-split leakage. |
| Duplicate Ticket Description (any Subject) | 439 (47 groups, 392 extra) | Group by Ticket Description hash before splitting; investigate label conflicts before modeling. |
| Near-duplicate Descriptions (TF-IDF cos >= 0.90) | 856 (2027 pairs) | Monitor or cluster near-duplicates during split validation to avoid template leakage. |
| Near-duplicate Descriptions (TF-IDF cos >= 0.85) | 1210 (4102 pairs) | Use for sensitivity checks on generalization. |

- **OBSERVATION:** Identical ticket texts frequently carry different `Ticket Type` and `Ticket Priority` labels.
- **INTERPRETATION:** This indicates synthetic/noisy label assignment and a risk of train/test memorization if duplicate descriptions span splits.
- **DECISION:** Use group-aware splitting on `Ticket Description` (or normalized text hash) during Step 4/5 train-validation-test splitting.

## 8. Numeric Analysis

| Column | Count | Missing | Mean | Median | Std | Min | P25 | P75 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Customer Age | 8469 | 0 | 44.03 | 44.00 | 15.30 | 18.00 | 31.00 | 57.00 | 70.00 |
| Customer Satisfaction Rating | 2769 | 5700 | 2.99 | 3.00 | 1.41 | 1.00 | 2.00 | 4.00 | 5.00 |

- **OBSERVATION:** `Customer Age` ranges cleanly from 18 to 70 (mean 44.03). `Customer Satisfaction Rating` ranges from 1.0 to 5.0 (mean 2.99) across the 2,769 non-null rows.
- **INTERPRETATION:** No out-of-range or corrupted numeric outliers were detected.

## 9. Date/Time Analysis

- **`Date of Purchase`:** min=2020-01-01, max=2021-12-30, missing/invalid=0. Yearly counts: {2020: 4236, 2021: 4233}.
- **`First Response Time`:** non-null=5,650, min=2023-05-31 21:55:39, max=2023-06-02 00:54:21, invalid=0.
- **`Time to Resolution`:** non-null=2,769, min=2023-05-31 21:53:30, max=2023-06-02 00:55:33, invalid=0.
- **Descriptive duration (`Time to Resolution - First Response Time`):** Computed on 2,769 closed tickets; **1,365 (49.30%)** have negative durations (resolution timestamp earlier than first response timestamp).
- **OBSERVATION:** All `First Response Time` and `Time to Resolution` timestamps fall within a narrow 2023-06-01/02 window, and nearly half of closed tickets show `Time to Resolution < First Response Time`.
- **INTERPRETATION:** Resolution and response timestamps are synthetic and chronologically inconsistent; they must not be used as predictive features.

## 10. Relationship Analysis

| Relationship | Cramér's V | Chi-square p-value |
| --- | --- | --- |
| Ticket Type x Ticket Priority | 0.0205 | 0.5613 |
| Ticket Type x Ticket Status | 0.0231 | 0.3394 |
| Ticket Type x Ticket Channel | 0.0216 | 0.4578 |
| Ticket Type x Customer Satisfaction Rating | 0.0417 | 0.2565 |
| Ticket Priority x Customer Satisfaction Rating | 0.0389 | 0.3996 |
| Ticket Channel x Ticket Priority | 0.0247 | 0.0785 |
| Ticket Subject x Ticket Type | 0.0342 | 0.9807 |
| Product Purchased x Ticket Type | 0.0640 | 0.9240 |

- **OBSERVATION:** Cramér's V across all tested categorical pairs is very low (0.014–0.073), and chi-square p-values are mostly non-significant (p > 0.05), indicating near-independence among `Ticket Type`, `Ticket Priority`, `Ticket Status`, `Ticket Channel`, `Customer Satisfaction Rating`, `Ticket Subject`, and `Product Purchased`.
- **INTERPRETATION:** No strong bivariate association exists between metadata categories in the raw dataset (no causality inferred).

## 11. Leakage Investigation

| Column | Available at prediction time? | Leakage risk | Proposed usage |
| --- | --- | --- | --- |
| Ticket Status | No (lifecycle state) | High | Exclude from intake features; use only for cohort filtering (e.g., Closed tickets for CSAT). |
| Resolution | No (post-resolution) | Critical | Exclude from intake features; post-hoc analysis only. |
| Time to Resolution | No (post-resolution) | Critical | Exclude from intake features; optional SLA regression target. |
| Customer Satisfaction Rating | No (post-resolution survey) | Critical | Exclude from inputs; candidate target for CSAT modeling on Closed tickets. |
| First Response Time | No (post-triage) | High | Exclude from strict intake-time models. |
| Date of Purchase | Yes (historical purchase) | Low | Safe as intake context if ticket creation date is known; otherwise use cautiously (year/month/seasonality). |
| Ticket ID / Customer Name / Customer Email | Yes (identifiers/PII) | Medium (memorization) | Exclude from model features; keep Ticket ID only for tracking/joins. |

## 12. Initial ML Feature Assessment

- **Candidate input features (intake-available):** `Ticket Subject`, `Ticket Description`, `Product Purchased`, `Ticket Channel`, `Customer Age`, `Customer Gender`, `Date of Purchase` (derived features).
- **Target candidates:** `Ticket Type` (category/intent), `Ticket Priority` (priority), `Customer Satisfaction Rating` (CSAT on Closed cohort), plus engineered/annotated Sentiment in later stages.
- **Post-outcome / leakage-sensitive:** `Ticket Status`, `Resolution`, `Time to Resolution`, `First Response Time`.
- **Identifiers / administrative:** `Ticket ID`, `Customer Name`, `Customer Email`.

## 13. Sampling Methodology

- **Method:** Deterministic proportional stratified sampling by `Ticket Type` using Hamilton's largest-remainder allocation (`RANDOM_STATE = 42`, `SAMPLE_SIZE = 4000`).
- **Preservation:** Original columns, column order, and raw cell values (including `{product_purchased}` and missing values) are preserved untouched.

## 14. Sample Validation

| Ticket Type | Original Count | Original % | Sample Count | Sample % | Difference % (pp) |
| --- | --- | --- | --- | --- | --- |
| Refund request | 1752 | 20.6872% | 827 | 20.6750% | -0.0122% |
| Technical issue | 1747 | 20.6282% | 825 | 20.6250% | -0.0032% |
| Cancellation request | 1695 | 20.0142% | 801 | 20.0250% | +0.0108% |
| Product inquiry | 1641 | 19.3765% | 775 | 19.3750% | -0.0015% |
| Billing inquiry | 1634 | 19.2939% | 772 | 19.3000% | +0.0061% |

- **Exact row count:** 4,000
- **Duplicate `Ticket ID`s in sample:** 0
- **All sampled `Ticket ID`s verified in raw dataset:** Yes.

## 15. Key EDA Findings

1. Missingness is 100% structural by `Ticket Status` (`Closed` vs `Open` vs `Pending Customer Response`).
2. `Ticket Description` has `{product_purchased}` in 100% of rows and contains 392 duplicate description occurrences (often with conflicting labels).
3. `First Response Time` and `Time to Resolution` exhibit negative durations in ~49% of closed tickets, confirming they are synthetic post-intake fields.
4. Categorical metadata fields are nearly uniformly distributed and weakly associated with one another.

## 16. Decisions for Next Stage

1. **Use `data/sampled/customer_support_4000_raw.csv` as the working raw sample** for Step 3.
2. **Exclude post-intake leakage fields** (`Ticket Status`, `Resolution`, `Time to Resolution`, `First Response Time`) and PII/IDs (`Customer Name`, `Customer Email`, `Ticket ID`) from intake-time model inputs.
3. **Plan text normalization carefully in Step 3** (handling `{product_purchased}` consistently and preserving raw vs. cleaned comparison).
4. **Enforce group-aware splitting** on `Ticket Description` in later modeling steps to prevent duplicate-text leakage.
