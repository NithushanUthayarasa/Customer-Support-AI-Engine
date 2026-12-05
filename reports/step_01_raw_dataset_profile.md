# Step 1 — Raw Dataset Discovery & Baseline Profile

**Project:** Neirah Tech Solution — Customer Support Intelligence  
**Source Directory:** `D:\AIML Engineering Internship Nithushan\raw`  
**Selected Dataset:** `customer_support_tickets.csv`

## 1. Dataset File Information

- **Number of CSV files found in `raw/`:** 1
- **File:** `customer_support_tickets.csv` — **Size:** 3.76 MB (3,945,533 bytes)
- **Selected main customer-support dataset:** `customer_support_tickets.csv`

## 2. Exact Dataset Shape & Preview

- **Exact Row Count:** 8,469 (`8469`)
- **Exact Column Count:** 17
- **Memory Usage (deep):** 4.65 MB (4,880,222 bytes)

### First 5 Rows

| Ticket ID | Customer Name | Customer Email | Customer Age | Customer Gender | Product Purchased | Date of Purchase | Ticket Type | Ticket Subject | Ticket Description | Ticket Status | Resolution | Ticket Priority | Ticket Channel | First Response Time | Time to Resolution | Customer Satisfaction Rating |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Marisa Obrien | carrollallison@example.com | 32 | Other | GoPro Hero | 2021-03-22 | Technical issue | Product setup | I'm having an issue with the {product_purchased}. Please assist.  Your billing zip code is: 71701.  We appreciate tha... | Pending Customer Response | NaN | Critical | Social media | 2023-06-01 12:15:36 | NaN | NaN |
| 2 | Jessica Rios | clarkeashley@example.com | 42 | Female | LG Smart TV | 2021-05-22 | Technical issue | Peripheral compatibility | I'm having an issue with the {product_purchased}. Please assist.  If you need to change an existing product.  I'm hav... | Pending Customer Response | NaN | Critical | Chat | 2023-06-01 16:45:38 | NaN | NaN |
| 3 | Christopher Robbins | gonzalestracy@example.com | 48 | Other | Dell XPS | 2020-07-14 | Technical issue | Network problem | I'm facing a problem with my {product_purchased}. The {product_purchased} is not turning on. It was working fine unti... | Closed | Case maybe show recently my computer follow. | Low | Social media | 2023-06-01 11:14:38 | 2023-06-01 18:05:38 | 3.0 |
| 4 | Christina Dillon | bradleyolson@example.org | 27 | Female | Microsoft Office | 2020-11-13 | Billing inquiry | Account access | I'm having an issue with the {product_purchased}. Please assist.  If you have a problem you're interested in and I'd ... | Closed | Try capital clearly never color toward story. | Low | Social media | 2023-06-01 07:29:40 | 2023-06-01 01:57:40 | 3.0 |
| 5 | Alexander Carroll | bradleymark@example.com | 67 | Female | Autodesk AutoCAD | 2020-02-04 | Billing inquiry | Data loss | I'm having an issue with the {product_purchased}. Please assist.   Note: The seller is not responsible for any damage... | Closed | West decision evidence bit. | Low | Email | 2023-06-01 00:12:42 | 2023-06-01 19:53:42 | 1.0 |

### Last 5 Rows

| Ticket ID | Customer Name | Customer Email | Customer Age | Customer Gender | Product Purchased | Date of Purchase | Ticket Type | Ticket Subject | Ticket Description | Ticket Status | Resolution | Ticket Priority | Ticket Channel | First Response Time | Time to Resolution | Customer Satisfaction Rating |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8465 | David Todd | adam28@example.net | 22 | Female | LG OLED | 2021-12-08 | Product inquiry | Installation support | My {product_purchased} is making strange noises and not functioning properly. I suspect there might be a hardware iss... | Open | NaN | Low | Phone | NaN | NaN | NaN |
| 8466 | Lori Davis | russell68@example.com | 27 | Female | Bose SoundLink Speaker | 2020-02-22 | Technical issue | Refund request | I'm having an issue with the {product_purchased}. Please assist.   Sell for 30-35% (I also bought a 2.5mm and I'm get... | Open | NaN | Critical | Email | NaN | NaN | NaN |
| 8467 | Michelle Kelley | ashley83@example.org | 57 | Female | GoPro Action Camera | 2021-08-17 | Technical issue | Account access | I'm having an issue with the {product_purchased}. Please assist. You are using a different browser than the one I'm u... | Closed | Eight account century nature kitchen. | High | Social media | 2023-06-01 09:44:22 | 2023-06-01 04:31:22 | 3.0 |
| 8468 | Steven Rodriguez | fpowell@example.org | 54 | Male | PlayStation | 2021-10-16 | Product inquiry | Payment issue | I'm having an issue with the {product_purchased}. Please assist. I don't think a product is in the same category as a... | Closed | We seat culture plan. | Medium | Email | 2023-06-01 18:28:24 | 2023-06-01 05:32:24 | 3.0 |
| 8469 | Steven Davis MD | lori20@example.net | 53 | Other | Philips Hue Lights | 2020-06-01 | Billing inquiry | Hardware issue | There seems to be a hardware problem with my {product_purchased}. The screen is flickering, and I'm unable to use it.... | Open | NaN | High | Phone | NaN | NaN | NaN |

## 3. Column Inventory, Data Types & Missing-Value Analysis

| # | Column | Dtype | Non-Null Count | Missing Count | Missing % | Unique Values |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Ticket ID | int64 | 8469 | 0 | 0.00% | 8469 |
| 2 | Customer Name | str | 8469 | 0 | 0.00% | 8028 |
| 3 | Customer Email | str | 8469 | 0 | 0.00% | 8320 |
| 4 | Customer Age | int64 | 8469 | 0 | 0.00% | 53 |
| 5 | Customer Gender | str | 8469 | 0 | 0.00% | 3 |
| 6 | Product Purchased | str | 8469 | 0 | 0.00% | 42 |
| 7 | Date of Purchase | str | 8469 | 0 | 0.00% | 730 |
| 8 | Ticket Type | str | 8469 | 0 | 0.00% | 5 |
| 9 | Ticket Subject | str | 8469 | 0 | 0.00% | 16 |
| 10 | Ticket Description | str | 8469 | 0 | 0.00% | 8077 |
| 11 | Ticket Status | str | 8469 | 0 | 0.00% | 3 |
| 12 | Resolution | str | 2769 | 5700 | 67.30% | 2769 |
| 13 | Ticket Priority | str | 8469 | 0 | 0.00% | 4 |
| 14 | Ticket Channel | str | 8469 | 0 | 0.00% | 4 |
| 15 | First Response Time | str | 5650 | 2819 | 33.29% | 5470 |
| 16 | Time to Resolution | str | 2769 | 5700 | 67.30% | 2728 |
| 17 | Customer Satisfaction Rating | float64 | 2769 | 5700 | 67.30% | 5 |

## 4. Important Customer-Support Fields

Only columns actually present in the dataset are listed below:

- **Ticket ID / Identifier:** `Ticket ID`
- **Customer-Related Fields:** `Customer Name`, `Customer Email`, `Customer Age`, `Customer Gender`
- **Product / Purchase Fields:** `Product Purchased`, `Date of Purchase`
- **Ticket Type:** `Ticket Type`
- **Ticket Subject:** `Ticket Subject`
- **Ticket Description:** `Ticket Description`
- **Ticket Priority:** `Ticket Priority`
- **Ticket Status:** `Ticket Status`
- **Ticket Channel:** `Ticket Channel`
- **Customer Satisfaction Rating:** `Customer Satisfaction Rating`
- **Resolution:** `Resolution`
- **Response / Resolution Timing:** `First Response Time`, `Time to Resolution`
- **Date / Time Fields:** `Date of Purchase`, `First Response Time`, `Time to Resolution`

## 5. Missing-Value Analysis Summary

4 of 17 columns contain missing values:

| Column | Dtype | Missing Count | Missing % |
| --- | --- | --- | --- |
| Resolution | str | 5700 | 67.30% |
| First Response Time | str | 2819 | 33.29% |
| Time to Resolution | str | 5700 | 67.30% |
| Customer Satisfaction Rating | float64 | 5700 | 67.30% |

### Non-Null Counts by `Ticket Status`

| Ticket Status | Resolution | Time to Resolution | Customer Satisfaction Rating | First Response Time |
| --- | --- | --- | --- | --- |
| Closed | 2769 | 2769 | 2769 | 2769 |
| Open | 0 | 0 | 0 | 0 |
| Pending Customer Response | 0 | 0 | 0 | 2881 |

## 6. Unique-Value Analysis

| Column | Dtype | Unique Values |
| --- | --- | --- |
| Ticket ID | int64 | 8469 |
| Customer Name | str | 8028 |
| Customer Email | str | 8320 |
| Customer Age | int64 | 53 |
| Customer Gender | str | 3 |
| Product Purchased | str | 42 |
| Date of Purchase | str | 730 |
| Ticket Type | str | 5 |
| Ticket Subject | str | 16 |
| Ticket Description | str | 8077 |
| Ticket Status | str | 3 |
| Resolution | str | 2769 |
| Ticket Priority | str | 4 |
| Ticket Channel | str | 4 |
| First Response Time | str | 5470 |
| Time to Resolution | str | 2728 |
| Customer Satisfaction Rating | float64 | 5 |

## 7. Important Categorical Distributions

### `Ticket Type` (Unique non-null values: 5)

| Value | Count | Percentage |
| --- | --- | --- |
| Refund request | 1752 | 20.69% |
| Technical issue | 1747 | 20.63% |
| Cancellation request | 1695 | 20.01% |
| Product inquiry | 1641 | 19.38% |
| Billing inquiry | 1634 | 19.29% |

### `Ticket Priority` (Unique non-null values: 4)

| Value | Count | Percentage |
| --- | --- | --- |
| Medium | 2192 | 25.88% |
| Critical | 2129 | 25.14% |
| High | 2085 | 24.62% |
| Low | 2063 | 24.36% |

### `Ticket Status` (Unique non-null values: 3)

| Value | Count | Percentage |
| --- | --- | --- |
| Pending Customer Response | 2881 | 34.02% |
| Open | 2819 | 33.29% |
| Closed | 2769 | 32.70% |

### `Ticket Channel` (Unique non-null values: 4)

| Value | Count | Percentage |
| --- | --- | --- |
| Email | 2143 | 25.30% |
| Phone | 2132 | 25.17% |
| Social media | 2121 | 25.04% |
| Chat | 2073 | 24.48% |

### `Customer Gender` (Unique non-null values: 3)

| Value | Count | Percentage |
| --- | --- | --- |
| Male | 2896 | 34.20% |
| Female | 2887 | 34.09% |
| Other | 2686 | 31.72% |

### `Customer Satisfaction Rating` (Unique non-null values: 5)

| Value | Count | Percentage |
| --- | --- | --- |
| NaN (Missing) | 5700 | 67.30% |
| 3.0 | 580 | 6.85% |
| 1.0 | 553 | 6.53% |
| 2.0 | 549 | 6.48% |
| 5.0 | 544 | 6.42% |
| 4.0 | 543 | 6.41% |

### `Product Purchased` (Unique non-null values: 42, showing top 15)

| Value | Count | Percentage |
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

### `Ticket Subject` (Unique non-null values: 16, showing top 15)

| Value | Count | Percentage |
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

## 8. Text-Field Statistics (Raw, Uncleaned)

### `Ticket Subject`

- **Non-null count:** 8,469
- **Missing count:** 0
- **Empty string count (`""`):** 0
- **Whitespace-only count:** 0
- **Average character length:** 15.72
- **Minimum character length:** 9
- **Median character length:** 14.0
- **Maximum character length:** 24

**Raw examples:**

1. `Product setup`
2. `Peripheral compatibility`
3. `Network problem`

### `Ticket Description`

- **Non-null count:** 8,469
- **Missing count:** 0
- **Empty string count (`""`):** 0
- **Whitespace-only count:** 0
- **Average character length:** 289.82
- **Minimum character length:** 151
- **Median character length:** 298.0
- **Maximum character length:** 397

**Raw examples:**

1. `I'm having an issue with the {product_purchased}. Please assist.  Your billing zip code is: 71701.  We appreciate that you have requested a website address.  Please double check your email address. I've tried troubles...`
2. `I'm having an issue with the {product_purchased}. Please assist.  If you need to change an existing product.  I'm having an issue with the {product_purchased}. Please assist.  If The issue I'm facing is intermittent. ...`
3. `I'm facing a problem with my {product_purchased}. The {product_purchased} is not turning on. It was working fine until yesterday, but now it doesn't respond.  1.8.3 I really I'm using the original charger that came wi...`

### `Resolution`

- **Non-null count:** 2,769
- **Missing count:** 5,700
- **Empty string count (`""`):** 0
- **Whitespace-only count:** 0
- **Average character length:** 35.80
- **Minimum character length:** 11
- **Median character length:** 35.0
- **Maximum character length:** 69

**Raw examples:**

1. `Case maybe show recently my computer follow.`
2. `Try capital clearly never color toward story.`
3. `West decision evidence bit.`

## 9. Duplicate Analysis

- **Exact duplicate rows:** 0
- **Duplicate `Ticket ID` values:** 0
- **Duplicate `Ticket Subject` values (extra occurrences beyond unique subjects):** 8,453
- **Duplicate `Ticket Description` values (extra occurrences beyond unique descriptions):** 392
- **Duplicate (`Ticket Subject`, `Ticket Description`) combinations:** 144

## 10. Potential Leakage Fields

| Column | Why it may be leakage | Possible safe usage |
| --- | --- | --- |
| Resolution | Text written after or at ticket resolution; directly encodes outcome and is only populated for closed/resolved tickets. | Exclude from intake-time predictive features; usable only as post-hoc analysis or target/outcome metadata. |
| Time to Resolution | Recorded when a ticket is resolved; unavailable at ticket creation/triage time and directly reveals resolution. | Exclude from intake-time features; usable as a regression/SLA target or post-resolution analytics. |
| Customer Satisfaction Rating | Post-resolution survey score collected after the support interaction finishes; missing for non-closed tickets. | Exclude from predictive inputs; use as a supervised target if predicting CSAT (on closed tickets). |
| First Response Time | Timestamp created after agent triage/first response; not available at initial ticket submission. | Exclude for strict submission-time models; only safe for post-first-response escalation/SLA models. |
| Ticket Status | Reflects lifecycle state (e.g., Closed, Pending, Open) updated after intake; strongly correlated with resolution and ... | Exclude from intake-time classification/priority models; use only for cohort filtering (e.g., closed tickets for CSAT). |

## 11. Initial Data-Quality Observations

- `Customer Age`: min=18, max=70, mean=44.03
- `Customer Satisfaction Rating`: non-null=2,769, min=1.0, max=5.0, mean=2.99
- **Template placeholders in `Ticket Description`:** 8,469 rows contain curly-brace placeholders (e.g., `{product_purchased}`).
- **Missingness pattern:** Missing values occur in post-intake lifecycle columns (`First Response Time`, `Time to Resolution`, `Resolution`, `Customer Satisfaction Rating`), which aligns with `Ticket Status`.
- **Repeated text / low subject cardinality:** `Ticket Subject` has only 16 unique values across 8,469 rows, and `Ticket Description` has 392 duplicate occurrences, indicating templated/synthetic text patterns that must be checked for train/val/test leakage.
- **Identifier & PII columns:** `Ticket ID`, `Customer Name`, and `Customer Email` are identifiers/PII and should not be used as predictive features.
- **Date/time stored as strings:** `Date of Purchase`, `First Response Time`, and `Time to Resolution` are currently loaded as string (`str`) columns and will need datetime parsing and consistency validation in Step 2.

## 12. Conclusion

- **What is the exact raw dataset size?** 8,469 rows (`8469`) and 17 columns (`3.76 MB (3,945,533 bytes)`).
- **What columns are available?** `Ticket ID`, `Customer Name`, `Customer Email`, `Customer Age`, `Customer Gender`, `Product Purchased`, `Date of Purchase`, `Ticket Type`, `Ticket Subject`, `Ticket Description`, `Ticket Status`, `Resolution`, `Ticket Priority`, `Ticket Channel`, `First Response Time`, `Time to Resolution`, `Customer Satisfaction Rating`.
- **Which columns are likely useful for ML?** Intake-available features such as `Ticket Subject`, `Ticket Description`, `Product Purchased`, `Ticket Channel`, `Customer Age`, `Customer Gender`, and `Date of Purchase` (engineered), with `Ticket Type` and `Ticket Priority` (or `Customer Satisfaction Rating` on closed tickets) serving as candidate targets depending on the task.
- **Which columns may cause leakage?** `Resolution`, `Time to Resolution`, `Customer Satisfaction Rating`, `First Response Time`, and `Ticket Status` (all post-intake/post-resolution fields).
- **Are there duplicates?** Exact duplicate rows: 0; duplicate `Ticket ID`s: 0; duplicate `Ticket Subject`s: 8,453; duplicate `Ticket Description`s: 392; duplicate (`Ticket Subject`, `Ticket Description`) pairs: 144.
- **Are there missing values?** Yes, in `First Response Time`, `Time to Resolution`, `Resolution`, and `Customer Satisfaction Rating` (see Section 5 for exact counts and percentages).
- **What needs to be investigated in Step 2?** Detailed EDA on target class balance, datetime parsing and ordering (`Date of Purchase` <= `First Response Time` <= `Time to Resolution`), template placeholder prevalence in `Ticket Description`, exact/near-duplicate text grouping to prevent split leakage, and a statistically sound sampling strategy (e.g., 4,000-row stratified/group-aware sample if required).
