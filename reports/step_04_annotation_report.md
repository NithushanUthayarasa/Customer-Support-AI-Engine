# Step 4 — Annotation & Label Construction Report

## A. Input

- **Input filename:** `D:\AIML Engineering Internship Nithushan\data\processed\customer_support_4000_clean_base.csv`
- **Number of records:** 4,000
- **Number of input columns:** 27 (output columns: 41)

## B. Category Annotation (`Ticket_Category`)

### Final `Ticket_Category` Distribution
| Ticket_Category | Count | Percentage |
| --- | --- | --- |
| Billing | 1599 | 39.98% |
| NEEDS_REVIEW | 1576 | 39.40% |
| Technical | 825 | 20.62% |

### Original `Ticket Type` Distribution
| Original Ticket Type | Count | Percentage |
| --- | --- | --- |
| Refund request | 827 | 20.67% |
| Technical issue | 825 | 20.62% |
| Cancellation request | 801 | 20.03% |
| Product inquiry | 775 | 19.38% |
| Billing inquiry | 772 | 19.30% |

### Mapping Table (`Ticket Type` → `Ticket_Category`)
| Ticket Type | Billing | NEEDS_REVIEW | Technical |
| --- | --- | --- | --- |
| Billing inquiry | 772 | 0 | 0 |
| Cancellation request | 0 | 801 | 0 |
| Product inquiry | 0 | 775 | 0 |
| Refund request | 827 | 0 | 0 |
| Technical issue | 0 | 0 | 825 |

### Category Annotation Method & Review Status
| Category_Annotation_Method | Count | Percentage |
| --- | --- | --- |
| DETERMINISTIC_MAPPING | 2424 | 60.60% |
| MANUAL_REVIEW_REQUIRED | 1576 | 39.40% |

| Category_Review_Status | Count | Percentage |
| --- | --- | --- |
| APPROVED | 2400 | 60.00% |
| NEEDS_REVIEW | 1600 | 40.00% |

- **Ambiguous cases:** `Cancellation request` (801) and `Product inquiry` (775) are marked `NEEDS_REVIEW` (`MANUAL_REVIEW_REQUIRED`) because their intake intent spans multiple target taxonomy categories (`Account`/`Service` and `General`/`Technical`/`Service`), and Step 2–3 showed weak text-to-type separation.
- **Text-group conflicts:** Deterministic mappings that belong to a `Text Group ID` with conflicting `Ticket Type`s are flagged with `Category_Review_Status = NEEDS_REVIEW` while preserving the deterministic category candidate.

## C. Sentiment Annotation (`Sentiment`)

> **IMPORTANT PROXY WARNING:** `Customer Satisfaction Rating` is a post-resolution outcome proxy, **NOT** human-annotated linguistic sentiment at ticket intake.

### `Sentiment` Distribution
| Sentiment | Count | Percentage |
| --- | --- | --- |
| NEEDS_REVIEW | 2690 | 67.25% |
| Negative | 527 | 13.18% |
| Positive | 509 | 12.72% |
| Neutral | 274 | 6.85% |

### Sentiment Annotation Method & Review Status
| Sentiment_Annotation_Method | Count | Percentage |
| --- | --- | --- |
| NO_SATISFACTION_PROXY_NEEDS_REVIEW | 2690 | 67.25% |
| SATISFACTION_RATING_PROXY | 1310 | 32.75% |

| Sentiment_Review_Status | Count | Percentage |
| --- | --- | --- |
| NEEDS_REVIEW | 2690 | 67.25% |
| APPROVED_PROXY | 1310 | 32.75% |

- **With satisfaction-rating proxy:** 1,310 (32.75%)
- **Without rating (`NEEDS_REVIEW`):** 2,690 (67.25%)

## D. Priority Annotation (`Ticket_Priority`)

### `Ticket_Priority` Distribution
| Ticket_Priority | Count | Percentage |
| --- | --- | --- |
| Medium | 1035 | 25.87% |
| High | 1001 | 25.02% |
| Low | 986 | 24.65% |
| Critical | 978 | 24.45% |

### Priority Review Status
| Priority_Review_Status | Count | Percentage |
| --- | --- | --- |
| APPROVED | 3957 | 98.92% |
| NEEDS_REVIEW | 43 | 1.07% |

- **Original labels preserved:** 4,000 (100.00%)
- **Records in priority-conflicting text groups (`Priority_Conflict_Flag = True`):** 43 (1.07%)

## E. Text-Group Conflicts

- **Total unique `Text Group ID`s:** 3,971
- **Multi-record text groups (`Text_Group_Size > 1`):** 26
- **Conflicting text groups:** 23
- **Groups with conflicting `Ticket Type`:** 18
- **Groups with conflicting `Ticket Priority`:** 20

## F. Annotation Quality Risks

- **Proxy labels:** CSAT-derived sentiment reflects post-resolution satisfaction rather than intake emotional tone.
- **Ambiguous category mapping:** 39.40% of rows (`Cancellation request`, `Product inquiry`) cannot be deterministically mapped without human/LLM-verified text review.
- **Synthetic/template-generated text & duplicate conflicts:** Identical normalized descriptions carry conflicting `Ticket Type` and `Ticket Priority` labels.
- **Lack of human annotation:** All labels are weak-supervision / rule-derived; human adjudication is required before treating them as gold ground truth.

## G. Recommended Manual Review

- **Category review (`Category_Review_Status = NEEDS_REVIEW`):** 1,600 records
- **Sentiment review (`Sentiment_Review_Status = NEEDS_REVIEW`):** 2,690 records
- **Priority conflict review (`Priority_Review_Status = NEEDS_REVIEW`):** 43 records

## H. Reproducibility

- **Script:** `src/data/04_annotate_labels.py`
- **Input:** `data/processed/customer_support_4000_clean_base.csv`
- **Outputs:** `data/processed/customer_support_4000_annotated.csv`, `reports/step_04_annotation_report.md`
- **Randomness:** Fully deterministic (no random sampling used in Step 4).
