# Step 9 — Model Improvement & Validation-Based Selection Report

> **Strict Split Integrity:** All 240 controlled experiments (80 per task) were fitted ONLY on `*_train.csv` and evaluated ONLY on `*_validation.csv`. Held-out `*_test.csv` splits were never loaded.

## Model Selection Summary

| Task | Baseline Model | Baseline Val Macro F1 | Best Improved Model | Best Val Macro F1 | Improvement | Selected Model | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| category | logistic_regression | 0.4807 | C_word_char_tfidf + logistic_regression (C=0.5, cw=balanced) | 0.4967 | +0.0160 | final_category_model.joblib | Highest validation Macro F1 across controlled feature & hyperparameter experiments. |
| sentiment | logistic_regression | 0.3557 | C_word_char_tfidf + linear_svm (C=2.0, cw=balanced) | 0.3718 | +0.0161 | final_sentiment_model.joblib | Highest validation Macro F1 across controlled feature & hyperparameter experiments. |
| priority | linear_svm | 0.2555 | D_subj_desc_weighted + logistic_regression (C=5.0, cw=None) | 0.2722 | +0.0167 | final_priority_model.joblib | Highest validation Macro F1 across controlled feature & hyperparameter experiments. |

## Category

- **Step 7 Baseline (`logistic_regression`):** Validation Macro F1 = `0.4807`
- **Best Step 9 Candidate:** `C_word_char_tfidf + logistic_regression (C=0.5, cw=balanced)` → Validation Macro F1 = `0.4967` (Δ = `+0.0160`)

### Top 5 Validation Candidates
| feature_set | model_type | C | class_weight | accuracy | f1_macro | recall_macro |
| --- | --- | --- | --- | --- | --- | --- |
| C_word_char_tfidf | logistic_regression | 0.5 | balanced | 0.5192 | 0.4967 | 0.5029 |
| B_char_tfidf | logistic_regression | 2.0 | balanced | 0.5165 | 0.4893 | 0.493 |
| B_char_tfidf | logistic_regression | 0.5 | balanced | 0.5082 | 0.4888 | 0.4965 |
| B_char_tfidf | linear_svm | 0.25 | balanced | 0.5137 | 0.4871 | 0.4909 |
| B_char_tfidf | logistic_regression | 1.0 | balanced | 0.5082 | 0.4864 | 0.4926 |

### Selected Model Per-Class Validation Metrics
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Billing | 0.6617 | 0.5542 | 0.6032 | 240 |
| Technical | 0.3436 | 0.4516 | 0.3902 | 124 |

## Sentiment

- **Step 7 Baseline (`logistic_regression`):** Validation Macro F1 = `0.3557`
- **Best Step 9 Candidate:** `C_word_char_tfidf + linear_svm (C=2.0, cw=balanced)` → Validation Macro F1 = `0.3718` (Δ = `+0.0161`)

### Top 5 Validation Candidates
| feature_set | model_type | C | class_weight | accuracy | f1_macro | recall_macro |
| --- | --- | --- | --- | --- | --- | --- |
| C_word_char_tfidf | linear_svm | 2.0 | balanced | 0.3889 | 0.3718 | 0.3744 |
| E_word_char_plus_intake_meta | logistic_regression | 2.0 | None | 0.3889 | 0.3688 | 0.3618 |
| C_word_char_tfidf | linear_svm | 2.0 | None | 0.3889 | 0.3659 | 0.3669 |
| D_subj_desc_weighted | linear_svm | 2.0 | balanced | 0.3737 | 0.3602 | 0.361 |
| C_word_char_tfidf | linear_svm | 1.0 | None | 0.3788 | 0.3564 | 0.3541 |

### Selected Model Per-Class Validation Metrics
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Negative | 0.3971 | 0.3375 | 0.3649 | 80 |
| Neutral | 0.3000 | 0.2857 | 0.2927 | 42 |
| Positive | 0.4222 | 0.5000 | 0.4578 | 76 |

## Priority

- **Step 7 Baseline (`linear_svm`):** Validation Macro F1 = `0.2555`
- **Best Step 9 Candidate:** `D_subj_desc_weighted + logistic_regression (C=5.0, cw=None)` → Validation Macro F1 = `0.2722` (Δ = `+0.0167`)

### Top 5 Validation Candidates
| feature_set | model_type | C | class_weight | accuracy | f1_macro | recall_macro |
| --- | --- | --- | --- | --- | --- | --- |
| D_subj_desc_weighted | logistic_regression | 5.0 | None | 0.2739 | 0.2722 | 0.2726 |
| D_subj_desc_weighted | linear_svm | 0.25 | None | 0.2706 | 0.2689 | 0.2693 |
| D_subj_desc_weighted | logistic_regression | 5.0 | balanced | 0.2689 | 0.2679 | 0.268 |
| D_subj_desc_weighted | logistic_regression | 2.0 | None | 0.2689 | 0.2676 | 0.2679 |
| A_word_tfidf | logistic_regression | 2.0 | balanced | 0.2655 | 0.2658 | 0.2661 |

### Selected Model Per-Class Validation Metrics
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Low | 0.2462 | 0.2254 | 0.2353 | 142 |
| Medium | 0.2989 | 0.3312 | 0.3142 | 157 |
| High | 0.2484 | 0.2568 | 0.2525 | 148 |
| Critical | 0.2971 | 0.2770 | 0.2867 | 148 |

## Data Quality & Ceiling Analysis

- **Category:** Synthetic/template descriptions contain overlapping cross-topic phrasing across `Billing` and `Technical`, limiting linear/TF-IDF separability even with character n-grams and intake metadata.
- **Sentiment:** Labels are post-resolution CSAT proxies (`1–5` mapped to Negative/Neutral/Positive), which correlate weakly with intake ticket wording.
- **Priority:** Operational severity/priority in this dataset appears largely independent of intake text and channel/product metadata.

## Artifacts Saved

- `models/final_category_model.joblib`, `models/final_sentiment_model.joblib`, `models/final_priority_model.joblib`
- `reports/step_09_model_improvement_results.csv`, `reports/step_09_model_summary.json`
- `reports/figures/step_09/{category,sentiment,priority}_validation_confusion_matrix.png`
