# Step 7 — Baseline Model Training & Validation Report

> **Leakage & Test-Set Policy:** TF-IDF vectorizers and classifiers were fitted **only** on training splits. Validation splits were used for model comparison. **Held-out test splits (`*_test.csv`) were NOT touched.**

## Overview

| task | model | accuracy | precision_macro | recall_macro | f1_macro | selected | train_rows | validation_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| category | logistic_regression | 0.5027 | 0.4878 | 0.4865 | 0.4807 | True | 1698 | 364 |
| category | linear_svm | 0.4808 | 0.4376 | 0.4347 | 0.4356 | False | 1698 | 364 |
| sentiment | logistic_regression | 0.3636 | 0.3546 | 0.3591 | 0.3557 | True | 916 | 198 |
| sentiment | linear_svm | 0.3485 | 0.3343 | 0.3362 | 0.3342 | False | 916 | 198 |
| priority | logistic_regression | 0.2487 | 0.248 | 0.2491 | 0.2484 | False | 2767 | 595 |
| priority | linear_svm | 0.2555 | 0.2555 | 0.2556 | 0.2555 | True | 2767 | 595 |

## Category (`Ticket_Category`)

- **Train rows:** 1,698 | **Validation rows:** 364
- **Selected Baseline (by Validation Macro F1):** **Logistic Regression** (`logistic_regression`)
- **Scope / Limitation:** Trained only on approved Billing vs. Technical subset (NEEDS_REVIEW excluded).

### Model Comparison (Validation)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Selected |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.5027 | 0.4878 | 0.4865 | 0.4807 | Yes |
| Linear SVM | 0.4808 | 0.4376 | 0.4347 | 0.4356 | No |

#### Per-Class Metrics — Logistic Regression
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Billing | 0.6482 | 0.5375 | 0.5877 | 240 |
| Technical | 0.3273 | 0.4355 | 0.3737 | 124 |

#### Per-Class Metrics — Linear SVM
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Billing | 0.6123 | 0.5792 | 0.5953 | 240 |
| Technical | 0.2628 | 0.2903 | 0.2759 | 124 |

## Sentiment (`Sentiment`)

- **Train rows:** 916 | **Validation rows:** 198
- **Selected Baseline (by Validation Macro F1):** **Logistic Regression** (`logistic_regression`)
- **Scope / Limitation:** Labels are post-resolution CSAT proxies, not human-annotated linguistic sentiment.

### Model Comparison (Validation)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Selected |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.3636 | 0.3546 | 0.3591 | 0.3557 | Yes |
| Linear SVM | 0.3485 | 0.3343 | 0.3362 | 0.3342 | No |

#### Per-Class Metrics — Logistic Regression
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Negative | 0.3919 | 0.3625 | 0.3766 | 80 |
| Neutral | 0.2745 | 0.3333 | 0.3011 | 42 |
| Positive | 0.3973 | 0.3816 | 0.3893 | 76 |

#### Per-Class Metrics — Linear SVM
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Negative | 0.3571 | 0.3125 | 0.3333 | 80 |
| Neutral | 0.2619 | 0.2619 | 0.2619 | 42 |
| Positive | 0.3837 | 0.4342 | 0.4074 | 76 |

## Priority (`Ticket_Priority`)

- **Train rows:** 2,767 | **Validation rows:** 595
- **Selected Baseline (by Validation Macro F1):** **Linear SVM** (`linear_svm`)
- **Scope / Limitation:** Original dataset priority labels (conflicting text-group records excluded in Step 5).

### Model Comparison (Validation)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Selected |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.2487 | 0.2480 | 0.2491 | 0.2484 | No |
| Linear SVM | 0.2555 | 0.2555 | 0.2556 | 0.2555 | Yes |

#### Per-Class Metrics — Logistic Regression
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Low | 0.2792 | 0.3028 | 0.2905 | 142 |
| Medium | 0.2697 | 0.2611 | 0.2654 | 157 |
| High | 0.2162 | 0.2162 | 0.2162 | 148 |
| Critical | 0.2270 | 0.2162 | 0.2215 | 148 |

#### Per-Class Metrics — Linear SVM
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Low | 0.2585 | 0.2676 | 0.2630 | 142 |
| Medium | 0.2703 | 0.2548 | 0.2623 | 157 |
| High | 0.2467 | 0.2500 | 0.2483 | 148 |
| Critical | 0.2467 | 0.2500 | 0.2483 | 148 |

## Artifacts & Reproducibility

- **Script:** `src/models/07_train_baseline_models.py`
- **Saved Models (6):** `models/{category,sentiment,priority}_{logistic_regression,linear_svm}.joblib`
- **Confusion Matrices (6):** `reports/figures/step_07/*.png`
- **Next Step:** **Step 8 — Final Model Evaluation on the Held-Out Test Set + Model Comparison Report**.
