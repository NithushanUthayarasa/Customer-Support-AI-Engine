# Step 10 — Advanced Model Improvement & Signal Investigation Report

## 1. Executive Summary

- Conducted a 72-run controlled classical NLP, LSA/SVD, subject/description weighting, and structured intake metadata investigation strictly on `train` and `validation` splits.
- **Embedding packages:** `transformers` and `sentence_transformers` are not installed in this environment (`torch 2.10.0+cpu` is present without pretrained HF weights); per Step 10F policy, no random packages were installed and the investigation focused on strong classical representations + SVD dense subspaces.
- **Test Set Lock:** `data/splits/*_test.csv` were **never opened or loaded**.

## Category Investigation
- **Step 9 Baseline Val Macro F1:** `0.4967`
- **Step 10 Best Val Macro F1:** `0.5064` (`E2_structured_only` + `logistic_regression`, C=1.0, cw=balanced)
- **Change vs. Step 9:** `+0.0097` (`+1.95%`) | **Target Goal (`>0.6`):** Not met (data/label ceiling)

### Top 5 Experiments
| experiment_id | representation | classifier | hyperparameters | class_weight | val_macro_f1 | val_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| CAT_20 | C6_svd_dense_200 | logistic_regression | C=0.5 | balanced | 0.5064 | 0.5165 |
| CAT_24 | E2_structured_only | logistic_regression | C=1.0 | balanced | 0.5064 | 0.5165 |
| CAT_21 | C6_svd_dense_200 | linear_svm | C=0.25 | balanced | 0.4984 | 0.5082 |
| CAT_06 | C2_text_char_3_6 | logistic_regression | C=1.0 | balanced | 0.4862 | 0.511 |
| CAT_08 | C3_text_char_4_6 | logistic_regression | C=1.0 | balanced | 0.4842 | 0.5055 |

### Sample Validation Errors (No PII)
- `ValRow 0`: True=`Billing`, Pred=`Technical`, Text=`Subject: Display issue Description: I'm having an issue with the. Please assist. Srudmell: We're sorry, I did not make the purchase. Please ...`
- `ValRow 1`: True=`Billing`, Pred=`Technical`, Text=`Subject: Payment issue Description: I'm having an issue with the. Please assist. (I'm using ' ' as a product id in my code to indicate the '...`
- `ValRow 2`: True=`Billing`, Pred=`Technical`, Text=`Subject: Product compatibility Description: I've recently set up my, but it fails to connect to any available networks. What steps should I ...`

## Sentiment Investigation
- **Step 9 Baseline Val Macro F1:** `0.3718`
- **Step 10 Best Val Macro F1:** `0.3711` (`C4_union_w13_c35` + `sgd_hinge`, alpha=0.0001, cw=balanced)
- **Change vs. Step 9:** `-0.0007` (`-0.19%`) | **Target Goal (`>0.5`):** Not met (data/label ceiling)

### Top 5 Experiments
| experiment_id | representation | classifier | hyperparameters | class_weight | val_macro_f1 | val_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| SEN_15 | C4_union_w13_c35 | sgd_hinge | alpha=0.0001 | balanced | 0.3711 | 0.3838 |
| SEN_02 | D2_description_only | logistic_regression | C=1.0 | balanced | 0.3567 | 0.3687 |
| SEN_03 | D3_text_word_1_2 | logistic_regression | C=1.0 | balanced | 0.3557 | 0.3636 |
| SEN_23 | E1_text_wc_plus_intake_meta | linear_svm | C=0.5 | balanced | 0.3545 | 0.3788 |
| SEN_13 | C4_union_w13_c35 | linear_svm | C=1.0 | None | 0.3508 | 0.3788 |

### Sample Validation Errors (No PII)
- `ValRow 0`: True=`Negative`, Pred=`Positive`, Text=`Subject: Software bug Description: I'm having an issue with the. Please assist. <p> A full time customer service representative will arrive ...`
- `ValRow 1`: True=`Neutral`, Pred=`Negative`, Text=`Subject: Product compatibility Description: I'm having an issue with the. Please assist. And of course, please make a list. Thank you for yo...`
- `ValRow 2`: True=`Positive`, Pred=`Negative`, Text=`Subject: Product recommendation Description: I'm having an issue with the. Please assist. We're working on getting it up and running to our ...`

## Priority Investigation
- **Step 9 Baseline Val Macro F1:** `0.2722`
- **Step 10 Best Val Macro F1:** `0.2686` (`C4_union_w13_c35` + `sgd_log`, alpha=0.0001, cw=balanced)
- **Change vs. Step 9:** `-0.0036` (`-1.32%`) | **Target Goal (`>0.4`):** Not met (data/label ceiling)

### Top 5 Experiments
| experiment_id | representation | classifier | hyperparameters | class_weight | val_macro_f1 | val_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| PRI_14 | C4_union_w13_c35 | sgd_log | alpha=0.0001 | balanced | 0.2686 | 0.2689 |
| PRI_12 | C4_union_w13_c35 | linear_svm | C=0.5 | balanced | 0.2654 | 0.2655 |
| PRI_05 | C1_text_word_1_3 | linear_svm | C=0.5 | balanced | 0.2623 | 0.2622 |
| PRI_20 | C6_svd_dense_200 | logistic_regression | C=0.5 | balanced | 0.2602 | 0.2605 |
| PRI_13 | C4_union_w13_c35 | linear_svm | C=1.0 | None | 0.2595 | 0.2605 |

### Sample Validation Errors (No PII)
- `ValRow 0`: True=`Low`, Pred=`High`, Text=`Subject: Hardware issue Description: I'm having an issue with the. Please assist. Thank you." The issue occurred after Amazon started a tool...`
- `ValRow 2`: True=`Critical`, Pred=`High`, Text=`Subject: Product recommendation Description: I'm having an issue with the. Please assist. * * * @param _item * * @return @*/if (_ejection_ex...`
- `ValRow 3`: True=`Critical`, Pred=`Medium`, Text=`Subject: Product setup Description: I'm having an issue with the. Please assist. Product Purchasing Error Product Purchasing Error Yes | No ...`

## Scientific Conclusion & Ceiling Assessment

- **Why ambitious targets (Category > 0.60, Sentiment > 0.50, Priority > 0.40) were not reached:** As confirmed by Step 10A's signal audit and Step 10B's error analysis, the synthetic template descriptions share near-identical vocabulary across `Billing` and `Technical`, `Sentiment` relies on post-resolution CSAT rather than intake text emotion, and `Priority` structured/text signals are near-uniformly distributed.

- **Is another classical ML iteration justified on these same labels?** **No.** Further hyperparameter tuning or model complexity on these noisy/proxy labels will not overcome the underlying label-to-text signal ceiling without human re-annotation.
