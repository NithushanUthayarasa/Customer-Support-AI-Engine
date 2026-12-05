# Step 8 — Final Model Evaluation

## 1. Evaluation Protocol

- The test splits (`data/splits/*_test.csv`) were strictly held out during Step 7 training and validation.
- Validation Macro F1 was used to select the official model per task in Step 7 (`category`: `logistic_regression`, `sentiment`: `logistic_regression`, `priority`: `linear_svm`).
- No retraining, TF-IDF refitting, or test-based tuning occurred in Step 8.
- Group-aware splitting (`Text Group ID` isolation) ensured zero duplicate-text leakage between train and test.

## 2. Final Results

| Task | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| category | logistic_regression | 0.4724 | 0.4643 | 0.4603 | 0.4537 |
| category | linear_svm | 0.5083 | 0.4868 | 0.4856 | 0.4817 |
| sentiment | logistic_regression | 0.3316 | 0.3205 | 0.3198 | 0.3179 |
| sentiment | linear_svm | 0.3724 | 0.3652 | 0.3587 | 0.361 |
| priority | logistic_regression | 0.2319 | 0.2327 | 0.232 | 0.2317 |
| priority | linear_svm | 0.2471 | 0.2471 | 0.2469 | 0.2469 |

## 3. Model Comparison

- **Category:** Validation-selected `logistic_regression` achieved Test Macro F1 = `0.4537` (Logistic Regression: `0.4537`, Linear SVM: `0.4817`), vs. Majority Baseline Macro F1 = `0.3977` (Δ = `+0.0560`).
- **Sentiment:** Validation-selected `logistic_regression` achieved Test Macro F1 = `0.3179` (Logistic Regression: `0.3179`, Linear SVM: `0.3610`), vs. Majority Baseline Macro F1 = `0.1898` (Δ = `+0.1281`).
- **Priority:** Validation-selected `linear_svm` achieved Test Macro F1 = `0.2469` (Logistic Regression: `0.2317`, Linear SVM: `0.2469`), vs. Majority Baseline Macro F1 = `0.1033` (Δ = `+0.1436`).

## 4. Baseline Comparison

| task | baseline | accuracy | f1_macro |
| --- | --- | --- | --- |
| category | majority_class (Billing) | 0.6602 | 0.3977 |
| category | theoretical_uniform_random (1/2) | 0.5 | 0.5 |
| sentiment | majority_class (Negative) | 0.398 | 0.1898 |
| sentiment | theoretical_uniform_random (1/3) | 0.3333 | 0.3333 |
| priority | majority_class (Medium) | 0.2605 | 0.1033 |
| priority | theoretical_uniform_random (1/4) | 0.25 | 0.25 |

- **Interpretation:** For `Category` and `Sentiment`, the trained text models improve Macro F1 over the single-class Majority Baseline (because majority class gets 0 recall on minority classes), but remain near or slightly above the theoretical uniform-random reference. For `Priority`, both models perform essentially at the ~0.25 uniform-random level.

## 5. Per-Class Performance

#### Category — Logistic Regression
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Billing | 0.6263 | 0.4979 | 0.5548 | 239 |
| Technical | 0.3023 | 0.4228 | 0.3525 | 123 |

#### Category — Linear SVM
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Billing | 0.6488 | 0.5565 | 0.5991 | 239 |
| Technical | 0.3248 | 0.4146 | 0.3643 | 123 |

#### Sentiment — Logistic Regression
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Negative | 0.4103 | 0.4103 | 0.4103 | 78 |
| Neutral | 0.1964 | 0.2558 | 0.2222 | 43 |
| Positive | 0.3548 | 0.2933 | 0.3212 | 75 |

#### Sentiment — Linear SVM
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Negative | 0.3855 | 0.4103 | 0.3975 | 78 |
| Neutral | 0.3333 | 0.2791 | 0.3038 | 43 |
| Positive | 0.3766 | 0.3867 | 0.3816 | 75 |

#### Priority — Logistic Regression
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Low | 0.2126 | 0.2534 | 0.2313 | 146 |
| Medium | 0.2917 | 0.2710 | 0.2809 | 155 |
| High | 0.1929 | 0.1765 | 0.1843 | 153 |
| Critical | 0.2336 | 0.2270 | 0.2302 | 141 |

#### Priority — Linear SVM
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Low | 0.2013 | 0.2055 | 0.2034 | 146 |
| Medium | 0.2617 | 0.2516 | 0.2566 | 155 |
| High | 0.2628 | 0.2680 | 0.2654 | 153 |
| Critical | 0.2624 | 0.2624 | 0.2624 | 141 |

## 6. Confusion Matrix Analysis

- Confusion matrices are saved under `reports/figures/step_08/` for all 6 task/model combinations (`*_logistic_confusion_matrix.png`, `*_svm_confusion_matrix.png`).
- Across all three tasks, predictions show substantial off-diagonal spread, reflecting weak lexical separability in the synthetic template descriptions.

## 7. Error Analysis

### Category (Validation-Selected: `logistic_regression`)
- **Top confusion pairs:** Billing -> Technical (120), Technical -> Billing (71)
- **Lowest recall class:** `Technical` (0.4228)
- **Lowest F1 class:** `Technical` (0.3525)

| Ticket ID | True | Predicted | Text |
| --- | --- | --- | --- |
| 50 | Technical | Billing | Subject: Display issue Description: I'm having an issue with the. Please assist. If you've received a refund, please contact Customer Service. Otherwise, ple... |
| 83 | Billing | Technical | Subject: Software bug Description: I'm having an issue with the. Please assist. <p> A full time customer service representative will arrive soon. <p> If you ... |
| 89 | Billing | Technical | Subject: Product setup Description: I'm having an issue with the. Please assist. Product Purchasing Error Product Purchasing Error Yes \| No 28 - 30 28 - 30 3... |
| 103 | Billing | Technical | Subject: Battery life Description: I've accidentally deleted important data from my. Is there any way to recover the deleted files? I need them urgently. Jus... |
| 143 | Billing | Technical | Subject: Product compatibility Description: I'm having an issue with the. Please assist. I am a 30 year old male and I have a daughter of mine and they're go... |

### Sentiment (Validation-Selected: `logistic_regression`)
- **Top confusion pairs:** Positive -> Negative (29), Negative -> Positive (25), Positive -> Neutral (24)
- **Lowest recall class:** `Neutral` (0.2558)
- **Lowest F1 class:** `Neutral` (0.2222)

| Ticket ID | True | Predicted | Text |
| --- | --- | --- | --- |
| 198 | Neutral | Negative | Subject: Delivery problem Description: I've noticed a software bug in the app. It's causing data loss and unexpected errors. How can I resolve this issue? Th... |
| 230 | Negative | Positive | Subject: Hardware issue Description: I'm having an issue with the. Please assist. Thanks! This is the standard and recommended type. There are also many diff... |
| 250 | Neutral | Positive | Subject: Product compatibility Description: I'm having trouble connecting my to my home Wi-Fi network. It doesn't detect any networks, although other devices... |
| 271 | Negative | Neutral | Subject: Data loss Description: I've recently set up my, but it fails to connect to any available networks. What steps should I take to troubleshoot this iss... |
| 311 | Negative | Positive | Subject: Peripheral compatibility Description: I'm having an issue with the. Please assist. How much should I ask for refund? Here is a good summary of what ... |

### Priority (Validation-Selected: `linear_svm`)
- **Top confusion pairs:** Medium -> High (43), Low -> Medium (40), Medium -> Low (40)
- **Lowest recall class:** `Low` (0.2055)
- **Lowest F1 class:** `Low` (0.2034)

| Ticket ID | True | Predicted | Text |
| --- | --- | --- | --- |
| 18 | High | Critical | Subject: Payment issue Description: I'm having an issue with the. Please assist. Thanks!" * [0] - [0] - [0] - [0] If this product is sold and you have not us... |
| 31 | Low | Medium | Subject: Product setup Description: I'm having an issue with the. Please assist. I'm using a brand new product. What a strange situation. I've just purchased... |
| 50 | Medium | High | Subject: Display issue Description: I'm having an issue with the. Please assist. If you've received a refund, please contact Customer Service. Otherwise, ple... |
| 59 | Medium | Critical | Subject: Product recommendation Description: I've forgotten my password for my account, and the password reset option is not working. How can I recover my ac... |
| 118 | Medium | Low | Subject: Product setup Description: My crashed, and I lost all the data stored on it. Is there any way to recover the lost data? I use PIPE and an applicatio... |

## 8. Dataset / Label Limitations

- **Category:** Only the approved `Billing` vs. `Technical` subset (2,424 rows total) is modeled; `Cancellation request` and `Product inquiry` remain `NEEDS_REVIEW`. Template-generated descriptions share overlapping phrasing across categories.
- **Sentiment:** Only 1,310 rows had CSAT ratings; `Sentiment` is a post-resolution CSAT proxy rather than intake linguistic sentiment, and `Neutral` has the smallest support (274 total).
- **Priority:** 4 near-balanced classes (`Low`, `Medium`, `High`, `Critical`); ticket priority in real operations depends on SLA/account/severity metadata not present in intake text alone.
- **Synthetic/template text & conflicts:** Repeated template wording and conflicting historical labels limit the ceiling of pure TF-IDF linear baselines.

## 9. Overall Findings

- **Strongest task:** `Category` (`Billing` vs. `Technical`), though still modest due to synthetic text overlap.
- **Weakest task:** `Priority` (near uniform random across 4 classes).
- **Strongest model overall:** `Logistic Regression` (selected on validation for Category and Sentiment; competitive with Linear SVM on Priority).
- **Key failure mode:** Generic template descriptions without strong class-specific lexical cues cause frequent cross-class confusions.

## 10. Recommended Next Improvements

- Human adjudication of `NEEDS_REVIEW` records (`Cancellation request`, `Product inquiry`, and missing-CSAT sentiment).
- True linguistic sentiment annotation on intake text rather than post-resolution CSAT proxy.
- Incorporating legitimate intake-time structured features (`Product Purchased`, `Ticket Channel`, `Ticket Subject`) alongside text.
- Experimenting with calibrated confidence thresholds and pretrained transformer embeddings once label quality is improved.
