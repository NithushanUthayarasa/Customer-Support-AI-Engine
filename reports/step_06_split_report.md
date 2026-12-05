# Step 6 — Group-Aware Leakage-Safe Split Report

## A. Methodology

- **Why row-level splitting is unsafe:** Identical normalized ticket descriptions (`Text Group ID`) appear multiple times in the dataset; row-level random splitting would place identical text in both train and test sets, inflating evaluation metrics via memorization.
- **Group isolation:** All records sharing a `Text Group ID` are assigned to exactly one split (`train`, `validation`, or `test`) within each task.
- **Cross-task overlap:** The same `Ticket ID` may appear in different task datasets (e.g., Category and Priority) because tasks are modeled independently; isolation is enforced strictly *within* each task.
- **Candidate-selection strategy:** Deterministic `GroupShuffleSplit` (`n_splits=50`, base `random_state=42`) selecting the candidate split that minimizes maximum class-proportion deviation from the overall distribution while staying close to 70% / 15% / 15%.

## Category Split (`Ticket_Category`)

- **Total rows:** 2,424 | **Total Text Groups:** 2,411
- **Train:** 1,698 (70.05%), 1,687 groups
- **Validation:** 364 (15.02%), 362 groups
- **Test:** 362 (14.93%), 362 groups
- **Cross-split `Text Group ID` overlap:** `0` | **Cross-split `Ticket ID` overlap:** `0`

### Overall distribution
| Class | Count | % |
| --- | --- | --- |
| Billing | 1599 | 65.97% |
| Technical | 825 | 34.03% |

### Train
| Class | Count | % |
| --- | --- | --- |
| Billing | 1120 | 65.96% |
| Technical | 578 | 34.04% |

### Validation
| Class | Count | % |
| --- | --- | --- |
| Billing | 240 | 65.93% |
| Technical | 124 | 34.07% |

### Test
| Class | Count | % |
| --- | --- | --- |
| Billing | 239 | 66.02% |
| Technical | 123 | 33.98% |

## Sentiment Split (`Sentiment`)

- **Total rows:** 1,310 | **Total Text Groups:** 1,305
- **Train:** 916 (69.92%), 913 groups
- **Validation:** 198 (15.11%), 196 groups
- **Test:** 196 (14.96%), 196 groups
- **Cross-split `Text Group ID` overlap:** `0` | **Cross-split `Ticket ID` overlap:** `0`

### Overall distribution
| Class | Count | % |
| --- | --- | --- |
| Negative | 527 | 40.23% |
| Neutral | 274 | 20.92% |
| Positive | 509 | 38.85% |

### Train
| Class | Count | % |
| --- | --- | --- |
| Negative | 369 | 40.28% |
| Neutral | 189 | 20.63% |
| Positive | 358 | 39.08% |

### Validation
| Class | Count | % |
| --- | --- | --- |
| Negative | 80 | 40.40% |
| Neutral | 42 | 21.21% |
| Positive | 76 | 38.38% |

### Test
| Class | Count | % |
| --- | --- | --- |
| Negative | 78 | 39.80% |
| Neutral | 43 | 21.94% |
| Positive | 75 | 38.27% |

## Priority Split (`Ticket_Priority`)

- **Total rows:** 3,957 | **Total Text Groups:** 3,951
- **Train:** 2,767 (69.93%), 2,765 groups
- **Validation:** 595 (15.04%), 593 groups
- **Test:** 595 (15.04%), 593 groups
- **Cross-split `Text Group ID` overlap:** `0` | **Cross-split `Ticket ID` overlap:** `0`

### Overall distribution
| Class | Count | % |
| --- | --- | --- |
| Critical | 971 | 24.54% |
| High | 990 | 25.02% |
| Low | 971 | 24.54% |
| Medium | 1025 | 25.90% |

### Train
| Class | Count | % |
| --- | --- | --- |
| Critical | 682 | 24.65% |
| High | 689 | 24.90% |
| Low | 683 | 24.68% |
| Medium | 713 | 25.77% |

### Validation
| Class | Count | % |
| --- | --- | --- |
| Critical | 148 | 24.87% |
| High | 148 | 24.87% |
| Low | 142 | 23.87% |
| Medium | 157 | 26.39% |

### Test
| Class | Count | % |
| --- | --- | --- |
| Critical | 141 | 23.70% |
| High | 153 | 25.71% |
| Low | 146 | 24.54% |
| Medium | 155 | 26.05% |

## E. Leakage Validation Summary

- **All tasks (`category`, `sentiment`, `priority`):** Cross-split `Text Group ID` overlap = **0**; Cross-split `Ticket ID` overlap = **0**.

## F. Reproducibility

- **Script:** `src/data/06_create_leakage_safe_splits.py`
- **Base Seed:** `42`
- **Outputs:** `data/splits/{category,sentiment,priority}_{train,validation,test}.csv`, `data/splits/split_manifest.csv`, `reports/step_06_split_summary.json`
