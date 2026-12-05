# Sentiment Annotation Policy

## 1. Rating Distribution in 4,000-Row Sample

- **Present (`1.0`–`5.0`):** 1,310 (32.75%)
- **Missing (`NaN`):** 2,690 (67.25%)

## 2. Proposed Weak-Supervision / Annotation Mapping

| Customer Satisfaction Rating | Proposed Initial Sentiment | Annotation Status |
| --- | --- | --- |
| 1.0 – 2.0 | Negative | Candidate / Verify against text |
| 3.0 | Neutral | Candidate / Verify against text |
| 4.0 – 5.0 | Positive | Candidate / Verify against text |
| Missing (NaN) | **Unassigned (Do NOT default to Neutral)** | `NEEDS_REVIEW` |

## 3. Limitations & Manual Review Rules

1. **Satisfaction != Linguistic Sentiment:** CSAT reflects post-resolution outcome satisfaction, whereas ticket text sentiment reflects customer emotion/urgency at intake.
2. **Structural Missingness:** 67.3% of tickets are `Open` or `Pending Customer Response` and have no CSAT rating; assigning them `Neutral` would severely distort the Neutral class.
3. **Manual / AI-Assisted Review:** All `NEEDS_REVIEW` rows (and conflicting-text rows) must be annotated from `Ticket Text Clean` in Step 4.
