# Step 10A — Data & Label Signal Audit

> **Split Lock:** Audited strictly on `*_train.csv` and `*_validation.csv`. Test splits were NOT opened.

## Category (`Ticket_Category`)

- **Train rows:** 1,698 | **Val rows:** 364 | **Train∩Val `Text Group ID` overlap:** `0`
- **Missing/Empty text:** 0 | **Train vocabulary size (1-gram):** 2,886
- **Unique `text` (Train / Val):** 1,687 / 362
- **Text char length (Train):** min=154, mean=294.1, max=387
- **Signal Probes (Validation Macro F1):** Subject-only=`0.4757`, Description-only=`0.4688`, Subject+Description=`0.4807`

| Class | Train Count | Val Count | Avg Text Len | Top Mean TF-IDF Terms |
| --- | --- | --- | --- | --- |
| Billing | 1120 | 240 | 295.1 | the, to, issue, it, my, please |
| Technical | 578 | 124 | 292.1 | the, issue, to, it, my, please |

## Sentiment (`Sentiment`)

- **Train rows:** 916 | **Val rows:** 198 | **Train∩Val `Text Group ID` overlap:** `0`
- **Missing/Empty text:** 0 | **Train vocabulary size (1-gram):** 2,101
- **Unique `text` (Train / Val):** 913 / 196
- **Text char length (Train):** min=154, mean=293.8, max=385
- **Signal Probes (Validation Macro F1):** Subject-only=`0.3390`, Description-only=`0.3521`, Subject+Description=`0.3557`

| Class | Train Count | Val Count | Avg Text Len | Top Mean TF-IDF Terms |
| --- | --- | --- | --- | --- |
| Negative | 369 | 80 | 294.5 | the, to, issue, it, my, please |
| Neutral | 189 | 42 | 294.0 | the, it, issue, to, my, please |
| Positive | 358 | 76 | 293.0 | the, issue, to, my, it, please |

## Priority (`Ticket_Priority`)

- **Train rows:** 2,767 | **Val rows:** 595 | **Train∩Val `Text Group ID` overlap:** `0`
- **Missing/Empty text:** 0 | **Train vocabulary size (1-gram):** 3,784
- **Unique `text` (Train / Val):** 2,765 / 593
- **Text char length (Train):** min=154, mean=295.0, max=392
- **Signal Probes (Validation Macro F1):** Subject-only=`0.2487`, Description-only=`0.2469`, Subject+Description=`0.2484`

| Class | Train Count | Val Count | Avg Text Len | Top Mean TF-IDF Terms |
| --- | --- | --- | --- | --- |
| Low | 683 | 142 | 293.8 | the, issue, to, my, it, please |
| Medium | 713 | 157 | 295.1 | the, to, issue, it, my, please |
| High | 689 | 148 | 295.9 | the, to, issue, it, my, please |
| Critical | 682 | 148 | 295.2 | the, issue, to, it, my, please |
