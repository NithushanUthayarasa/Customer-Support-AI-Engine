# Step 5 — Intake-Time Feature & Leakage Policy

**Project:** Neirah Tech Solution — Customer Support Intelligence  
**Principle:** All models predict at **ticket intake time**. Post-outcome fields, PII, identifiers, and annotation metadata are strictly excluded from model inputs.

| Field | Role | Allowed as Feature? | Reason |
| --- | --- | --- | --- |
| Ticket Subject | Intake text | Yes | Available at ticket creation; combined into `text`. |
| Ticket Description Clean | Intake text | Yes | Placeholder-cleaned intake text; combined into `text`. |
| Ticket Description | Raw intake text | No (Traceability only) | Contains `{product_purchased}` template artifacts; replaced by `Ticket Description Clean`. |
| Product Purchased | Intake metadata | Yes | Available at ticket creation; optional categorical feature. |
| Ticket Channel | Intake metadata | Yes | Channel of ticket submission (Email, Phone, Chat, Social media). |
| Customer Age | Intake customer metadata | Yes (Optional) | Available at intake; numeric demographic feature. |
| Customer Gender | Intake customer metadata | Yes (Optional) | Available at intake; categorical demographic feature. |
| Date of Purchase | Historical purchase date | No | Excluded from baseline intake models (no ticket creation timestamp to compute tenure safely). |
| Resolution | Post-outcome | No | Target leakage: created after ticket resolution. |
| Time to Resolution | Post-outcome | No | Target leakage: post-resolution timestamp. |
| Customer Satisfaction Rating | Post-outcome | No | Target leakage: post-resolution survey (used only as Step 4 sentiment proxy target). |
| First Response Time | Post-triage | No | Leakage: occurs after intake/triage. |
| Ticket Status | Process state | No | Leakage: post-intake lifecycle state. |
| Customer Name | PII | No | Privacy risk and non-generalizable identifier. |
| Customer Email | PII | No | Privacy risk and non-generalizable identifier. |
| Ticket ID | Identifier | No (Traceability only) | Unique row key retained only for record traceability. |
| Text Group ID | Grouping key | No (Splitting key only) | Used in Step 6 for leakage-safe group splitting. |
| Ticket Type / Ticket Priority (raw) | Source targets | No | Source label columns; replaced by task-specific targets. |
| Ticket_Category / Sentiment / Ticket_Priority | Targets | No | Prediction targets; never used as input features. |
| Annotation & Review / Conflict Flags | Annotation metadata | No | Post-annotation metadata; excluded from ML inputs. |
