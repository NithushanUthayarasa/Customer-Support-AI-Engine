# Step 3 — Cleaning Policy

**Project:** Neirah Tech Solution — Customer Support Intelligence  
**Principle:** Conservative, non-destructive cleaning. Original raw columns are preserved untouched.

| Input field | Transformation | Reason | Expected effect | Risk |
| --- | --- | --- | --- | --- |
| Ticket Subject | Create `Ticket Subject Clean`: cast non-null to str, collapse repeated whitespace, strip leading/trailing spaces. | Normalize formatting noise while keeping original column intact. | Consistent subject strings without altering casing or wording. | Very low; original `Ticket Subject` is preserved. |
| Ticket Description | Create `Ticket Description Clean`: remove template variable placeholders matching `{+[a-zA-Z0-9_]+}+`, collapse repeated whitespace, normalize space before punctuation. | `{product_purchased}` appears in 100% of rows (template artifact with zero discriminative value) alongside similar template tokens. | Removes artificial template tokens from downstream NLP text while preserving natural language and punctuation. | Low; could leave minor grammatical gaps (e.g., 'with the.'), mitigated by preserving raw `Ticket Description`. |
| Ticket Subject Clean + Ticket Description Clean | Create `Ticket Text Clean` by concatenating with a single space. | Provide unified intake-time text input for future annotation and modeling. | Single clean text column ready for Step 4/5. | Low; both component clean columns and raw columns remain available. |
| Ticket Subject Clean + Ticket Description Clean | Create deterministic `Text Group ID` (`TG_<sha256[:10]>` of lowercased clean subject + description). | Identify exact/normalized duplicate text groups without deleting rows. | Enables leakage-safe group splitting in later stages. | None; purely additive metadata. |
| Date of Purchase | Create `Date of Purchase Parsed` (ISO YYYY-MM-DD) and `Date Quality Flag`. | Validate date parseability and detect invalid/future dates without overwriting raw strings. | Verified clean purchase dates. | None; original column preserved. |
| Customer Age | Create `Age Quality Flag` (`OK`, `OUT_OF_RANGE`, `MISSING`) for values outside [18, 100]. | Audit numeric validity without silently dropping outliers. | Transparent age quality tracking. | None. |
| Resolution, Time to Resolution, Customer Satisfaction Rating, First Response Time | Preserve raw missing values (NaN); do NOT impute. | Missingness is structurally governed by `Ticket Status` (post-intake lifecycle). | Prevents synthetic imputation leakage. | None. |
