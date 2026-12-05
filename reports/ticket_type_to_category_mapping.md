# Ticket Type to Category Mapping Analysis

**Target Taxonomy:** `Billing`, `Technical`, `Account`, `Service`, `General`

## Mapping Proposal

| Original Ticket Type | Count | Proposed Category | Confidence | Semantic Meaning & Review Notes |
| --- | --- | --- | --- | --- |
| Billing inquiry | 772 | Billing | HIGH | Directly aligns with Billing; however, Step 2 showed subjects/descriptions overlap across types, so text-level verification in Step 4 is still recommended. |
| Technical issue | 825 | Technical | HIGH | Directly aligns with Technical support/troubleshooting. |
| Product inquiry | 775 | General (or Technical/Service review) | MEDIUM | Pre/post-purchase product questions; overlaps semantically with General and Technical depending on description content. |
| Refund request | 827 | Billing (or Service review) | MEDIUM | Financial refund requests relate to Billing, but also involve customer Service workflows; requires manual review policy in Step 4. |
| Cancellation request | 801 | Account (or Service review) | LOW | Could represent Account/subscription cancellation or order Service cancellation; ambiguous without text-level review. |

## Sample Raw Examples by `Ticket Type`

- **`Billing inquiry`:** [Product recommendation] I'm having an issue with the {product_purchased}. Please assist.


Please note, you might ... / [Product setup] I'm having an issue with the {product_purchased}. Please assist.

I'm using a brand new pr...
- **`Cancellation request`:** [Delivery problem] I'm having an issue with the {product_purchased}. Please assist. (And if need be this time... / [Cancellation request] I'm having an issue with the {product_purchased}. Please assist. It's not possible to remo...
- **`Product inquiry`:** [Payment issue] I'm having an issue with the {product_purchased}. Please assist. Thanks!"

* [0] - [0] - [... / [Display issue] I'm having an issue with the {product_purchased}. Please assist. {product_purchased} does ...
- **`Refund request`:** [Payment issue] I'm having an issue with the {product_purchased}. Please assist.

" -name "Microsoft Surfa... / [Installation support] I'm having an issue with the {product_purchased}. Please assist.

3-3 We are in, the first...
- **`Technical issue`:** [Installation support] I'm having an issue with the {product_purchased}. Please assist. Thank you.

{product_purc... / [Product setup] I've recently set up my {product_purchased}, but it fails to connect to any available netw...

> **Note:** Step 2 EDA revealed weak correlation between `Ticket Subject`/`Ticket Description` and `Ticket Type` (plus conflicting `Ticket Type`s for identical descriptions). Do NOT blindly hard-map all records without Step 4 annotation validation.
