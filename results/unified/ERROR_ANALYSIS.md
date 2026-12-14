# Initial qualitative error analysis

We inspected one example from each of four question variants. These examples were drawn from a deterministic, schema-diverse sample of questions on which fine-tuned SBERT's Recall@5 declined relative to the paired verbose question. This is a selected sample of failures, not an estimate of error frequencies. The other 36 examples in `review_sample.csv` are unannotated and available for further human review. We inspected question texts, SQL and reference-table columns; we did not execute alternative SQL or verify that alternative table selections are sufficient.

## Casual: product table omitted

- Question ID: `schema_002486_s2_q0_0892633212`.
- Verbose asks for an average client rating for a **product** and reviews with a comment; the casual version asks for an average client rating for the named item and commented reviews, without the word “product.”
- Reference SQL joins `client_reviews` to `productos` using `product_id` and filters `productos.nombre`. Verbose top five included both tables; casual top five contained `client_reviews` but omitted `productos` (recall 1.0 to 0.5).
- The omission of “product” is a plausible contributing difference, but this single observation cannot establish causality. The phrase changes more than tone. The reference SQL uses the product table; the validity of another selection has not been checked.

## Spelling / grammar: view table omitted with other wording changes

- Question ID: `schema_006130_s3_q3_10bbc45481`.
- Verbose asks for users who **have viewed** an article and have a suggested follow relationship; the variant says users who **saw** it and uses “greater then” instead of “greater than.”
- Reference tables: `PageView`, `SuggestedFollow`, `User`. Verbose retrieved all three in its top five; the variant missed `PageView` (recall 1.0 to 2/3).
- The variant changes a verb as well as grammar. We cannot tell from this pair whether the spelling/grammar change, the verb change, or another difference caused the decline.

## Short ambiguous: reference table name omitted

- Question ID: `schema_013801_s1_q7_ea36bf3c3d`.
- Verbose explicitly asks for notification titles and contents from `cms_others` and dates in `sub_category`. The short variant says “Link notification details to category dates for daily tracking.”
- Reference SQL uses `cms_others` and `sub_category`. The verbose top five contains both; the short variant omits `cms_others` and ranks a table named `notification` first (recall 1.0 to 0.5).
- The shorter version omits the explicit source-table name. A different table might sound plausible, but whether it supports the requested query has not been established. This case cannot separate length from information loss or label ambiguity.

## Short high-level: toggle log omitted

- Question ID: `schema_017144_s3_q5_8251ed248c`.
- Verbose asks for feature flags toggled by user 6 and the last status-change timestamp; the short version asks for flags modified by that user and the last-change timestamp.
- Reference SQL joins `ACT_ID_FEATURE_FLAG` and `ACT_ID_FF_TOGGLE_LOG`. The verbose top five includes both; the short top five includes the flag table but omits the log (recall 1.0 to 0.5).
- The table name and columns identify the log as relevant to the reference SQL. “Toggled” versus “modified” may be a useful lexical distinction to inspect, but no isolated causal effect is established.

## Recommended next annotation step

Review the remaining 36 sampled cases independently and record the observed wording changes, whether the reference table is necessary, and whether the alternative selected tables could support a valid query. Add actual SQL execution or schema/data checks where available; do not infer alternative validity from table names alone. To estimate error-type prevalence, use a separately defined representative sample with a documented sampling denominator.
