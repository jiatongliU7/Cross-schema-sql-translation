# Human review protocol

**Status: pending.** The files contain model predictions, proposed edits and blank judgment fields. No human agreement or reviewed scores are available yet.

## First pass: wording only

Two reviewers work independently. The [12-case exercise](blind_review.md) lets each reviewer compare A with B, C and D separately. The [review script](../../../experiments/sqale-training/unified/verbose_casual/review.py) can present individual pairs without showing the model, SQL, table ranks or scores. It keeps A as the reference and B as the edit. Reviewers who have already seen the results should disclose that exposure.

Each reviewer checks the requested outputs, named objects, relationship direction, filters, numbers, units, grouping and ordering. The reviewer records a reason for each decision. An abbreviation or near-synonym may change the meaning in a particular schema.

| Label | Decision |
|---|---|
| `same` | Both questions are natural and ask for the same answer. |
| `ambiguous` | The edit leaves an object, link or requested field underspecified. |
| `changed` | The edit asks for a different output, relationship or condition. |
| `uncertain` | The reviewer lacks enough evidence to decide. |
| `unnatural` | The edit is awkward enough to compromise the comparison. |

Both reviewers should review the same pairs. They should record coverage and initial agreement before resolving differences. The filtered analysis accepts only agreed `same` pairs from intended preservation and length-control comparisons. The team can document adjudicated additions separately. The original, deletion, restoration and meaning-change results remain available as separate analyses.

## Second pass: table evidence

The [review template](failure_review_template.csv) contains 172 records for nine comparisons. Each row represents one **newly missed reference table** for one question, one edit and one method. The row count is not the number of failed questions. A recovered table can offset the lost table in Recall@5.

The template covers `natural`, `verb`, `noun`, `greeting`, `modal`, `relation`, `threshold`, `entity_drop` and `entity_generic`. A table appears when it belonged to the reference SQL and the baseline top five, then fell outside the edited top five. The reviewer joins by `id` or by question ID and schema ID. The fields `base` and `edit` refer to keys under `versions` in [sample.jsonl](sample.jsonl).

Each reviewer checks the [original question and SQL](questions.csv), the candidate columns in the [shared snapshot](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/schema_snapshot.json.gz), and the stored ranks. The team should keep a personal copy of the template in a local work directory.

| Field | Suggested values and evidence |
|---|---|
| `failure_source` | The reviewer uses `insufficient_information` if an essential cue or request is missing. The reviewer uses `retrieval_failure` if the edited request still clearly requires the missed table. The reviewer uses `uncertain` when the schema or wording leaves multiple interpretations. |
| `alternative_validity` | The reviewer records `plausible`, `unlikely` or `uncertain`. Table names alone do not prove that a different query would return the same answer. |
| `evidence` | The reviewer identifies the missing cue, the relevant columns or join, and the information an alternative would need. |

The original reference set and Recall@5 stay fixed. The team should report uncertain cases separately and keep reviewer judgments apart from model predictions.

## Local commands

The following commands run from the repository root. Each reviewer uses a different file and can resume a session. The reviewer can exit at a label prompt with `q`.

```sh
C=experiments/sqale-training/unified/verbose_casual
W=work/verbose_casual/review
python3 "$C/review.py" label "$W/a.jsonl" noun verb greeting modal politeness shorten relation threshold --seed 4705
python3 "$C/review.py" label "$W/b.jsonl" noun verb greeting modal politeness shorten relation threshold --seed 4706
python3 "$C/review.py" compare "$W/a.jsonl" "$W/b.jsonl" "$W/approved.json"
python3 "$C/summarize.py" --approved "$W/approved.json" --out "$W"
```

The first two commands belong to different reviewers. The comparison command creates a new approval file and refuses to overwrite one. The last command requires at least one approved pair. It writes `reviewed_summary.csv` and `reviewed_summary.json` in the work directory. The team can use the same labeling tool for omissions and original pairs by passing `natural entity_drop entity_generic casual_restore`. These judgments do not enter the preservation filter. The eight-version analysis still uses all 40 complete blocks.
