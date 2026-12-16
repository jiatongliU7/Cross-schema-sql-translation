# BM25 table retrieval baseline

BM25 scores each table as a document consisting of its name and column names, independently within its schema. Tokens are lower-case `[a-z0-9]+`, matching the previous word-overlap preprocessing; underscores split tokens. The query uses unique tokens. We use BM25 with `k1=1.2`, `b=0.75`, and nonnegative IDF `log(1+(N-df+0.5)/(df+0.5))`. Scores are ranked descending, with table name as tie-breaker. Parameters were chosen as standard defaults, not tuned on test.

[`bm25_all.csv`](../../../results/bm25_all.csv) reports the previously parsed/filtered official test; [`bm25_excluding_exact_overlap.csv`](../../../results/bm25_excluding_exact_overlap.csv) excludes all variants for the 28 IDs identified by the exact-text audit. [`comparison_excluding_exact_overlap.csv`](../../../results/comparison_excluding_exact_overlap.csv) combines this with the existing three-method results. `run_bm25.py` saves top-ten names/scores to a gzipped JSONL file. It verifies schema candidate count and checks that every recorded top-ten and reference table is present; it does not verify equality of all schema descriptions to those used in the earlier cloud run. SQL parser versions were not pinned.

Re-run from the repository root with Python and dependencies including `pyarrow`, `sqlglot`, `torch`, and `transformers`:

```bash
python experiments/sqale-training/bm25/run_bm25.py \
  --schemas /path/to/schemas_test.parquet \
  --predictions /path/to/previous_predictions.jsonl.gz \
  --leakage experiments/sqale-training/leakage.json \
  --output /path/to/output
```

The prior predictions used by this historical BM25 script are not included. The [fine-tuned checkpoint](../../../checkpoints/sqale-finetuned/) and [unified rerun predictions](../../../results/unified/predictions.jsonl.gz) are available. The official test has been explored before and is not a pristine held-out evaluation. Filters still admit some non-question headings, near duplicates may remain, and references are derived from SQL. See [the test report](../TEST_REPORT.md).
