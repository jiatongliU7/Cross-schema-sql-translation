# SQaLe question wording and table retrieval

Exploratory comparison of question phrasings using a word-overlap baseline and the existing cross-schema SBERT checkpoint. This checkpoint was trained for schema mapping, not SQaLe question-to-table retrieval; it is not the original pretrained baseline. No LLM or task-specific fine-tuning is run. The public test examples include previously inspected pilot examples, so the results are exploratory, not an untouched final benchmark.

The script reads the public SQaLe-2 `test` query and schema parquet files at `data/queries_test.parquet` and `data/schemas_test.parquet`. These files are available from the Hugging Face dataset-server `/parquet` endpoint for [queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and [schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas). Requires Python, `pyarrow`, `sqlglot`, `numpy`, `torch`, `transformers`, and a locally available model checkpoint.

```bash
python3 -m pip install numpy requests sqlglot torch transformers pyarrow
python3 experiments/sqale-full/download_data.py
# Download the pretrained model, or supply a local compatible checkpoint.
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("sentence-transformers/all-MiniLM-L6-v2", local_dir="models/pretrained-all-MiniLM-L6-v2")'
python3 experiments/sqale-full/run_full.py --model models/pretrained-all-MiniLM-L6-v2 --model-label pretrained_sbert
```

The output directory contains `predictions.jsonl.gz`, `summary.csv`, `metadata.json`, and `errors.json`. Predictions save the top 10 table names and scores, all reference table ranks, reference labels, and query-level metrics. SBERT scores are cosine similarities, not calibrated probabilities; lexical scores count shared distinct tokens and are not directly comparable to cosine scores. Ties are broken by table name. Table descriptions use table and column names only. Text is truncated to 256 tokens.

The repository contains `comparison.csv`, two `*_examples.json` files, metadata and error records. Full predictions and intermediate outputs are retained locally and are not included in GitHub. Reproduce the pretrained baseline with `--model models/pretrained-all-MiniLM-L6-v2 --model-label pretrained_sbert` after obtaining that model separately. The old mapping checkpoint is not published, so its exact scores cannot be reproduced without obtaining the weights from the team.

For the recorded exploration, the original and recovered-schema passes were merged into the local `final-existing/` and `final-pretrained/` directories. The merge was needed because the original pass omitted some schemas with malformed DDL. A fresh run with the current script uses the recovery logic directly. `merge_runs.py`, `build_comparison.py`, and `retry_schema_ids.json` document the original two-pass workflow; they require the intermediate files, which are not published.

Summary includes mean per-question Recall@5 and all-tables-in-top-5 rate for each model and phrasing. The paired columns compare each phrasing against `verbose` on exactly the same questions with both variants present. For questions requiring more than five tables, all-tables-in-top-five is impossible. Reference tables are extracted from gold SQL with SQLGlot scope traversal; failed schemas and queries are logged. Some schemas contain malformed column types; where SQLGlot falls back to a command, the script tries a basic table/column-name recovery and verifies the total table count. That fallback is heuristic and needs manual auditing; a matching count does not validate every column. A reference SQL table set is not necessarily the unique valid answer, and extraction has not been manually audited across all dialect constructs. Generated question variants can differ in meaning, so observed changes do not isolate wording causally without checking semantic equivalence. `evidence_supported` can contain additional evidence; short or ambiguous versions can omit information.

Data and model weights are not committed; the model used in the initial run is locally available at `models/spider-run-epoch1` and its SHA-256 is recorded in metadata. A different compatible local model may be passed with `--model`. Pilot test data have been inspected; freeze experimental decisions and use an independently held-out set for confirmatory claims.
