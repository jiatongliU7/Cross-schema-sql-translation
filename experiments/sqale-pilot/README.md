# SQaLe table retrieval pilot

This is an exploratory feasibility and timing check, not a benchmark result. It ranks tables for a natural-language question using word overlap and an existing Sentence-BERT schema-matching checkpoint. It does not generate SQL or train a model for this task.

## Data and evaluation

The script fetches the first 30 query rows and first schema row from the **public test split** of [SQaLe-2 Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and [SQaLe-2 Schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas) using the Hugging Face dataset server. It takes up to 10 matching questions with both `verbose` and `spelling_grammar_mistakes` variants. The published example contains 10 questions, two variants and 95 candidate tables from `schema_001147`.

SQLGlot extracts reference table names from the reference SQL; the pilot checks that they exist in the parsed schema. These are reference-SQL tables, not necessarily the only valid answer. The dataset's `relevant_tables` field can include tables absent from the reference SQL and is not used as the gold label. Complex SQL, CTE handling and the equivalence of phrasing variants need additional validation before a formal study. The data involve generated questions and rewrites.

For each method and phrasing, the report includes mean per-question Recall@5 and the fraction of questions with all reference tables in the top five. Word overlap counts shared lowercase alphanumeric tokens in the question and the table name plus column names. The neural method uses normalized mean-pooled model embeddings and cosine similarity, with table name plus column names as table text. The same candidate tables are used for both methods.

## Reproduce

Requires Python 3.11, internet access for the dataset API, and `numpy`, `requests`, `sqlglot`, `torch` and `transformers`. Install them in a virtual environment, then run from the repository root:

```bash
python -m pip install numpy requests sqlglot torch transformers
python experiments/sqale-pilot/run_pilot.py --model /path/to/checkpoint
```

The reported experiment used `models/spider-run-epoch1`, a local checkpoint previously fine-tuned for cross-schema matching from `all-MiniLM-L6-v2` (608 pairs, one epoch). **The checkpoint is not included in this repository.** Obtain it from its owner to reproduce those exact weights. The script accepts a local checkpoint path or a Hugging Face model ID; for example `--model sentence-transformers/all-MiniLM-L6-v2` runs a different pretrained baseline and will download its weights. The script implements the mean pooling and L2 normalization used by the original checkpoint directly with Transformers; `sentence-transformers` is not required for inference.

The script writes `results.local.json` by default so it does not overwrite the checked-in `results.json`. API data and row order may change, and timings vary by hardware and network. Model outputs may vary with dependency versions. The checked-in results are a historical snapshot and do not include model weights or a locked environment.

## Limitations

- Only one database and 10 questions were used. Do not generalize the scores or compare them to a full test-set result.
- Because these test examples have been inspected, treat them as exploratory; reserve uninspected test examples for the final evaluation.
- The neural checkpoint was trained for a different task, not on SQaLe question-to-table pairs. No new fine-tuning or LLM baseline was run.
- The script measures stages separately on CPU; its timing excludes Python startup and does not estimate full-dataset training, download, or LLM costs.
- `results.json` includes question text and predictions from the public dataset for inspection. Check the dataset license and version for subsequent reuse.
