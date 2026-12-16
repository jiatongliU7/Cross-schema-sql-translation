# Unified test re-evaluation and paired wording analysis

Four methods consume one shared, saved schema snapshot of table names and column names. Questions and SQL-derived gold tables use the prior processed test cohort, with 28 exact train-text overlap question IDs excluded. No model training occurs. Scores use top-5 retrieval; the [full predictions](../../../results/unified/predictions.jsonl.gz) include the top ten tables and scores for all four methods. The official test split was previously explored, and the reference SQL may not be the only valid answer.

## Files and rerunning

- [Summary](../../../results/unified/summary.csv), [paired results](../../../results/unified/paired.csv), [qualitative analysis](../../../results/unified/ERROR_ANALYSIS.md), [40-case review sample](../../../results/unified/review_sample.csv).
- [Shared schema snapshot](../../../results/unified/schema_snapshot.json.gz) and [run metadata and hashes](../../../results/unified/metadata.json).
- `run.py` uses the published snapshot and predictions as inputs by default; `--snapshot` and `--predictions` override their paths. The fine-tuned checkpoint defaults to `checkpoints/sqale-finetuned`; pass `--pretrained` to a local pretrained model directory. Either path can be overridden with `--pretrained` and `--finetuned`. The pretrained weights are not included. The default output is `work/unified-run/`, avoiding overwriting published results.
- `analyze.py --input /path/to/run-output` generates summaries and a fresh review sample in that output directory. It overwrites those generated files; do not point it at manually annotated copies you wish to preserve.

Example (requires Python packages PyTorch, Transformers, NumPy, PyArrow and SQLGlot, plus the pretrained model files and the included fine-tuned checkpoint):

```bash
python3 experiments/sqale-training/unified/run.py --pretrained /path/to/pretrained
python3 experiments/sqale-training/unified/analyze.py --input work/unified-run
```

Add `--max-schemas 2` for a smoke test. The original run parsed source schemas with SQLGlot 30.7.0; subsequent runs use the saved snapshot. Its heuristic parser fallback and table-count checks do not guarantee correctness for every recovered column. The model and canonical sorted-JSON snapshot hashes, version numbers, and other settings are recorded in metadata. The original run script was adapted to consume the published snapshot and prediction inputs after the run; the recorded results are from the original full evaluation, and the adapted path is smoke-tested separately.

`paired.csv` compares each variant with verbose on the same question IDs and reports 95% percentile bootstrap intervals resampling schemas (1,000 resamples, seed 42). Variants may differ in content or meaning, so paired changes are descriptive, not isolated causal effects. The 40-case sample selects declines for fine-tuned SBERT and is not a prevalence sample. Four cases were inspected; the others are not annotated.

The SQaLe-derived questions and schemas are from TRL Lab's [Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and [Schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas), both dataset cards list MIT; see [dataset attribution](../../../results/unified/DATA_ATTRIBUTION.md).
