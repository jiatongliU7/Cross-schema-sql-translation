# Results

## Current: unified schema input

- [Per-variant four-method summary](unified/summary.csv)
- [Same-question paired differences and schema-cluster bootstrap intervals](unified/paired.csv)
- [Full per-question predictions, including top-ten tables and scores](unified/predictions.jsonl.gz)
- [Shared table/column schema snapshot](unified/schema_snapshot.json.gz) and [run metadata](unified/metadata.json)
- [Four inspected cases](unified/ERROR_ANALYSIS.md) and [40-case review sample](unified/review_sample.csv)
- [Unified experiment code and details](../experiments/sqale-training/unified/)

The official test set was previously inspected; these are exploratory results. The sample consists of selected declines and does not estimate error prevalence. The [fine-tuned checkpoint](../checkpoints/sqale-finetuned/) is included; the original pretrained weights are obtained separately.

## Historical results

These earlier results are retained for comparison; the current unified run above supersedes them for the main report.

- [Earlier four-method test comparison](comparison_excluding_exact_overlap.csv)
- [BM25 excluding exact overlaps](bm25_excluding_exact_overlap.csv)
- [BM25 before overlap exclusion](bm25_all.csv)
- [Development results](../experiments/sqale-training/development_summary.csv) and [original test report](../experiments/sqale-training/TEST_REPORT.md)
