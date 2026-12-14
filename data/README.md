# Data

The experiments use the [SQaLe-2 Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and [SQaLe-2 Schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas) datasets. Raw data and prepared data files are not included in this repository.

The project uses the official training split for model training and an internal schema-disjoint development split, and the official test split for exploratory evaluation. It extracts reference table names from reference SQL, rather than taking the dataset's `relevant_tables` field as ground truth. See the [main README](../README.md) for the data pipeline, question variants, filtering, and limitations, and the [test report](../experiments/sqale-training/TEST_REPORT.md) for the audit.

The published pilot preparation script reads only one schema shard; it is not a validated reconstruction of the full training run. See [training notes](../experiments/sqale-training/README.md).
