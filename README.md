# Robustness of Table-Level Schema Linking

**Research question:** How do changes in a natural-language question's wording affect a model's ability to retrieve the database tables used by its reference SQL?

This exploratory COMS 4705 project compares word overlap, BM25, pretrained Sentence-BERT, and a Sentence-BERT model fine-tuned on SQaLe. For each question, methods rank the tables in its database using table names and column names; foreign-key relationships are not input to these retrieval methods. We report mean per-question reference-table Recall@5, the fraction with every reference table in the top five, and paired changes across question phrasings.

## Results and code

- [Four-method test comparison (excluding exact train-text overlaps)](experiments/sqale-training/bm25/comparison_excluding_exact_overlap.csv)
- [BM25 experiment and settings](experiments/sqale-training/bm25/README.md)
- [Test protocol, leakage audit and limitations](experiments/sqale-training/TEST_REPORT.md)
- [Training code, development results and pilot notebook](experiments/sqale-training/)
- [Earlier SQaLe exploration](experiments/sqale-full/)
- [Archived cross-schema SQL translation project](archive/cross-schema-sql-translation/)

| Test phrasing | Word overlap | BM25 | Pretrained SBERT | Fine-tuned SBERT |
| --- | ---: | ---: | ---: | ---: |
| Verbose | 62.47% | 68.49% | 73.15% | 89.99% |
| Casual | 58.34% | 63.73% | 71.98% | 87.37% |
| Spelling / grammar mistakes | 58.79% | 64.69% | 71.19% | 88.09% |
| Short, ambiguous | 39.21% | 42.40% | 58.82% | 70.84% |

Figures are Recall@5 after excluding the 28 test question IDs with exact matches to training text. Variant counts differ; use paired metrics when comparing wording. Short ambiguous versus verbose changes more than length, so the observed drop cannot isolate a single cause. Evidence-supported questions include additional information and should not be treated as a tone-only change.

## Interpretation limits

The official test split was previously explored and is not an untouched final test. The official placeholder filter and an extra heading filter still left non-question headings, including some in training. Duplicate-text checks and a limited lexical near-duplicate audit found overlaps; related schemas and semantic duplicates may remain. Seven test schemas, some questions, and some variants were excluded due to parsing or filtering. SQL-derived reference tables need not be the only valid choices. BM25 was calculated using locally parsed schemas, while the saved SBERT runs used the Colab parser environment: candidate counts, reference tables, and saved top-ten names were checked, but full schema/column equality across environments was not established. Consequently these comparisons are exploratory.

The full training checkpoint, source data, and per-question scores are not stored in this GitHub repository. The included notebook is a single-shard pilot, not a validated reproduction of the larger training run. SQaLe data are available from [Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and [Schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas). See the experiment reports before citing results.
