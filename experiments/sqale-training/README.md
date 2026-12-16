# SQaLe table retrieval experiments

This directory contains exploratory SBERT fine-tuning and table retrieval experiments. The model was trained on 161,317 verbose questions from 8,608 schemas, with an internal schema-disjoint development split. SQL-derived tables provide imperfect reference labels.

The official test split was explored previously and is not a pristine final test. Exact train-test question overlaps and non-question placeholder headings were found; results require careful interpretation and additional cleaning. The [fine-tuned checkpoint](../../checkpoints/sqale-finetuned/) is included; raw datasets are not included. See development_summary.csv and training_metadata.json for the recorded development experiment.

The pilot notebook processes one schema shard and does not reproduce the full multi-shard run.
