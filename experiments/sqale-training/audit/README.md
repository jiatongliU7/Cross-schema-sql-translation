# Local audit of training/development separation and test inputs

Run `python3 experiments/sqale-training/audit/check_inputs.py` from the workspace. It requires `pyarrow` and the local artifacts named in the script. Output: `audit_results.json`. The source data and original prediction files required by this audit are not included in GitHub. The [fine-tuned checkpoint](../../../checkpoints/sqale-finetuned/) and [unified rerun predictions](../../../results/unified/predictions.jsonl.gz) are included.

## Training versus development

The full training run saved 161,317 unique training question IDs. Development predictions contain 2,757 unique question IDs from 110 schema IDs. There are zero common question IDs. The saved split lists 8,635 training schema IDs and 110 development IDs, with no intersection. The 8,608 training schema IDs extracted from the saved training question IDs have zero overlap with development prediction schema IDs. All parsed training schema IDs and development prediction schema IDs are in their respective saved split sets.

The locally saved official train query parquet contains the verbose texts for all 161,317 saved training IDs and all 2,757 development IDs. After lowercase and whitespace normalization, zero development verbose texts exactly matched a training verbose text. This does not rule out paraphrases, shared schema lineage, or duplicates under a more elaborate normalization. Training schema IDs were inferred from the question ID format, not independently logged per training example. The saved records support the stated separation, subject to trust in the records and checkpoint provenance.

## Test input comparison

Each of the four methods has 57,982 unique `(question_id, variant)` records, with no missing or duplicate keys relative to word overlap. On every matched record, schema ID, question text, reference table list, and candidate count agree. These counts are for all processed test variants before the 28-ID exact training-overlap exclusion. BM25 records copy those fields from the prior word-overlap predictions, so their agreement confirms record alignment, not independent schema reconstruction.

Predictions contain only top-ten candidate names, not a snapshot of the complete candidate table sets or column descriptions. Equal candidate counts do not prove identical sets or table text. BM25 reparsed schemas locally; the original SBERT runs were produced in an earlier Colab environment without pinned SQL parser versions. Therefore exact equality of full candidate sets and column descriptions remains unverified. We cannot certify complete input equivalence from these files alone. To establish it, recover the original parsed schema snapshots and compare full table and column names, or freeze an environment and rerun all methods on a shared schema snapshot.
