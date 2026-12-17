# Robustness of Table-Level Schema Linking

A COMS 4705 NLP project studying how the wording of a natural-language question affects retrieval of the database tables used in its reference SQL. The study compares lexical retrieval and Sentence-BERT before and after task-specific fine-tuning.

**Research question:** How do different phrasings of a question affect a model's ability to identify relevant database tables?

## Task: from a question to database tables

Given a question and a database schema, rank the schema's tables by relevance. For example:

```text
Question: Which prescriptions and treatments were recorded?
Candidates: prescriptions, treatments, vet_visits, ...
Output: ranked table names and scores
Reference: table names extracted from the reference SQL
```

This is table retrieval for text-to-SQL, not SQL generation. The reference is the set of tables in the supplied SQL; another valid query may use a different set. The dataset's `relevant_tables` field is not used as the reference because it can contain tables absent from that SQL.

## Dataset and question categories

We use [SQaLe-2 Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and its companion [SQaLe-2 Schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas). Query records contain a question ID, schema ID, reference SQL, difficulty, and multiple question variants. Schema records contain the corresponding database definition. We join records by schema ID and parse schema and reference SQL to obtain candidate tables, columns, and reference tables.

The dataset supplies these **question variants**, rather than a separate classifier trained by this project:

| Variant | Intended style or information |
| --- | --- |
| `verbose` | Detailed question; used as the comparison reference and for SBERT training. |
| `evidence_supported` | Question with additional evidence; the extra information can change the task. |
| `structured` | A structured, often multi-line formulation. |
| `requirements_list` | Requirements presented as a list or compact sequence. |
| `short_ambiguous` | Shorter, potentially underspecified question. |
| `short_high_level` | Short, high-level formulation. |
| `casual` | Informal or conversational formulation. |
| `spelling_grammar_mistakes` | Formulation containing spelling or grammar errors. |

The categories come from the dataset; we do not train a model to predict the category. They are useful diagnostic groupings, but a variant may change several things at once, including content and length. Semantic equivalence is not guaranteed. In particular, `evidence_supported` can add information, and ambiguous questions can omit information.

## Data preparation and splits

| Stage | Data | Recorded size | Purpose |
| --- | --- | ---: | --- |
| Training | Official train | 161,317 questions | Fine-tune SBERT to associate questions with reference tables. |
| Test | Official test | Approximately 8,100 rows in the dataset viewer | Evaluate table retrieval on test questions. |
| Reported test results | Processed official test | 7,818 verbose or 7,020 for several other variants | Calculate results separately for each available question phrasing. |

The **161,317** count is training data, not the number of test questions in the result table. Test starts from a separate official split. The raw test count above is an approximate dataset-viewer figure, not a separately verified unfiltered count; the dataset revision was not pinned. The evaluated counts are lower because parsing, question-quality and exact train-text overlap filters removed some records, and not every phrasing was usable for every question. Different variant rows can represent different versions of the same question, so their counts should not be summed as independent questions.

1. Read the official SQaLe train query and schema data and join them by schema ID. Parse schema definitions to produce each table's name and column names, and parse each reference SQL to obtain its reference table set.
2. Filter missing or invalid verbose questions and some headings; log schema and SQL parsing failures. The filtering is imperfect and some non-question headings remain.
3. An internal schema-disjoint development split was used for development, and verbose questions from official train were used for training. A post-hoc audit of the saved full-run training IDs and development predictions found no shared question IDs or schema IDs; see the [audit report](experiments/sqale-training/audit/README.md) for the checks and limitations. The recorded full run sampled **161,317 questions from 8,608 schemas**. See [training metadata](experiments/sqale-training/training_metadata.json) and [preparation counts](experiments/sqale-training/training_preparation_counts.json).
4. Evaluate on the official test split and its available variants. Of 423 test schemas, 416 were parsed; the initial valid verbose set contained 7,846 questions. After excluding 28 question IDs whose normalized text matched a used training question, 7,818 verbose questions remained. Variant counts differ. See the [test report](experiments/sqale-training/TEST_REPORT.md) and [leakage audit](experiments/sqale-training/leakage.json).

The official test split had already been inspected during earlier exploration, so it is **not an untouched final test**. Exact-text filtering does not rule out semantic duplicates or shared schema lineage. The published preparation script and notebook are single-shard pilots and have not been validated as an end-to-end reconstruction of the full training run; see [training notes](experiments/sqale-training/README.md).

## Methods

All methods rank candidate tables within each schema using the question and the table name plus its column names. Foreign keys, table contents, and SQL are not model inputs at inference time; SQL is used to construct evaluation references.

- **Word overlap:** count shared distinct lower-case alphanumeric tokens between the question and each table description.
- **BM25:** score the question against table descriptions as documents within the schema, using `k1=1.2`, `b=0.75`, and the settings in the [BM25 README](experiments/sqale-training/bm25/README.md). BM25 does not require model training.
- **Pretrained SBERT:** encode question and table descriptions using `sentence-transformers/all-MiniLM-L6-v2`, then rank by cosine similarity.
- **Fine-tuned SBERT:** start with the same pretrained model and update it using SQaLe verbose questions. For each training question, the recorded procedure samples a reference table as a positive and a same-schema non-reference table as a negative; it optimizes their similarity scores for one epoch. A non-reference table may nevertheless be a valid alternative. The [fine-tuned checkpoint and metadata](checkpoints/sqale-finetuned/) are included; pretrained weights are obtained separately.

The predicted output is a ranking with scores, not an automatically chosen set of tables. Scores from different methods are not calibrated probabilities and should not be compared directly across methods.

## Evaluation

**Mean per-question Recall@5** is the fraction of reference tables appearing among the top five candidates, averaged across questions. For example, if a reference SQL uses two tables and one is in the top five, that question's recall is 1/2. We also report the fraction of questions for which all reference tables are in the top five. This second metric cannot be 100% on a question with more than five reference tables.

For wording analysis, paired results compare a variant with `verbose` **on the same questions where both versions are available**. Aggregate variant scores can have different question counts and should not be subtracted as though they were paired.

### Official test results: four-method comparison

Mean per-question Recall@5 after excluding the 28 exact-overlap IDs (higher is better):

| Question variant | Questions | Word overlap | BM25 | Pretrained SBERT | Fine-tuned SBERT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verbose | 7,818 | 62.46% | 68.49% | 73.15% | **89.99%** |
| Casual | 7,020 | 58.34% | 63.73% | 71.98% | **87.37%** |
| Spelling / grammar mistakes | 7,020 | 58.79% | 64.69% | 71.19% | **88.09%** |
| Short, ambiguous | 7,020 | 39.21% | 42.40% | 58.82% | **70.84%** |

### Paired wording analysis

For each method, the table reports the change in mean per-question Recall@5 from the verbose version to the indicated variant on the **same 7,020 questions**. Values are in percentage points; negative values mean performance decreased.

| Method | Casual | Spelling / grammar mistakes | Short high-level | Short ambiguous |
| --- | ---: | ---: | ---: | ---: |
| Word overlap | −4.26 | −3.82 | −6.51 | −23.39 |
| BM25 | −4.78 | −3.81 | −6.94 | −26.10 |
| Pretrained SBERT | −1.76 | −2.55 | −3.11 | −14.92 |
| Fine-tuned SBERT | −3.17 | −2.45 | −5.68 | −19.71 |

For example, fine-tuned SBERT drops from 90.54% to 70.84% for the paired short-ambiguous questions, a decrease of 19.71 percentage points (rounding applies). These changes describe dataset variants; they do not establish that tone, length, or spelling alone caused the differences. Full results for all eight variants and the all-tables metric are in the [unified summary](results/unified/summary.csv); same-question comparisons and schema-cluster bootstrap intervals are in [paired results](results/unified/paired.csv).

### Absolute performance and robustness

Fine-tuned SBERT achieves higher absolute Recall@5 than pretrained SBERT across all five reported question variants. However, the fine-tuned model experiences larger declines in three of the four comparisons against verbose questions.

| Question variant | Pretrained change (pp) | Fine-tuned change (pp) | Difference (pp) |
|---|---:|---:|---:|
| Casual | -1.76 | -3.17 | -1.41 |
| Spelling/grammar | -2.55 | -2.45 | +0.10 |
| Short high-level | -3.11 | -5.68 | -2.57 |
| Short ambiguous | -14.92 | -19.71 | -4.78 |

We calculate the difference by subtracting the pretrained change from the fine-tuned change using the unrounded values in [paired.csv](results/unified/paired.csv).

These comparisons describe the behavior of the two evaluated checkpoints. Different baseline scores and the use of one checkpoint per model limit conclusions about the general effect of fine-tuning on robustness.

All four methods were rerun on the same saved [schema snapshot](results/unified/schema_snapshot.json.gz), containing table and column names for 416 schemas. The [full predictions](results/unified/predictions.jsonl.gz) contain 57,764 question-variant records per method, including top-ten table names and scores. Inputs come from the previously processed test cohort; this is an exploratory rerun, not an untouched test. The parser has a heuristic fallback and input labels can be imperfect. See the [unified run details](experiments/sqale-training/unified/README.md) and [four inspected error cases](results/unified/ERROR_ANALYSIS.md). Earlier non-unified results are retained for history and should not be mixed with this table.

### Verbose vs. Casual: what changed in the questions?

In the **same 7,020 questions across 416 schemas**, Casual questions were slightly longer on average but shared fewer distinct tokens with table and column names. Fine-tuned SBERT's mean Recall@5 decreased from 90.54% to 87.37%.

| Original question variant | Mean tokens | Mean distinct tokens matching schema names | Mean distinct tokens matching reference-table names or columns | Fine-tuned Recall@5 |
| --- | ---: | ---: | ---: | ---: |
| Verbose | 33.26 | 6.64 | 3.81 | 90.54% |
| Casual | 34.38 | 5.44 | 3.09 | 87.37% |
| Spelling / grammar mistakes | 32.66 | 6.01 | 3.44 | 88.09% |
| Short, ambiguous | 14.09 | 2.67 | 1.34 | 70.84% |

Matches are exact lexical-token overlaps, not a measure of semantic similarity. The reference-table vocabulary uses the SQL answer for analysis only; it is not a model input. For fine-tuned SBERT, the Casual variant had lower recall on 645 questions, the same recall on 6,183, and higher recall on 192. These original variants can change vocabulary, register, length, and information together, so the association does not establish a cause.

#### Which wording changes accompanied lower recall?

The 7,020 Verbose–Casual pairs were grouped by the change in the number of distinct question tokens exactly matching reference-table names or columns. For fine-tuned SBERT:

| Change in reference-vocabulary matches | Question pairs | Mean Recall@5 change: Casual − Verbose |
| --- | ---: | ---: |
| Fewer matching tokens | 3,200 | −4.60 percentage points |
| Same number of matching tokens | 3,499 | −1.97 percentage points |
| More matching tokens | 321 | −2.02 percentage points |

The groups have different starting scores and question types. The observation is an association, not evidence that the matching count alone caused the difference. Among equal-length pairs the fewer-match group also declined more; using a share of matching tokens instead of a count weakened the pattern. See the [full analysis and robustness checks](results/unified/verbose_casual/WORDING.md).

One illustrative example asks for locations associated with the event named “Summer Conference Summit.” Its Casual version omits the word “event,” and fine-tuned SBERT retrieves one of three reference tables instead of three. In a separate edit of the Casual question, adding “event named” restores all three tables to the top five. This example motivates further investigation; it cannot estimate the general cause of the dataset-level gap. See [the example and stored rankings](results/unified/verbose_casual/example_E12.json).

### Study workflow and review status

1. Analyze 7,020 paired questions and measure length and lexical overlap.
2. Use observed patterns and examples to motivate a hypothesis about entity cues.
3. Test selected edits on 120 questions, then a crossed design on 40 questions with eight wording combinations each.
4. **Pending:** have independent reviewers assess meaning preservation and distinguish insufficient information, retrieval failure, and uncertain cases. The [review protocol](results/unified/verbose_casual/REVIEW.md) and [review template](results/unified/verbose_casual/failure_review_template.csv) are prepared; reviewed scores and reviewer agreement have not yet been reported.

### Exploratory single-edit results

The following results start from one reference question per example and change one phrase. They report the fine-tuned SBERT change in Recall@5, in percentage points. Sample sizes differ by edit type; these estimates should not be mixed with the crossed analysis below.

| Single edit | Questions | Recall@5 change |
| --- | ---: | ---: |
| Greeting: Hello → Hey | 120 | −0.42 |
| Replace the request verb | 120 | −0.42 |
| Replace an entity noun with a near-synonym | 12 | −5.56 |
| Rephrase a relation | 40 | 0.00 |
| Rephrase a threshold | 40 | +1.25 |
| Remove “For this task,” | 120 | +0.83 |
| Generalize an entity noun | 40 | −7.92 |
| Remove the three-word entity description | 40 | −16.67 |

These are selected sentence patterns, and the edits have not yet undergone independent human review. A zero change in Recall@5 does not mean rankings or understanding were unchanged. Intervals and results for the other methods are in the [single-edit report](results/unified/verbose_casual/README.md#3-what-happens-when-we-edit-one-phrase-in-the-source-sentence).

### Exploratory controlled edits

A follow-up selected **120 questions from 120 schemas** for targeted edits. In a crossed comparison on the 40 entity-pattern questions, each question had eight combinations of greeting, request verb, and whether the entity description was present. The table reports average change in Recall@5 from removing the entity description, holding the other two factors fixed and averaging over their settings.

| Method | Entity-description removal: change in Recall@5 |
| --- | ---: |
| Word overlap | −6.67 percentage points |
| BM25 | −8.75 percentage points |
| Pretrained SBERT | −9.58 percentage points |
| Fine-tuned SBERT | −12.92 percentage points |

This removal can make a question ambiguous, so a lower score may reflect missing information as well as retrieval behavior. These results apply to the selected patterns and do not estimate how much entity descriptions caused the original Verbose–Casual gap. The edits and alternative answers **still await independent human review**; the test split and several follow-up analyses were previously explored.

- [Full wording analysis, definitions, and examples](results/unified/verbose_casual/WORDING.md)
- [Controlled edits, intervals, and limitations](results/unified/verbose_casual/README.md)
- [Human review protocol](results/unified/verbose_casual/REVIEW.md)
- [Experiment code and reproduction guide](experiments/sqale-training/unified/verbose_casual/README.md)

## Repository guide

```text
checkpoints/                  Fine-tuned SBERT model and metadata
data/                         Dataset source and preparation guide
results/                      Unified test results, predictions and snapshot
  unified/                    Current four-method evaluation and paired analysis
experiments/
  sqale-training/             Training and development/test evaluation code and reports
    bm25/                    BM25 code and experiment settings
    unified/                 Shared-input evaluation and analysis scripts
  sqale-full/                Earlier full SQaLe exploration
  sqale-pilot/               Initial small feasibility experiment
archive/
  cross-schema-sql-translation/  Previous SQL translation project
```

- [Fine-tuned SBERT checkpoint](checkpoints/sqale-finetuned/)
- [Dataset guide](data/)
- [Current unified results and paired analysis](results/unified/)
- [Full predictions](results/unified/predictions.jsonl.gz) and [schema snapshot](results/unified/schema_snapshot.json.gz)
- [Four manually inspected error cases](results/unified/ERROR_ANALYSIS.md) and [40-case review sample](results/unified/review_sample.csv)
- [Unified evaluation code](experiments/sqale-training/unified/)
- [Historical results](results/)
- [BM25 code and settings](experiments/sqale-training/bm25/)
- [Training code, metadata and development results](experiments/sqale-training/)
- [Test protocol, leakage audit and limitations](experiments/sqale-training/TEST_REPORT.md)
- [Training/development separation and four-method test-input audit](experiments/sqale-training/audit/README.md)
- [Earlier SQaLe exploration](experiments/sqale-full/)
- [Previous SQL translation project](archive/cross-schema-sql-translation/)

These are actual folders and files in the repository; the links above are shortcuts. The fine-tuned checkpoint, unified run’s per-question predictions and schema snapshot are included in GitHub. The source datasets and original pretrained weights are not included. See the linked experiment READMEs for dependencies and commands; rerunning the neural models also requires the pretrained model files, and reproducing training requires raw data and a verified full-data preparation workflow.

## Limitations and next steps

Reference-SQL tables are imperfect labels, schema recovery is heuristic, some placeholder text remains, near-duplicate detection is incomplete, and variants may differ in meaning. Manually inspect a sample of errors and question pairs before making causal claims; freeze the protocol and use a genuinely uninspected evaluation set for confirmatory results. Results should be interpreted alongside model size, architecture, inputs, and compute, especially if an LLM baseline is added.
