# Controlled edits for Verbose and Casual questions

[Findings and examples](../../../../results/unified/verbose_casual/README.md) · [Human review](../../../../results/unified/verbose_casual/REVIEW.md) · [Team evaluation](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/experiments/sqale-training/unified/README.md)

This experiment measures how small wording changes affect **table Recall@5**. It uses the team's fixed SQaLe-2 retrievers. The scripts perform inference only. Reviewers have yet to validate the intended meaning of the edits.

## Quick check

The commands run from the repository root. The same paths work in an extracted copy that contains the two new directories. The audit needs only the Python standard library. The analysis scripts need NumPy. The figure also needs Matplotlib.

```sh
C=experiments/sqale-training/unified/verbose_casual
D=results/unified/verbose_casual
W=work/verbose_casual

python3 "$C/audit.py" --reports
python3 "$C/wording.py"
python3 "$C/summarize.py"
python3 "$C/crossed.py"
python3 "$C/figure.py"
```

The audit regenerates the edit definitions and checks 6,636 rankings. It independently derives the 72 paired means and 12 crossed main effects from top-five membership. Python assertions must be enabled. The wording script writes to `work/verbose_casual/wording/`. The controlled analyses and figure use `work/verbose_casual/summary/`. They leave the published data and review files unchanged.

The full run used Python 3.12, NumPy 2.2.6, PyTorch 2.6.0, Transformers 4.49.0 and DuckDB 2.0.1. Matplotlib 3.10.0 rendered the figure separately. A fresh Python 3.12 environment can install the full set with `python3 -m pip install -r "$C/requirements.txt"`. The cached analysis requires no weights or raw Parquet file.

## Original wording before controlled edits

The [wording analysis](../../../../results/unified/verbose_casual/WORDING.md) uses all 7,020 questions with all four original variants across 416 schemas. The command above reads the compact feature cache and writes three CSV files under `work/verbose_casual/wording/`. That step needs NumPy only. It does not call a model or change the controlled sample.

The command below rebuilds the cache from the team's existing `predictions.jsonl.gz`, `schema_snapshot.json.gz` and `paired.csv`. It checks the paired means, sample sizes and lower, tied and higher counts against all 12 reported comparisons. A different input directory can be specified with `--unified`.

```sh
python3 "$C/wording.py" --rebuild --out "$W/wording_rebuilt"
```

The four labels match the dataset keys. The cache contains one JSON line per question with schema ID, length, vocabulary counts, opening markers and recalls for each variant. The script resamples whole schemas for these comparisons. The controlled sample below has one question per schema.

## 1. Draw questions and create the edits

The team tested 7,020 questions with both a Verbose and a Casual version across 416 schemas. We took the text and SQL-derived gold table IDs from the [unified predictions](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/predictions.jsonl.gz). We verified the sampled IDs, schemas and question texts against the SQaLe-2 Queries test Parquet. We used the SQL for labels and screening only. No score determined eligibility.

1. We removed 73 schemas previously seen in the team's 40-case review and an earlier 35-question pilot. The [exclusion list](excluded_schemas.json) freezes those 38 plus 35 schema IDs. We required more than five candidate tables and one to five gold tables. These filters left 5,169 pairs across 330 schemas.
2. We selected Verbose requests starting with *Find*, *Retrieve*, *List*, *Identify*, *Show* or *Calculate*. They had 10–90 whitespace-delimited words and ended with a period. We excluded line breaks, backticks and apparent multi-sentence forms. These rules left 2,992 pairs across 320 schemas.
3. We formed the following pools in order. [sample.py](sample.py) specifies the exact patterns, including checks for overt table or join wording. The pool counts can overlap. The final draw cannot reuse a schema.

| Order | Required pattern | Eligible pairs | Eligible schemas | Selected |
|---|---|---:|---:|---:|
| T | One *greater than N* and a corresponding numeric greater-than pattern in the SQL | 56 | 47 | 40 |
| E | One *the + noun + named/titled/called* before a quoted name | 88 | 68 | 40 |
| R | One *associated with* and at least two gold tables | 160 | 113 | 40 |

4. Python's seeded generator sampled 40 unused schemas per pool, then one random question per selected schema. We sorted the IDs and fixed seed 4705. The equal quotas make the exercise manageable. They do not reproduce the natural frequency of each pattern.

The [question index](../../../../results/unified/verbose_casual/questions.csv) gives the original wording and SQL. Each line of [sample.jsonl](../../../../results/unified/verbose_casual/sample.jsonl) also contains a `versions` dictionary. Each `contrasts` entry names the starting version, edited version and intended edit class. The intent is a design assumption until reviewers confirm it.

## 2. Run the four frozen methods

Each candidate description contains its table name and column names. Word overlap counts shared distinct tokens. BM25 uses schema-local document frequencies with k1 = 1.2 and b = 0.75. Both lexical methods use lowercase alphanumeric tokens. The pretrained and fine-tuned MiniLM encoders use masked mean pooling and normalized cosine similarity. They process up to 256 WordPiece tokens. The longest question had 94 tokens including special tokens. The rankers use the table name to break score ties.

The team's [run metadata](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/metadata.json) identifies the checkpoints and snapshot. For full inference the script uses the team's existing files under `results/unified/` and the [fine-tuned model](https://github.com/jiatongliU7/schema-linking-robustness/tree/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/checkpoints/sqale-finetuned). The pretrained model must be available locally in `models/pretrained-all-MiniLM-L6-v2/` or passed with `--pretrained`. Each checkpoint needs its tokenizer, configuration and `model.safetensors`. The evaluator checks both weight hashes and the canonical schema hash. It also checks the ordered top five, all gold ranks and Recall@5 for 120 × 2 × 4 = 960 original records. All three checks matched on all 960 records.

```sh
python3 "$C/evaluate.py" --out "$W/rerun"
python3 "$C/audit.py" --data "$W/rerun"
python3 "$C/summarize.py" --data "$W/rerun" --out "$W/rerun"
python3 "$C/crossed.py" --data "$W/rerun" --out "$W/rerun"
python3 "$C/example.py" --data "$W/rerun" --out "$W/examples"
```

The commands above reuse the frozen sample. The optional commands below also reproduce the sampling step. The user supplies the official test Parquet path in `SQALE_TEST_PARQUET`. The original upstream revision was not pinned. A changed snapshot may yield a different sample.

```sh
python3 "$C/sample.py" --parquet "$SQALE_TEST_PARQUET" --out "$W/resampled"
cmp "$D/sample.jsonl" "$W/resampled/sample.jsonl"
python3 "$C/evaluate.py" --sample "$W/resampled" --out "$W/resampled"
```

The scripts accept `--unified` for a separate folder containing the original team inputs. Both inference scripts accept `--pretrained` and `--finetuned`. No script downloads a model, uses an API or uploads results.

## 3. Interpret the edits

- **Register.** We strip the leading request from the Casual text and keep its body. The greeting and modal pairs preserve both token counts. Adding *please* increases length. The `natural_hey` probe compares no greeting with the original *Hey* on 52 questions.
- **Lexical semantics.** The request-verb pairs change only the first Verbose verb. The noun probe changes one entity word on 12 questions. The `noun_vs_generic` and `noun_vs_drop` comparisons use that same subset. Singular near-synonyms can still shift the intended role.
- **Entity information.** The deletion removes three words, including the article and naming construction. Fifteen questions still mention the same noun elsewhere. The generic replacement uses *person* or *one* and matches both word and WordPiece counts. It can weaken the referent or sound awkward.
- **Length.** The preface control removes *For this task,* from a longer prompt. The equal-word-count comparison places that preface in a question with the entity description removed. The comma adds one WordPiece and position changes. This contrast does not isolate an exact token-length effect.
- **Relations and conditions.** We keep the arguments in place for *associated with* → *linked to*. We preserve the strict threshold for *greater than* → *more than*. The `opposite` edit reverses the inequality. We evaluate that change separately because it alters the request.
- **Restoration.** We specified seven individual edits to original Casual questions. The model already had full recall on six. These examples cannot establish the prevalence of omissions.

## 4. Compute paired changes

For each question, Recall@5 equals the number of distinct gold tables in the top five divided by the number of distinct gold tables. The estimate is 100 times the mean of edited recall minus baseline recall. Negative values indicate lower coverage. The table reference stays fixed, including when the edit removes necessary information.

Each entity question has eight additional combinations. The version key uses `h/y` for Hello/Hey, `v/s` for original/alternate verb and `k/d` for keep/drop. For instance, `hvk` and `hvd` differ only in the entity description. We average four matched edges for each factor within a question, then average over 40 questions. The crossed output also gives paired differences between effects, two interactions and the separate equal-word-count check. The observations are the 40 questions, not the 320 versions.

For the controlled sample, each interval uses the 2.5th and 97.5th percentiles of 10,000 paired bootstrap draws with seed 4705. Each question has a unique schema. All methods use identical draws within a comparison. Intervals reflect sampling variation only. The team already explored the test split. Follow-up checks were exploratory and had no multiple-comparison adjustment.

## 5. Inspect and review

| Output under `results/unified/verbose_casual/` | Contents |
|---|---|
| `rankings.jsonl.gz` | Each of 1,659 records identifies a case and version, token lengths and all four ordered top-five lists, gold ranks and fractional recall. Some versions share text. |
| `summary.csv`, `crossed.csv` | Each row gives an estimate for one comparison and method. The columns ending in `_pct` give percentages. The columns ending in `_pp` give percentage points. |
| `summary.json`, `crossed.json` | The files preserve unrounded estimates and intervals. In the single-edit JSON, before and after are fractions. Additional fields measure the fine-tuned versus pretrained change and losses among initially complete results. |
| `example_E02.json`, `example_E12.json` | The files show wording and ranks for two illustrative cases. Their extra variants do not contribute to the main estimates. |
| `blind_review.md`, `failure_review_template.csv` | The independent review starts with wording. The later evidence review has one row per newly missed table in nine core comparisons. |

The [review protocol](../../../../results/unified/verbose_casual/REVIEW.md) explains how reviewers can save decisions and compute an additional summary. The commands below regenerate the blank review materials in a fresh directory.

```sh
python3 "$C/audit.py" --export "$W/templates"
python3 "$C/review.py" preview --out "$W/templates"
```

[Source record and checksums](inputs.json) · [Dataset attribution](../../../../results/unified/verbose_casual/DATA_ATTRIBUTION.md)
