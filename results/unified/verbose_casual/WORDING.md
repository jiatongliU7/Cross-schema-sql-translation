# What changes when a question becomes casual?

**The Casual version was longer in 58.7% of pairs.** It also shared fewer distinct words with table and column names on average. The original pairs suggest a role for the words that identify the requested information. We tested this hypothesis separately with [controlled edits](README.md).

## The original questions

SQaLe-2 supplies the wording categories. We matched the four variants on the same 7,020 question IDs across 416 schemas. We kept each question's reference SQL and candidate schema fixed. We excluded the 798 additional Verbose records that lack these three alternatives in the team's evaluation.

| Dataset wording | Mean tokens | Median tokens | Mean schema matches | Mean reference matches | Fine-tuned Recall@5 |
|---|---:|---:|---:|---:|---:|
| Verbose | 33.26 | 31 | 6.64 | 3.81 | 90.54% |
| Casual | 34.38 | 33 | 5.44 | 3.09 | 87.37% |
| Spelling / grammar mistakes | 32.66 | 31 | 6.01 | 3.44 | 88.09% |
| Short, ambiguous | 14.09 | 13 | 2.67 | 1.34 | 70.84% |

The Casual version often adds conversational framing. After an optional initial *Hey*, 6,312 Casual texts (89.91%) started with *Can you* or *Could you*. Only two Verbose texts did. Spelling and grammar variants had a similar mean length to Verbose but fewer exact matches. Short, ambiguous questions had fewer tokens and the fewest reference matches. These labels describe bundles of changes. A spelling variant can also rephrase a request.

**Length.** We use the team's lexical tokenizer. It lowercases text and extracts each `[a-z0-9]+` sequence. Length includes repeated tokens. Underscores split identifiers, so `event_location` contributes *event* and *location*. We do not split CamelCase or merge singulars and plurals. These counts differ from SBERT WordPieces.

**Lexical overlap.** We count distinct tokens shared by a question and a vocabulary of table names and column names. We compute this once for the entire candidate schema and once for the tables in the reference SQL, including all of their columns. A word appearing in several names counts once. The latter measure uses the answer key only for analysis. No model receives this feature or the reference SQL.

We also divide each count by the number of distinct question tokens, then average the per-question shares. The mean full-schema share changed from 25.56% to 18.50%. The mean reference share changed from 14.82% to 10.66%. An extra greeting can lower a share even when the original matches remain. Counts and shares capture different properties.

## Two contrasting pairs

These examples illustrate patterns in the original data. We chose them for clarity. The aggregate results include all matched pairs.

### E02 · A paraphrase with stable recall

**Verbose**  
Find the names of all tasks that belong to the job named 'Backup_DDL_Statements_Beta' and have already been marked as completed.

**Casual**  
Could you grab the names of all the tasks that are part of the 'Backup_DDL_Statements_Beta' job and are already marked as done?

The length increased from 23 to 25 tokens. The word *completed* matched the column `is_completed`. The paraphrase *done* lost that match. The word *job* remained. Fine-tuned SBERT retrieved both reference tables in both versions. Word overlap retrieved one of two tables on Verbose and none on Casual. A lost exact match can coexist with a preserved meaning and a stable neural retrieval score.

### E12 · A missing entity cue and two plural forms

**Verbose**  
List the name and type of all locations that are associated with the event named 'Summer Conference Summit'.

**Casual**  
Can you list the names and types of all the spots linked to the 'Summer Conference Summit'?

The length changed from 18 to 17 tokens. The reference matches fell from *name*, *type* and *event* to zero. The plural forms *names* and *types* preserve the requested fields but fail exact matching. The Casual version also replaces *locations* with *spots* and omits *event*. Fine-tuned SBERT fell from 3/3 tables to 1/3. The original pair alone cannot distinguish the effects of these edits.

In a separate [equal-length check](example_E12.json), the model retrieved 1/3 tables with *the one named* and 3/3 with *the event named*. Both questions had 19 lexical tokens and 24 WordPieces. This example motivates the entity cue experiment. It does not estimate how often that cue explains the gap.

## Which changes accompany lower recall?

We calculate Casual minus Verbose Recall@5 for each pair and report group means in percentage points. A negative number means that the method covered fewer reference tables on average.

| Change in exact reference matches | Pairs | Word overlap | BM25 | Pretrained SBERT | Fine-tuned SBERT |
|---|---:|---:|---:|---:|---:|
| Fewer | 3,200 | −12.19 | −12.94 | −2.85 | −4.60 |
| Same count | 3,499 | +1.23 | +0.86 | −0.75 | −1.97 |
| More | 321 | +14.97 | +15.19 | −1.97 | −2.02 |

The fine-tuned model changed from 93.07% to 88.47% in the fewer-matches group. It changed from 88.12% to 86.15% in the same-count group. The difference between the two changes was −2.63 points, with a schema-bootstrap 95% interval of [−3.48, −1.80]. Word overlap and BM25 score exact terms directly. Their stronger associations partly reflect how those methods work.

The groups differ in their starting recall and in the kinds of questions they contain. Equal counts can also hide different words. The associations cannot tell us how much of the natural gap a particular edit caused.

### Length and robustness checks

| Casual length vs. Verbose | Pairs | Fine-tuned change, all pairs | Fewer reference matches | Same number of matches | More matches |
|---|---:|---:|---:|---:|---:|
| Shorter | 2,386 | −4.35 | −5.57 (1,285) | −2.84 (1,022) | −4.01 (79) |
| Equal | 516 | −2.34 | −5.35 (236) | +0.21 (253) | 0.00 (27) |
| Longer | 4,118 | −2.59 | −3.76 (1,679) | −1.82 (2,224) | −1.55 (215) |

The final three columns give mean changes in percentage points and pair counts in parentheses. The model lost recall on average even when Casual was longer. Among the 516 equal-length pairs, the difference between fewer matches and unchanged match counts was −5.56 points [−8.76, −2.54]. Equal length does not control for changes in meaning.

Using the entire schema gave a smaller difference of −1.75 points [−2.63, −0.87] between fewer and unchanged matches. Using the **share** of distinct question tokens matching reference vocabulary gave +0.76 points [−0.84, +2.46]. This last comparison does not show the same pattern. Our interpretation is specific to the count of exact matches. It does not establish a general effect of lexical overlap or imply that a missing match means missing information.

## Reproducibility

The [script](../../../experiments/sqale-training/unified/verbose_casual/wording.py) recomputes [variant profiles](variant_profile.csv), [all group means](wording_groups.csv) and [differences in paired changes](wording_differences.csv) from a [compact feature cache](wording_pairs.jsonl.gz). The [run instructions](../../../experiments/sqale-training/unified/verbose_casual/README.md) describe how to rebuild that cache. The source files are the team's [predictions](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/predictions.jsonl.gz), [schema snapshot](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/schema_snapshot.json.gz) and [paired results](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/paired.csv).

Each bootstrap draw samples 416 schemas with replacement and keeps all their questions together. Each group mean weights questions equally within the draw. We use the same draws across groups and methods, then take the 2.5th and 97.5th percentiles of 10,000 estimates with seed 4705. These intervals describe exploratory comparisons without a multiple-testing adjustment. The original test set has already been examined.
