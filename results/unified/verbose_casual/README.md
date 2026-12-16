# Verbose vs. Casual: which words help a model find tables?

**Casual questions were slightly longer on average, yet they shared fewer words with the schema.** Across 7,020 paired questions, fine-tuned SBERT lost 3.17 percentage points of table Recall@5. We first examined the original wording and then tested individual edits on a smaller sample.

This study is exploratory. The edits still need independent human review. An omission can make the request ambiguous even when the benchmark keeps the original reference tables.

[Original wording and examples](WORDING.md) · [Experiment and code](../../../experiments/sqale-training/unified/verbose_casual/README.md) · [120 paired questions](questions.csv) · [Single edits](summary.csv) · [Crossed comparisons](crossed.csv) · [Review guide](REVIEW.md)

## 1. What changed in the original questions?

The [team benchmark](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/paired.csv) contains 7,020 Verbose–Casual pairs from 416 SQaLe-2 schemas. For each question, Recall@5 measures the fraction of the reference SQL tables that appear in a method's top five. We average that fraction across questions. The score measures table retrieval. It cannot establish SQL execution accuracy.

| Method | Verbose | Casual | Change (pp) |
|---|---:|---:|---:|
| Word overlap | 62.60% | 58.34% | −4.26 |
| BM25 | 68.51% | 63.73% | −4.78 |
| Pretrained SBERT | 73.74% | 71.98% | −1.76 |
| Fine-tuned SBERT | 90.54% | 87.37% | −3.17 |

Fine-tuned SBERT lost recall on 645 questions, tied on 6,183 and gained on 192. Casual questions can change the register, vocabulary, length and requested information together. The 3.17-point gap alone cannot isolate any one of those changes.

### What does the Casual label capture?

SQaLe-2 supplies the labels. We compared the same 7,020 question IDs in all four styles. We counted the distinct words each question shared with a table or column name. The first overlap count uses the entire schema. The second uses only the tables in the reference SQL and their columns.

| Original variant | Mean tokens | Mean matches in schema | Mean matches in reference tables | Fine-tuned Recall@5 |
|---|---:|---:|---:|---:|
| Verbose | 33.26 | 6.64 | 3.81 | 90.54% |
| Casual | 34.38 | 5.44 | 3.09 | 87.37% |
| Spelling / grammar mistakes | 32.66 | 6.01 | 3.44 | 88.09% |
| Short, ambiguous | 14.09 | 2.67 | 1.34 | 70.84% |

About 90% of Casual questions began with *Can you* or *Could you*, sometimes after *Hey*. Casual was longer in 4,118 pairs. A longer request could still lose a specific cue. In E02, *completed* became *done*, and fine-tuned SBERT still found both tables. In E12, the word *event* disappeared alongside several other changes, and recall fell from 3/3 to 1/3.

When the number of exact matches to reference-table vocabulary fell, fine-tuned recall fell by 4.60 points on average. When the count stayed the same, recall fell by 1.97 points. The groups had different baselines, and normalizing the count by question vocabulary weakened the pattern. The [wording analysis](WORDING.md) gives the full examples, alternative definitions and results for all four methods.

## 2. How did we separate the changes?

We chose 120 questions from 120 different schemas without filtering by model performance. We sampled 40 questions for each of three patterns involving named entities, relations and numerical thresholds. We used the same table names, column names, model weights and scoring rules for both sides of each pair. The selected questions had a larger natural gap of 4.93 points for fine-tuned SBERT. The sample represents specific sentence patterns.

| Language feature | Example edit | What we held fixed |
|---|---|---|
| Register and politeness | *Hello* → *Hey* or *Could you* → *Can you* | We kept the rest of the Casual question unchanged. |
| Lexical choice | *Find* → *Retrieve* | We kept the requested output and conditions. |
| Entity type | *customer* → *client*, *person* or no description | We kept the name. The alternatives test near-synonymy, generalization and omission separately. |
| Relation | *associated with* → *linked to* | We kept both arguments in the same order. |
| Condition | *greater than 5* → *more than 5* | We kept the number, unit and strict comparison. |

We also tested the same 40 entity questions under every combination of two greetings, two request verbs and two entity-description states. Each question contributed eight versions. For each factor, we held the other two fixed and averaged the four paired differences within each question. The independent sampling unit was the schema, with one question per schema.

![Fine-tuned SBERT changed by 0.00 points for the greeting, −1.25 for the verb and −12.92 for entity omission.](effects.png)

All four methods lost recall when we removed the description in this experiment. The means were −6.67 points for word overlap, −8.75 for BM25, −9.58 for pretrained SBERT and −12.92 for fine-tuned SBERT. For the fine-tuned model, omission reduced recall by 11.67 points more than the verb change did. The paired 95% interval for that difference was −18.75 to −5.83 points.

## 3. What happens when we edit one phrase in the source sentence?

The following comparisons use one starting sentence per question. They use different baselines from the eight-version experiment. For example, deleting the description from the original Verbose sentence gave **95.00% → 78.33%** for fine-tuned SBERT. The crossed experiment averaged deletion across four request frames. The estimates answer different questions and should remain separate.

| Single comparison | Questions | Fine-tuned change (pp) | 95% interval (pp) | Lower / tied / higher |
|---|---:|---:|---:|---:|
| Hello → Hey | 120 | −0.42 | [−2.08, +1.11] | 3 / 115 / 2 |
| Could → Can | 120 | −0.42 | [−1.67, +0.56] | 2 / 117 / 1 |
| Add *please* | 120 | +0.56 | [−0.56, +1.67] | 1 / 116 / 3 |
| Replace the request verb | 120 | −0.42 | [−1.25, 0.00] | 1 / 119 / 0 |
| Replace an entity noun with a near-synonym | 12 | −5.56 | [−13.89, 0.00] | 2 / 10 / 0 |
| Rephrase a relation | 40 | 0.00 | [0.00, 0.00] | 0 / 40 / 0 |
| Rephrase a threshold | 40 | +1.25 | [0.00, +3.75] | 0 / 39 / 1 |
| Remove *For this task,* | 120 | +0.83 | [−0.83, +2.50] | 1 / 116 / 3 |
| Replace a specific noun with *person* or *one* | 40 | −7.92 | [−14.58, −2.50] | 6 / 34 / 0 |
| Remove the three-word entity description | 40 | −16.67 | [−25.00, −9.17] | 13 / 27 / 0 |

The noun generalization preserved the word and WordPiece counts on all 40 questions. It may still affect fluency or reference. In E09, the table `customers` ranked first for both *the customer named 'Kilmurry'* and *the client named 'Kilmurry'*. It ranked third for *the person named 'Kilmurry'* and eleventh for *'Kilmurry'* alone. The 12 near-synonym cases are a smaller follow-up. Only two lost recall. The [full table](summary.csv) gives both endpoints for every method.

The single deletion produced a larger observed drop for fine-tuned SBERT than for pretrained SBERT. The difference in their changes was −3.54 points with a paired 95% interval of [−14.58, +7.92]. This comparison gives us insufficient evidence to conclude that fine-tuning increased sensitivity.

A flat recall score can hide rank changes. Reference ranks changed on eight relation questions even though recall stayed constant. Reversing *greater than* to *less than* also left fine-tuned recall unchanged on all 40 threshold questions. The two conditions can use the same tables. This metric cannot test whether the model understands the comparison operator.

## 4. Does restoring a word help an original Casual question?

**E12.** The question asks for the names and types of locations for a particular event.

> Can you list the names and types of all the spots linked to the 'Summer Conference Summit'?

The SQL uses `event.name` to identify the event. The table `event_location` links that event to the locations. The table `location` supplies the requested names and types. We changed only the words before the quoted name.

| Phrase before the name | Rank of event | Rank of event_location | Rank of location | Reference tables in top five |
|---|---:|---:|---:|---:|
| the | 9 | 8 | 1 | 1/3 |
| the one named | 10 | 14 | 1 | 1/3 |
| the event named | 1 | 3 | 2 | 3/3 |
| the event called | 1 | 3 | 2 | 3/3 |

The two phrases *one named* and *event named* have equal word and WordPiece counts. In this example, the word *event* helped the fine-tuned model retrieve both missing tables. We tried restoring a description in seven original Casual questions. Only E12 improved. The other six already had full recall.

The [E12 rankings](example_E12.json) and [E02 task and job example](example_E02.json) include additional edits for illustration. We kept these extra edits out of the aggregate estimates.

## 5. What can we conclude?

These models appear sensitive to explicit entity descriptions in the sampled questions. The study cannot estimate how much of the original 3.17-point gap comes from missing descriptions. An omitted phrase can also change what a reader can infer. The review protocol distinguishes insufficient information from retrieval failure and keeps every original score.

We used 10,000 paired bootstrap draws with seed 4705. The intervals describe sampling variation for these questions. They do not account for edit quality or multiple comparisons. The crossed analysis, noun probes and restoration checks followed the initial run. The team had already explored this test split.

[Study design and reproducibility](../../../experiments/sqale-training/unified/verbose_casual/README.md) · [Data sources and license](DATA_ATTRIBUTION.md)
