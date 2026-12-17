# Spelling-only experiment (schema linking, Recall@5)

Goal: check whether spelling errors alone cause the drop seen for the dataset's
`spelling_grammar_mistakes` variant, which also rewords questions.

## Setup
- Data: the 7,020 official-test questions that have both `verbose` and `spelling_grammar_mistakes`
  (28 exact train-overlap IDs excluded), same schema snapshot as `results/unified/`.
- Retrieval/eval: identical to `experiments/sqale-training/unified/run.py`, no retraining.
  Our verbose and dataset-variant scores match the published predictions exactly (0 mismatches).
- Models run: word overlap, BM25, fine-tuned SBERT (`checkpoints/sqale-finetuned`).
- **Pretrained SBERT not run**: `all-MiniLM-L6-v2` is not in the repo and huggingface.co is blocked
  from this environment. To add it: put the model folder somewhere and rerun with `--pretrained <dir>`.

### Part A: S1-S10, hand-made (`s1_s10_manual.json`)
- `spelling_only`: verbose question + the variant's misspellings on the same words; nothing else changed.
- `reword_only`: the dataset variant with its misspellings corrected.

### Part B: all questions, automatic typos (seed 42)
Typos only in eligible content words (alphabetic, >=4 letters, not a stopword, not in quotes,
not part of an identifier, not CamelCase/ALL-CAPS; first letter never changed). One edit per word:
drop / swap adjacent / double / QWERTY-neighbour substitution.
- `typo_1word`: 1 word; `typo_25pct`: 25% of eligible words (~3.8 words); `typo_50pct`: 50% (~7.6 words)
- `typo_cue`: all words matching a gold-table-name token (e.g. "employees" ~ `employee`)
- `typo_noncue`: same number of other words (cue vs non-cue compared on the 5,833 questions that have both)

## Results (change in mean Recall@5 vs verbose, percentage points, 95% schema-bootstrap CI)

| Condition | Word overlap | BM25 | Fine-tuned SBERT |
|---|---:|---:|---:|
| Dataset spelling variant (spelling + rewording) | -3.82 | -3.81 | -2.45 |
| 1 typo | -1.31 | -1.46 | -0.99 [-1.27, -0.70] |
| 25% of words | -4.28 | -4.35 | -3.28 [-3.79, -2.77] |
| 50% of words | -10.55 | -11.52 | -8.28 [-8.92, -7.61] |
| Typos on table-cue words | -18.25 | -21.58 | -16.24 [-17.56, -14.99] |
| Same number on non-cue words | -1.78 | -1.86 | -1.05 [-1.33, -0.75] |

S1-S10 mean Recall@5 (selected declines, not a prevalence sample):

| | Verbose | Spelling only | Reword only | Dataset variant |
|---|---:|---:|---:|---:|
| Word overlap | 0.477 | 0.248 | 0.477 | 0.248 |
| BM25 | 0.547 | 0.422 | 0.547 | 0.422 |
| Fine-tuned SBERT | 0.917 | 0.510 | 0.833 | 0.472 |

## Takeaways

1. Synthetic spelling errors reduce mean Recall@5 across the three
   evaluated methods, and larger proportions of edited words are
   associated with larger average declines. About 4 typos per question
   (25%) gives a somewhat larger drop than the dataset variant
   (-3.28 vs. -2.45 pp for fine-tuned SBERT).

2. Spelling errors affecting table-name cues produce larger observed
   declines (16-22 pp) than errors affecting other eligible words
   (1-2 pp). In 202 of the 5,833 compared questions, there were too few
   non-cue words to match the number of typos exactly.

3. In the ten selected spelling/grammar cases, spelling-only edits
   reproduce much of the observed decline. Exceptions are S1, where the
   decline follows the rewording ("viewed" -> "saw"), and S8, where both
   edits lower recall. Multiple wording changes limit attribution to
   individual words.

4. Fine-tuned SBERT has smaller declines than BM25 and word overlap
   under the evaluated typo conditions, but it still loses 16 pp when
   table-name cues are misspelled. The experiment does not establish
   which model mechanisms explain these differences.

These findings describe the evaluated questions and perturbations.
Further controlled comparisons would help separate the contributions
of spelling frequency, word choice, and linguistic context.

## Files
- `run_spelling_only.py`: the script (`--repo`, `--review`, `--out`, optional `--pretrained`)
- `results_summary.csv`: all conditions x models (recall, all-tables@5, CI, gold-rank change, worse/same/better)
- `s1_s10_results.csv`: per case, recall and gold ranks for verbose / spelling-only / reword-only / variant
- `per_question_results.csv.gz`: every question x condition x model
- `auto_typo_questions.jsonl.gz`: generated questions with the exact edits; `typo_counts.json`
