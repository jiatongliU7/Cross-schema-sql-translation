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
1. Spelling alone is enough to lower Recall@5, and the effect grows with the number of typos.
   About 4 typos per question (25%) gives a drop the same size as the dataset variant.
2. Where the typo lands matters far more than how many: typos on words that name a gold table
   cost 16-22 pp, the same number elsewhere costs 1-2 pp.
3. On S1-S10, the spelling-only edit reproduces almost all of the variant's drop for every model;
   the rewording alone changes little. Exceptions: S1 (the drop comes from "viewed" -> "saw", not from
   "then") and S8 (both edits hurt).
4. Fine-tuned SBERT loses less than BM25/word overlap under the same typos (subword tokens partly
   survive a typo), but it still loses 16 pp when the cue words are misspelled.

## Files
- `run_spelling_only.py`: the script (`--repo`, `--review`, `--out`, optional `--pretrained`)
- `results_summary.csv`: all conditions x models (recall, all-tables@5, CI, gold-rank change, worse/same/better)
- `s1_s10_results.csv`: per case, recall and gold ranks for verbose / spelling-only / reword-only / variant
- `per_question_results.csv.gz`: every question x condition x model
- `auto_typo_questions.jsonl.gz`: generated questions with the exact edits; `typo_counts.json`
