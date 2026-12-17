"""Controlled spelling-only experiment for table-level schema linking.

Question: do spelling errors ALONE lower Recall@5, or is the drop seen for the
dataset's `spelling_grammar_mistakes` variant mostly due to the other wording
changes that variant also makes?

Design
  Part A (S1-S10, hand-made): for the 10 reviewed cases, two edited versions of
    the verbose question (s1_s10_manual.json):
      spelling_only - verbose text with the dataset variant's misspellings copied
                      onto the same words; every other word, order and grammar kept.
      reword_only   - the dataset variant with its misspellings corrected.
  Part B (all 7,020 paired test questions, automatic): reproducible typos
    (seed 42) injected into the verbose question only.
      Eligible word: alphabetic, >=4 letters, not a stopword, not inside quotes,
      not part of an identifier (no _/digits attached), no internal capitals,
      not ALL-CAPS. The first letter is never changed.
      One typo per chosen word, op picked uniformly from:
      drop a letter / swap two adjacent letters / double a letter /
      replace a letter with a QWERTY neighbour.
    Conditions:
      typo_1word     - one random eligible word
      typo_25pct     - 25% of eligible words (at least 1)
      typo_50pct     - 50% of eligible words (at least 1)
      typo_cue       - every eligible word that matches a token of a gold table
                       name (e.g. "viewed" ~ PageView, "employees" ~ employee)
      typo_noncue    - the same number of eligible words, chosen from non-cue words
    typo_cue / typo_noncue are compared only on questions with >=1 cue word.

Retrieval and scoring copy experiments/sqale-training/unified/run.py exactly
(same snapshot, table text "name: col1, col2", BM25 k1=1.2 b=0.75, mean pooled
normalised SBERT, max_length 256, ties broken by table name). No training.
Verbose results are checked against the published predictions.

Usage:
  python run_spelling_only.py --repo /path/to/schema-linking-robustness \
      --review /path/to/error_review_spelling_shortambiguous.csv --out DIR \
      [--pretrained /path/to/all-MiniLM-L6-v2]
"""
import argparse, collections, csv, gzip, json, math, random, re, time
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--repo', required=True)
p.add_argument('--review', required=True)
p.add_argument('--manual', default=str(Path(__file__).with_name('s1_s10_manual.json')))
p.add_argument('--out', required=True)
p.add_argument('--pretrained', default='')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--threads', type=int, default=4)
a = p.parse_args()
ROOT = Path(a.repo); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

# ---------------- data ----------------
leak = json.loads((ROOT / 'experiments/sqale-training/leakage.json').read_text())
excluded = {x['question_id'] for x in leak['exact_question_text_matches']}
recs = collections.defaultdict(dict)          # qid -> variant -> record
published = collections.defaultdict(dict)     # (qid, variant) -> method -> recall
with gzip.open(ROOT / 'results/unified/predictions.jsonl.gz', 'rt') as f:
    for line in f:
        r = json.loads(line)
        if r['variant'] not in ('verbose', 'spelling_grammar_mistakes') or r['question_id'] in excluded:
            continue
        published[(r['question_id'], r['variant'])][r['method']] = (r['recall_at_5'], r['gold_ranks'])
        if r['method'] == 'word_overlap':
            recs[r['question_id']][r['variant']] = r
pairs = [d for d in recs.values() if 'verbose' in d and 'spelling_grammar_mistakes' in d]
with gzip.open(ROOT / 'results/unified/schema_snapshot.json.gz', 'rt', encoding='utf8') as f:
    snapshot = json.load(f)
print(len(pairs), 'paired questions', flush=True)

# ---------------- typo generator ----------------
STOP = set("""a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having
he her here hers him his how if in into is it its itself just me more most my no nor not now of off on once only
or other our ours out over own same she should so some such than that the their theirs them then there these they
this those through to too under until up very was we were what when where which while who whom why will with
would you your yours return returns list show give find get also each every include including whose those within
""".split())
KEYS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm']
POS = {c: (r, i) for r, row in enumerate(KEYS) for i, c in enumerate(row)}
def neighbours(c):
    lc = c.lower()
    if lc not in POS: return []
    r, i = POS[lc]; out = []
    for rr in (r - 1, r, r + 1):
        if 0 <= rr < 3:
            for ii in (i - 1, i, i + 1):
                if 0 <= ii < len(KEYS[rr]) and (rr, ii) != (r, i): out.append(KEYS[rr][ii])
    return [x.upper() if c.isupper() else x for x in out]

def typo(word, rng):
    for _ in range(20):
        op = rng.choice(['drop', 'swap', 'double', 'sub'])
        i = rng.randrange(1, len(word))           # never touch first letter
        if op == 'drop': w = word[:i] + word[i + 1:]
        elif op == 'double': w = word[:i] + word[i] + word[i:]
        elif op == 'swap':
            if i >= len(word) - 1: continue
            w = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        else:
            nb = neighbours(word[i])
            if not nb: continue
            w = word[:i] + rng.choice(nb) + word[i + 1:]
        if w != word: return w, op
    return word[:-1], 'drop'

QUOTE = re.compile(r"(?<![A-Za-z])'[^']+'(?![A-Za-z])|\"[^\"]+\"|`[^`]+`")
WORD = re.compile(r"\b[A-Za-z]{4,}\b")
def eligible(text):
    quoted = [m.span() for m in QUOTE.finditer(text)]
    out = []
    for m in WORD.finditer(text):
        w = m.group()
        if w.lower() in STOP or w.isupper() or any(ch.isupper() for ch in w[1:]): continue
        if any(s <= m.start() < e for s, e in quoted): continue
        s, e = m.span()
        if (s > 0 and text[s - 1] in "_-/.@") or (e < len(text) and text[e] in "_-/@"): continue
        out.append(m.span())
    return out

def table_tokens(name):
    parts = re.split(r'[_\W]+', re.sub(r'([a-z])([A-Z])', r'\1 \2', name))
    return {x.lower() for x in parts if len(x) >= 3}
def norm(w):
    w = w.lower()
    return w[:-1] if w.endswith('s') and len(w) > 4 else w
def is_cue(word, toks):
    a_ = norm(word)
    for t in toks:
        b_ = norm(t)
        if min(len(a_), len(b_)) >= 4 and (a_.startswith(b_) or b_.startswith(a_)): return True
    return False

def apply(text, spans, rng):
    edits = []
    for s, e in sorted(spans, reverse=True):
        w, op = typo(text[s:e], rng)
        edits.append(f'{text[s:e]}->{w}({op})')
        text = text[:s] + w + text[e:]
    return text, '; '.join(reversed(edits))

def make_conditions(r, seed):
    q = r['question']; spans = eligible(q)
    toks = set().union(*[table_tokens(t) for t in r['gold_tables']])
    cue = [sp for sp in spans if is_cue(q[sp[0]:sp[1]], toks)]
    noncue = [sp for sp in spans if sp not in cue]
    out = {}
    def rng(c): return random.Random(f"{seed}|{c}|{r['question_id']}")
    if spans:
        for c, k in [('typo_1word', 1), ('typo_25pct', max(1, round(.25 * len(spans)))), ('typo_50pct', max(1, round(.5 * len(spans))))]:
            g = rng(c); out[c] = apply(q, g.sample(spans, k), g)
    if cue:
        g = rng('typo_cue'); out['typo_cue'] = apply(q, cue, g)
        if noncue:
            g = rng('typo_noncue'); out['typo_noncue'] = apply(q, g.sample(noncue, min(len(cue), len(noncue))), g)
    return out, len(spans), len(cue)

# ---------------- retrieval (copied from unified/run.py) ----------------
token = lambda s: re.findall(r'[a-z0-9]+', s.lower())
models = {}
import torch
from transformers import AutoModel, AutoTokenizer
torch.set_num_threads(a.threads)
paths = [('finetuned_sbert', ROOT / 'checkpoints/sqale-finetuned')]
if a.pretrained: paths.insert(0, ('pretrained_sbert', Path(a.pretrained)))
for name, path in paths:
    models[name] = (AutoTokenizer.from_pretrained(path, local_files_only=True), AutoModel.from_pretrained(path, local_files_only=True).eval())
def encode(pair, texts):
    tok, model = pair; res = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            v = tok(texts[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors='pt')
            h = model(**v).last_hidden_state; mask = v['attention_mask'].unsqueeze(-1)
            pool = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            res.append(torch.nn.functional.normalize(pool, dim=1).numpy())
    return np.concatenate(res)

def score_schema(sid, items):
    """items: list of (key, question, gold). Returns key -> method -> (recall, all@5, gold_ranks)."""
    tables = snapshot[sid]; names = list(tables)
    desc = [n + ': ' + ', '.join(tables[n]) for n in names]
    docs = [token(d) for d in desc]; voc = [set(d) for d in docs]; freqs = [collections.Counter(d) for d in docs]
    df = collections.Counter(t for d in docs for t in set(d)); avg = sum(map(len, docs)) / len(docs); N = len(docs)
    sb = {m: encode(pair, [x[1] for x in items]) @ encode(pair, desc).T for m, pair in models.items()}
    res = {}
    for i, (key, qtext, gold) in enumerate(items):
        query = set(token(qtext)); word = [len(query & v) for v in voc]; bm = []
        for d, tf in zip(docs, freqs):
            bm.append(sum(math.log(1 + (N - df[t] + .5) / (df[t] + .5)) * tf[t] * 2.2 / (tf[t] + 1.2 * (.25 + .75 * len(d) / avg)) for t in query if tf[t]))
        out = {}
        for method, vals in [('word_overlap', word), ('bm25', bm), *((m, x[i]) for m, x in sb.items())]:
            order = sorted(range(N), key=lambda j: (-float(vals[j]), names[j])); g = set(gold)
            hits = g & {names[j] for j in order[:5]}; pos = {names[j]: k + 1 for k, j in enumerate(order)}
            out[method] = (len(hits) / len(g), len(hits) == len(g), {n: pos[n] for n in sorted(g)}, [names[j] for j in order[:5]])
        res[key] = out
    return res

# ---------------- build all questions ----------------
manual = {m['case']: m for m in json.loads(Path(a.manual).read_text())}
review = {r['case']: r for r in csv.DictReader(open(a.review, encoding='utf8')) if r['case'].startswith('S')}
by_schema = collections.defaultdict(list); qmeta = {}
cond_rows = []
for d in pairs:
    v, s = d['verbose'], d['spelling_grammar_mistakes']; qid = v['question_id']; sid = v['schema_id']
    by_schema[sid].append(((qid, 'verbose'), v['question'], v['gold_tables']))
    by_schema[sid].append(((qid, 'dataset_spelling_variant'), s['question'], v['gold_tables']))
    conds, n_elig, n_cue = make_conditions(v, a.seed)
    qmeta[qid] = dict(schema_id=sid, n_eligible=n_elig, n_cue=n_cue, n_gold=len(v['gold_tables']))
    for c, (text, edits) in conds.items():
        by_schema[sid].append(((qid, c), text, v['gold_tables']))
        cond_rows.append(dict(question_id=qid, condition=c, question=text, edits=edits))
for case, r in review.items():
    qid = r['question_id']; sid = r['schema_id']; gold = recs[qid]['verbose']['gold_tables']
    for c in ('spelling_only', 'reword_only'):
        by_schema[sid].append(((qid, 'S_' + c), manual[case][c], gold))
with gzip.open(OUT / 'auto_typo_questions.jsonl.gz', 'wt', encoding='utf8') as f:
    for row in cond_rows: f.write(json.dumps(row, ensure_ascii=False) + '\n')

# ---------------- run ----------------
results = {}; t0 = time.time()
for i, sid in enumerate(sorted(by_schema)):
    results.update(score_schema(sid, by_schema[sid]))
    if (i + 1) % 50 == 0: print(f'{i+1}/{len(by_schema)} schemas {time.time()-t0:.0f}s', flush=True)
methods = list(next(iter(results.values())).keys())

# sanity check against published predictions
mism = collections.Counter()
for d in pairs:
    qid = d['verbose']['question_id']
    for variant, key in [('verbose', 'verbose'), ('spelling_grammar_mistakes', 'dataset_spelling_variant')]:
        for m in methods:
            if m in published[(qid, variant)] and abs(published[(qid, variant)][m][0] - results[(qid, key)][m][0]) > 1e-9:
                mism[(m, variant)] += 1
print('mismatches vs published:', dict(mism) or 'none', flush=True)

# ---------------- paired summary with schema bootstrap ----------------
def boot_ci(deltas_by_schema, n=1000, seed=42):
    rng = np.random.default_rng(seed); sids = list(deltas_by_schema)
    sums = np.array([sum(deltas_by_schema[s]) for s in sids]); cnts = np.array([len(deltas_by_schema[s]) for s in sids])
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(sids), len(sids)); stats.append(sums[idx].sum() / cnts[idx].sum())
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5)

conds = ['dataset_spelling_variant', 'typo_1word', 'typo_25pct', 'typo_50pct', 'typo_cue', 'typo_noncue']
summary = []
for m in methods:
    for c in conds:
        if c in ('typo_cue', 'typo_noncue'):
            qids = [q for q in qmeta if (q, 'typo_cue') in results and (q, 'typo_noncue') in results]
        else:
            qids = [q for q in qmeta if (q, c) in results]
        base = [results[(q, 'verbose')][m] for q in qids]; new = [results[(q, c)][m] for q in qids]
        dl = collections.defaultdict(list)
        for q, b, n_ in zip(qids, base, new): dl[qmeta[q]['schema_id']].append(n_[0] - b[0])
        lo, hi = boot_ci(dl)
        rank_change = [np.mean([n_[2][t] - b[2][t] for t in b[2]]) for b, n_ in zip(base, new)]
        summary.append(dict(method=m, condition=c, questions=len(qids), schemas=len(dl),
            verbose_recall_at_5=round(np.mean([b[0] for b in base]), 4), condition_recall_at_5=round(np.mean([n_[0] for n_ in new]), 4),
            change_pp=round(100 * (np.mean([n_[0] for n_ in new]) - np.mean([b[0] for b in base])), 2),
            ci95_low_pp=round(100 * lo, 2), ci95_high_pp=round(100 * hi, 2),
            verbose_all_tables_at_5=round(np.mean([b[1] for b in base]), 4), condition_all_tables_at_5=round(np.mean([n_[1] for n_ in new]), 4),
            mean_gold_rank_change=round(float(np.mean(rank_change)), 2),
            worse=sum(n_[0] < b[0] for b, n_ in zip(base, new)), same=sum(n_[0] == b[0] for b, n_ in zip(base, new)), better=sum(n_[0] > b[0] for b, n_ in zip(base, new))))
with open(OUT / 'results_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

# typo counts
with open(OUT / 'typo_counts.json', 'w') as f:
    cnt = collections.Counter(r['condition'] for r in cond_rows)
    words = collections.defaultdict(list)
    for r in cond_rows: words[r['condition']].append(r['edits'].count('->'))
    json.dump({c: dict(questions=cnt[c], mean_words_changed=round(float(np.mean(words[c])), 2)) for c in cnt}, f, indent=2)

# ---------------- S1-S10 table ----------------
rows = []
for case in sorted(review, key=lambda x: int(x[1:])):
    qid = review[case]['question_id']
    for m in methods:
        row = dict(case=case, question_id=qid, method=m, gold_tables=', '.join(recs[qid]['verbose']['gold_tables']))
        for key, label in [('verbose', 'verbose'), ('S_spelling_only', 'spelling_only'), ('S_reword_only', 'reword_only'), ('dataset_spelling_variant', 'dataset_variant')]:
            rr = results[(qid, key)][m]
            row[f'{label}_recall_at_5'] = round(rr[0], 3)
            row[f'{label}_gold_ranks'] = '; '.join(f'{k}:{v}' for k, v in rr[2].items())
        rows.append(row)
with open(OUT / 's1_s10_results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# per-question results
with gzip.open(OUT / 'per_question_results.csv.gz', 'wt', newline='') as f:
    w = csv.writer(f); w.writerow(['question_id', 'schema_id', 'condition', 'method', 'recall_at_5', 'all_tables_at_5', 'gold_ranks'])
    for (qid, c), mm in sorted(results.items()):
        for m, rr in mm.items():
            w.writerow([qid, recs[qid]['verbose']['schema_id'], c, m, rr[0], int(rr[1]), json.dumps(rr[2])])
print(f'done in {time.time()-t0:.0f}s', flush=True)
