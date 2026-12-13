"""Combine existing-checkpoint and pretrained summaries and inspect a sample."""
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
old = ROOT/'final-existing'
new = ROOT/'final-pretrained'
old_rows = list(csv.DictReader((old/'summary.csv').open()))
new_rows = list(csv.DictReader((new/'summary.csv').open()))
old_lex = {r['variant']:r for r in old_rows if r['method']=='word_overlap'}
new_lex = {r['variant']:r for r in new_rows if r['method']=='word_overlap'}
if old_lex != new_lex:
    raise ValueError('Lexical summaries do not match across runs')
rows = old_rows + [r for r in new_rows if r['method']=='pretrained_sbert']
with (ROOT/'comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
for path in (old,new):
    sample=[]
    with gzip.open(path/'predictions.jsonl.gz','rt',encoding='utf-8') as f:
        first = json.loads(next(f)); qid=first['question_id']; sample.append(first)
        for line in f:
            record=json.loads(line)
            if record['question_id'] != qid: break
            sample.append(record)
    (path/'example_predictions.json').write_text(json.dumps(sample,indent=2,ensure_ascii=False))
print(f'Created comparison.csv and example JSONs; {len(rows)} summary rows')
