"""Calculate paired retrieval metrics, schema-cluster bootstrap CIs, and review cases."""
import argparse, collections, csv, gzip, json, random
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; parser=argparse.ArgumentParser(); parser.add_argument('--input',default=str(HERE.parents[2]/'results/unified')); args=parser.parse_args(); out=Path(args.input); R=collections.defaultdict(dict)
with gzip.open(out/'predictions.jsonl.gz','rt') as f:
 for line in f:
  x=json.loads(line);R[(x['method'],x['variant'])][x['question_id']]=x
methods=sorted({x[0] for x in R});variants=sorted({x[1] for x in R}); summary=[];paired=[]
rng=np.random.default_rng(42)
for m in methods:
 base=R[(m,'verbose')]
 for v in variants:
  d=R[(m,v)];ids=sorted(set(base)&set(d)); deltas=collections.defaultdict(list)
  for qid in ids:deltas[d[qid]['schema_id']].append(d[qid]['recall_at_5']-base[qid]['recall_at_5'])
  clusters=list(deltas.values()); sums=np.array([sum(x) for x in clusters]); counts=np.array([len(x) for x in clusters]);sim=rng.integers(0,len(clusters),size=(1000,len(clusters)));boot=sums[sim].sum(axis=1)/counts[sim].sum(axis=1);lo,hi=np.quantile(boot,[.025,.975]); n=len(d)
  summary.append({'method':m,'variant':v,'questions':n,'recall_at_5':sum(x['recall_at_5'] for x in d.values())/n,'all_tables_at_5':sum(x['all_tables_at_5'] for x in d.values())/n})
  paired.append({'method':m,'variant':v,'paired_questions':len(ids),'paired_schemas':len(clusters),'verbose_recall_at_5':sum(base[q]['recall_at_5'] for q in ids)/len(ids),'variant_recall_at_5':sum(d[q]['recall_at_5'] for q in ids)/len(ids),'change':sum(sum(x) for x in clusters)/len(ids),'schema_bootstrap_ci_low':float(lo),'schema_bootstrap_ci_high':float(hi),'worse':sum(d[q]['recall_at_5']<base[q]['recall_at_5']-1e-9 for q in ids),'same':sum(abs(d[q]['recall_at_5']-base[q]['recall_at_5'])<1e-9 for q in ids),'better':sum(d[q]['recall_at_5']>base[q]['recall_at_5']+1e-9 for q in ids)})
def write(name,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write('summary.csv',summary);write('paired.csv',paired)
# Deterministic, stratified, schema-diverse sample for human review; not a random error prevalence estimate.
randomizer=random.Random(42); sample=[]
for variant in ['casual','spelling_grammar_mistakes','short_ambiguous','short_high_level']:
 base=R[('finetuned_sbert','verbose')];target=R[('finetuned_sbert',variant)]
 ids=[q for q in sorted(set(base)&set(target)) if target[q]['recall_at_5']<base[q]['recall_at_5']];randomizer.shuffle(ids);seen=set();chosen=[]
 for q in ids:
  if target[q]['schema_id'] not in seen:seen.add(target[q]['schema_id']);chosen.append(q)
  if len(chosen)==10:break
 for q in chosen:
  a,b=base[q],target[q]; sample.append({'variant':variant,'question_id':q,'schema_id':b['schema_id'],'verbose_question':a['question'],'variant_question':b['question'],'gold_tables':', '.join(b['gold_tables']),'verbose_top5':', '.join(x['table'] for x in a['ranked_tables'][:5]),'variant_top5':', '.join(x['table'] for x in b['ranked_tables'][:5]),'verbose_recall_at_5':a['recall_at_5'],'variant_recall_at_5':b['recall_at_5'],'manual_category':'','manual_notes':'','alternative_validity':'not assessed'})
write('review_sample.csv',sample)
print('wrote',len(summary),'summary rows,',len(paired),'paired rows,',len(sample),'human review cases')
