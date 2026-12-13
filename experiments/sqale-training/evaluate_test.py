"""Evaluate lexical, pretrained and task-fine-tuned SBERT on the same dev queries."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import re
import time
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--data',default=str(HERE/'data/prepared.json'))
p.add_argument('--model',default=str(HERE/'model'))
p.add_argument('--base',default='sentence-transformers/all-MiniLM-L6-v2')
p.add_argument('--output',default=str(HERE/'results'))
args=p.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
groups=[g for g in json.loads(Path(args.data).read_text()) if g['split']=='dev']
splits=json.loads((Path(args.data).parent/'split.json').read_text())
assert not (set(splits['train_schema_ids']) & {g['schema_id'] for g in groups})
models={'pretrained_sbert':SentenceTransformer(args.base),'finetuned_sbert':SentenceTransformer(args.model)}
for m in models.values(): m.max_seq_length=256
variants=['verbose','evidence_supported','structured','requirements_list','short_ambiguous','short_high_level','casual','spelling_grammar_mistakes']
totals=defaultdict(lambda:[0,0.,0]); paired=defaultdict(lambda:[0,0.,0.]); nrecords=0
def tokens(s): return set(re.findall(r'[a-z0-9]+',s.lower()))
started=time.perf_counter()
with gzip.open(out/'predictions.jsonl.gz','wt',encoding='utf-8') as sink:
 for group_idx,g in enumerate(groups):
    tables=g['tables']; names=list(tables)
    desc=[name+': '+', '.join(tables[name]) for name in names]
    vocab=[tokens(s) for s in desc]
    items=[(q,v,q['questions'].get(v)) for q in g['questions'] for v in variants
           if isinstance(q['questions'].get(v),str) and q['questions'][v].strip()]
    if not items: continue
    scores={}
    for name,model in models.items():
        table_vec=model.encode(desc,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
        query_vec=model.encode([x[2] for x in items],batch_size=64,normalize_embeddings=True,show_progress_bar=False)
        scores[name]=query_vec @ table_vec.T
    perq=defaultdict(dict)
    for i,(q,variant,question) in enumerate(items):
        lexical=[len(tokens(question)&v) for v in vocab]
        all_scores={'word_overlap':lexical, **{name:s[i] for name,s in scores.items()}}
        for method,values in all_scores.items():
            order=sorted(range(len(names)),key=lambda j:(-float(values[j]),names[j]))
            gold=set(q['gold_tables']); hits=gold.intersection(names[j] for j in order[:5]); recall=len(hits)/len(gold)
            val=totals[(method,variant)]; val[0]+=1; val[1]+=recall; val[2]+=int(len(hits)==len(gold))
            perq[(q['question_id'],method)][variant]=recall
            positions={names[j]:rank+1 for rank,j in enumerate(order)}
            row={'question_id':q['question_id'],'schema_id':g['schema_id'],'variant':variant,'method':method,
                'question':question,'gold_tables':q['gold_tables'],'candidate_count':len(names),
                'ranked_tables':[{'table':names[j],'score':float(values[j])} for j in order[:10]],
                'gold_ranks':{n:positions[n] for n in gold},'recall_at_5':recall,'all_tables_at_5':len(hits)==len(gold)}
            sink.write(json.dumps(row,ensure_ascii=False)+'\n'); nrecords+=1
    for (_,method),vs in perq.items():
        if 'verbose' in vs:
            for variant,score in vs.items():
                v=paired[(method,variant)]; v[0]+=1; v[1]+=vs['verbose']; v[2]+=score
    if (group_idx+1)%10==0: print(f'{group_idx+1}/{len(groups)} dev schemas; {time.perf_counter()-started:.1f}s',flush=True)
summary=[]
for (method,variant),(n,total,all_tables) in sorted(totals.items()):
    pn,baseline,other=paired[(method,variant)]
    summary.append({'method':method,'variant':variant,'questions':n,'recall_at_5':total/n,'all_tables_at_5':all_tables/n,
        'paired_questions':pn,'paired_verbose_recall_at_5':baseline/pn if pn else None,
        'paired_variant_recall_at_5':other/pn if pn else None,'paired_change':(other-baseline)/pn if pn else None})
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
metadata={'dev_schemas':len(groups),'dev_questions':sum(len(x['questions']) for x in groups),
    'prediction_records':nrecords,'seconds':time.perf_counter()-started,'split':'official test; previously explored',
    'methods':list(models)+['word_overlap'],'variants':variants}
(out/'metadata.json').write_text(json.dumps(metadata,indent=2)); print(json.dumps(metadata,indent=2),flush=True)
