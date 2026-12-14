"""Re-evaluate saved test questions using one frozen schema snapshot for all methods."""
import argparse, collections, csv, gzip, hashlib, importlib.util, json, math, os, re, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import sqlglot, torch, transformers
from transformers import AutoModel, AutoTokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
p=argparse.ArgumentParser()
p.add_argument('--output',default=str(ROOT/'work/unified-run'))
p.add_argument('--predictions',default=str(ROOT/'results/unified/predictions.jsonl.gz'))
p.add_argument('--snapshot',default=str(ROOT/'results/unified/schema_snapshot.json.gz'))
p.add_argument('--pretrained',default=str(ROOT/'models/pretrained-all-MiniLM-L6-v2'))
p.add_argument('--finetuned',default=str(ROOT/'experiments/sqale-training/full-run/model'))
p.add_argument('--max-schemas',type=int,default=0)
p.add_argument('--threads',type=int,default=4)
a=p.parse_args(); torch.set_num_threads(a.threads)
out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('base',ROOT/'experiments/sqale-full/run_full.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
token=lambda s:re.findall(r'[a-z0-9]+',s.lower())
leak=json.loads((ROOT/'experiments/sqale-training/leakage.json').read_text())
excluded={x['question_id'] for x in leak['exact_question_text_matches']}
groups=collections.defaultdict(list)
with gzip.open(a.predictions,'rt') as f:
 for line in f:
  r=json.loads(line)
  if r['method']=='word_overlap' and r['question_id'] not in excluded: groups[r['schema_id']].append(r)
with gzip.open(a.snapshot, 'rt', encoding='utf8') as f: frozen=json.load(f)
ids=sorted(groups)
if a.max_schemas: ids=ids[:a.max_schemas]
snapshot={}
for sid in ids:
 tables=frozen[sid]; names=set(tables)
 for r in groups[sid]:
  if r['candidate_count']!=len(names) or not set(r['gold_tables'])<=names or not {x['table'] for x in r['ranked_tables']}<=names: raise ValueError('Inconsistent schema '+sid)
 snapshot[sid]=tables
snapshot_path=out/'schema_snapshot.json.gz'
with gzip.open(snapshot_path,'wt',encoding='utf8') as f:json.dump(snapshot,f,sort_keys=True,ensure_ascii=False,separators=(',',':'))
snapshot_hash=hashlib.sha256(json.dumps(snapshot,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
models={}
for name,path in [('pretrained_sbert',Path(a.pretrained)),('finetuned_sbert',Path(a.finetuned))]:
 models[name]=(AutoTokenizer.from_pretrained(path,local_files_only=True),AutoModel.from_pretrained(path,local_files_only=True).eval())
def encode(pair,texts):
 tok,model=pair; result=[]
 with torch.inference_mode():
  for i in range(0,len(texts),32):
   v=tok(texts[i:i+32],padding=True,truncation=True,max_length=256,return_tensors='pt');h=model(**v).last_hidden_state;mask=v['attention_mask'].unsqueeze(-1);pool=(h*mask).sum(1)/mask.sum(1).clamp(min=1e-9);result.append(torch.nn.functional.normalize(pool,dim=1).numpy())
 return np.concatenate(result)
start=time.time(); count=0
with gzip.open(out/'predictions.jsonl.gz','wt',encoding='utf8') as sink:
 for idx,sid in enumerate(ids):
  tables=snapshot[sid];names=list(tables);desc=[n+': '+', '.join(tables[n]) for n in names]; docs=[token(d) for d in desc]; voc=[set(d) for d in docs]; freqs=[collections.Counter(d) for d in docs]; df=collections.Counter(t for d in docs for t in set(d)); avg=sum(map(len,docs))/len(docs);N=len(docs); items=groups[sid]
  scores={name:encode(pair,[r['question'] for r in items]) @ encode(pair,desc).T for name,pair in models.items()}
  for i,r in enumerate(items):
   query=set(token(r['question'])); word=[len(query&v) for v in voc];bm=[]
   for d,tf in zip(docs,freqs):
    bm.append(sum(math.log(1+(N-df[t]+.5)/(df[t]+.5))*tf[t]*2.2/(tf[t]+1.2*(.25+.75*len(d)/avg)) for t in query if tf[t]))
   for method,vals in [('word_overlap',word),('bm25',bm),*((m,x[i]) for m,x in scores.items())]:
    order=sorted(range(N),key=lambda j:(-float(vals[j]),names[j]));gold=set(r['gold_tables']);hits=gold & {names[j] for j in order[:5]};positions={names[j]:k+1 for k,j in enumerate(order)}
    row={k:r[k] for k in ('question_id','schema_id','variant','question','gold_tables','candidate_count')};row.update(method=method,ranked_tables=[{'table':names[j],'score':float(vals[j])} for j in order[:10]],gold_ranks={n:positions[n] for n in sorted(gold)},recall_at_5=len(hits)/len(gold),all_tables_at_5=len(hits)==len(gold));sink.write(json.dumps(row,ensure_ascii=False)+'\n');count+=1
  print(f'{idx+1}/{len(ids)} schemas; {count} predictions; {time.time()-start:.1f}s',flush=True)
meta={'schemas':len(ids),'prediction_records':count,'excluded_question_ids':len(excluded),'schema_snapshot_sha256_canonical_json':snapshot_hash,'seconds':time.time()-start,'torch':torch.__version__,'transformers':transformers.__version__,'sqlglot':sqlglot.__version__,'bm25':{'k1':1.2,'b':.75},'threads':a.threads,'models':{name:hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest() for name,path in [('pretrained',Path(a.pretrained)),('finetuned',Path(a.finetuned))]}}
(out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
