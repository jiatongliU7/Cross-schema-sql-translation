"""BM25 table retrieval on exactly the examples in a recorded test run."""
import argparse, collections, csv, gzip, importlib.util, json, math, re, time
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--schemas',required=True)
parser.add_argument('--predictions',required=True)
parser.add_argument('--leakage',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--k1',type=float,default=1.2)
parser.add_argument('--b',type=float,default=0.75)
a=parser.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('sqale_baseline',HERE.parent.parent/'sqale-full/run_full.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
tokenize=lambda s:re.findall(r'[a-z0-9]+',s.lower())
schemas={x['schema_id']:x for x in pq.read_table(a.schemas,columns=['schema_id','full_schema','number_of_tables']).to_pylist()}
records=collections.defaultdict(list)
with gzip.open(a.predictions,'rt',encoding='utf-8') as f:
 for line in f:
  row=json.loads(line)
  if row['method']=='word_overlap':records[row['schema_id']].append(row)
exclude={r['question_id'] for r in json.loads(Path(a.leakage).read_text())['exact_question_text_matches']}
metrics={mode:collections.defaultdict(lambda:[0,0.,0]) for mode in ('all','excluding_exact_overlap')}
paired={mode:collections.defaultdict(lambda:[0,0.,0.]) for mode in metrics}
start=time.perf_counter(); count=0
with gzip.open(out/'bm25_predictions.jsonl.gz','wt',encoding='utf-8') as sink:
 for schema_idx,(sid,rows) in enumerate(records.items()):
  s=schemas[sid]; tables=base.schema_tables(s['full_schema'],s['number_of_tables']);names=list(tables)
  if any(r['candidate_count'] != len(names) or any(t['table'] not in tables for t in r['ranked_tables']) or any(t not in tables for t in r['gold_tables']) for r in rows):
   raise ValueError(f'Schema mismatch for {sid}; refusing to compare different candidate sets')
  docs=[tokenize(n+': '+', '.join(tables[n])) for n in names]
  freq=[collections.Counter(x) for x in docs]; avg=sum(map(len,docs))/len(docs); df=collections.Counter(t for d in docs for t in set(d)); N=len(docs)
  per_question=collections.defaultdict(dict)
  for row in rows:
   terms=set(tokenize(row['question'])); scores=[]
   for d,tf in zip(docs,freq):
    score=0.
    for term in terms:
     count_term=tf.get(term,0)
     if count_term:
      idf=math.log(1+(N-df[term]+0.5)/(df[term]+0.5))
      score+=idf*count_term*(a.k1+1)/(count_term+a.k1*(1-a.b+a.b*len(d)/avg))
    scores.append(score)
   order=sorted(range(N),key=lambda j:(-scores[j],names[j])); gold=set(row['gold_tables']); hit=gold.intersection(names[j] for j in order[:5]);recall=len(hit)/len(gold); positions={names[j]:i+1 for i,j in enumerate(order)}
   result={**row,'method':'bm25','ranked_tables':[{'table':names[j],'score':scores[j]} for j in order[:10]],'gold_ranks':{n:positions[n] for n in sorted(gold)},'recall_at_5':recall,'all_tables_at_5':len(hit)==len(gold)}
   sink.write(json.dumps(result,ensure_ascii=False)+'\n');count+=1
   for mode in metrics:
    if mode=='excluding_exact_overlap' and row['question_id'] in exclude:continue
    x=metrics[mode][row['variant']];x[0]+=1;x[1]+=recall;x[2]+=int(len(hit)==len(gold));per_question[(mode,row['question_id'])][row['variant']]=recall
  for (mode,_),vs in per_question.items():
   if 'verbose' in vs:
    for variant,score in vs.items():
     z=paired[mode][variant];z[0]+=1;z[1]+=vs['verbose'];z[2]+=score
  if (schema_idx+1)%100==0:print(schema_idx+1,'/',len(records),'schemas',flush=True)
for mode in metrics:
 rows=[]
 for v,(n,total,all_found) in sorted(metrics[mode].items()):
  pn,x,y=paired[mode][v]
  rows.append({'method':'bm25','variant':v,'questions':n,'recall_at_5':total/n,'all_tables_at_5':all_found/n,'paired_questions':pn,'paired_verbose_recall_at_5':x/pn if pn else None,'paired_variant_recall_at_5':y/pn if pn else None,'paired_change':(y-x)/pn if pn else None})
 with (out/f'bm25_{mode}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps({'schemas':len(records),'records':count,'k1':a.k1,'b':a.b,'seconds':time.perf_counter()-start},indent=2))
