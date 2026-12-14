"""Find lexical near-duplicates using word 3-gram Jaccard (heuristic, not semantic)."""
import collections, json, re
from pathlib import Path
import pyarrow.parquet as pq
here=Path(__file__).resolve().parent
root=here.parent if here.name=='audit' else here
ids=set(json.loads((root/'full-run/data/train_question_ids.json').read_text()))
train=pq.read_table(root/'data/queries_train_0000.parquet',columns=['question_id','questions']).to_pylist()
test=pq.read_table(root.parent/'sqale-full/data/queries_test.parquet',columns=['question_id','questions']).to_pylist()
def grams(s):
 tokens=re.findall(r'[a-z0-9]+',str(s or '').lower())
 return set(zip(tokens,tokens[1:],tokens[2:])) if len(tokens)>=8 else set()
items=[]; index=collections.defaultdict(list)
for row in train:
 if row['question_id'] not in ids:continue
 g=grams(row['questions']['verbose'])
 if not g:continue
 i=len(items);items.append((row['question_id'],g))
 for x in g:index[x].append(i)
out=[]
for row in test:
 g=grams(row['questions'].get('verbose'))
 if not g:continue
 counts=collections.Counter()
 for x in g:
  for i in (index.get(x,[]) if len(index.get(x,[]))<=1000 else []):counts[i]+=1
 best=[]
 for i,n in counts.items():
  tg=items[i][1]; common=len(g & tg); score=common/(len(g)+len(tg)-common)
  if score>=.85:best.append((score,items[i][0]))
 if best:out.append({'test_question_id':row['question_id'],'matches':sorted(best,reverse=True)[:5]})
(root/'test-run/near_duplicates.json').write_text(json.dumps({'method':'word 3-gram Jaccard >= 0.85; verbose only; minimum 8 tokens; candidate generation skips trigrams with over 1000 postings','matches':out},indent=2));print('test questions with lexical near matches:',len(out))
