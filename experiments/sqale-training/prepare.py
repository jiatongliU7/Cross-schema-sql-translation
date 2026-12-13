"""Build deterministic, schema-disjoint training and development data."""
import importlib.util
import json
import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sqale_baseline', HERE.parent/'sqale-full/run_full.py')
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
logging.getLogger('sqlglot').setLevel(logging.ERROR)
rng = random.Random(42)
schemas = pq.read_table(HERE/'data/schemas_train_0000.parquet', columns=['schema_id','full_schema','number_of_tables']).to_pylist()
queries = pq.read_table(HERE/'data/queries_train_0000.parquet', columns=['question_id','schema_id','sql','questions','difficulty']).to_pylist()
groups = defaultdict(list)
for q in queries:
    groups[q['schema_id']].append(q)
ids = sorted(s['schema_id'] for s in schemas if s['schema_id'] in groups)
rng.shuffle(ids)
dev_ids = set(ids[:max(1, round(len(ids)*0.2))])
train_ids = set(ids)-dev_ids
assert not dev_ids & train_ids
selected = []
errors = []
counts = Counter()
for schema in schemas:
    sid = schema['schema_id']
    if sid not in train_ids and sid not in dev_ids:
        continue
    split = 'dev' if sid in dev_ids else 'train'
    try:
        tables = baseline.schema_tables(schema['full_schema'], schema['number_of_tables'])
        if not tables:
            raise ValueError('no tables')
    except Exception as e:
        counts[split+'_schema_failures'] += 1
        errors.append({'schema_id':sid,'error':str(e)[:400]})
        continue
    valid=[]
    for q in groups[sid]:
        try:
            gold=baseline.sql_tables(q['sql'],tables)
            v=q['questions'].get('verbose')
            if not isinstance(v,str) or not v.strip():
                counts[split+'_missing_verbose']+=1; continue
            if re.fullmatch(r'\s*(?:#+\s*|\*\*)?(?:simple|moderate|hard)(?:\s+questions)?(?:\*\*)?\s*', v, flags=re.I):
                counts[split+'_header_only']+=1; continue
            valid.append({'question_id':q['question_id'],'schema_id':sid,'difficulty':q['difficulty'],
                'questions':q['questions'],'gold_tables':gold})
        except Exception as e:
            counts[split+'_sql_failures']+=1
            errors.append({'schema_id':sid,'question_id':q['question_id'],'error':str(e)[:400]})
    if not valid:
        continue
    selected.append({'split':split,'schema_id':sid,'tables':tables,'questions':valid})
    counts[split+'_valid_schemas']+=1
    counts[split+'_valid_questions']+=len(valid)
    if counts[split+'_valid_schemas'] % 50 == 0:
        print(split,counts[split+'_valid_schemas'],'schemas',flush=True)
out=HERE/'data/prepared.json'
out.write_text(json.dumps(selected,ensure_ascii=False))
(HERE/'data/split.json').write_text(json.dumps({'seed':42,'source':'first official train schema parquet shard','train_schema_ids':sorted(train_ids),'dev_schema_ids':sorted(dev_ids)},indent=2))
(HERE/'data/prepare_errors.json').write_text(json.dumps(errors,indent=2))
counts['input_schema_count']=len(ids)
print(json.dumps(dict(counts),indent=2),flush=True)
(HERE/'data/prepare_counts.json').write_text(json.dumps(dict(counts),indent=2))
