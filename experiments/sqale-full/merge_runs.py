"""Merge disjoint original and recovered-schema runs and recompute paired metrics."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('original')
parser.add_argument('retry')
parser.add_argument('destination')
args = parser.parse_args()
original, retry, destination = map(Path, (args.original, args.retry, args.destination))
destination.mkdir(parents=True, exist_ok=True)
totals = defaultdict(lambda: [0,0.,0])
per_question = defaultdict(dict)
schemas = set()
with gzip.open(destination/'predictions.jsonl.gz','wt',encoding='utf-8') as out:
    for directory in (original,retry):
        with gzip.open(directory/'predictions.jsonl.gz','rt',encoding='utf-8') as source:
            for line in source:
                row=json.loads(line); out.write(line); schemas.add(row['schema_id'])
                key=(row['method'],row['variant']); t=totals[key]
                t[0]+=1; t[1]+=row['recall_at_5']; t[2]+=int(row['all_tables_at_5'])
                per_question[(row['schema_id'],row['question_id'],row['method'])][row['variant']]=row['recall_at_5']
paired=defaultdict(lambda:[0,0.,0.])
for (_,_,method), variants in per_question.items():
    if 'verbose' in variants:
        for variant,value in variants.items():
            p=paired[(method,variant)]; p[0]+=1; p[1]+=variants['verbose']; p[2]+=value
summary=[]
for (method,variant),(n,total,all_found) in sorted(totals.items()):
    pn,base,value=paired[(method,variant)]
    summary.append({'method':method,'variant':variant,'questions':n,'mean_recall_at_5':total/n,
        'all_tables_at_5':all_found/n,'paired_questions':pn,
        'paired_verbose_recall_at_5':base/pn if pn else None,
        'paired_variant_recall_at_5':value/pn if pn else None,
        'paired_change':(value-base)/pn if pn else None})
with (destination/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
first=json.loads((original/'metadata.json').read_text()); second=json.loads((retry/'metadata.json').read_text())
recovered=set(json.loads((retry.parent/'retry_schema_ids.json').read_text()))
errors=[e for e in json.loads((original/'errors.json').read_text()) if not ('question_id' not in e and e['schema_id'] in recovered)]
errors+=json.loads((retry/'errors.json').read_text())
(destination/'errors.json').write_text(json.dumps(errors,indent=2))
metadata={'dataset_test_questions_total':first['dataset_test_questions_total'],
    'schemas_in_predictions':len(schemas),'valid_questions':first['valid_questions']+second['valid_questions'],
    'missing_variants':first.get('missing_variants',0)+second.get('missing_variants',0),
    'remaining_schema_failures':sum('question_id' not in e for e in errors),
    'sql_failures':sum('question_id' in e for e in errors),
    'original_seconds':first['seconds'],'retry_seconds':second['seconds'],
    'recovered_schemas_attempted':len(recovered),'model':first['model'],'model_sha256':first['model_sha256']}
(destination/'metadata.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
