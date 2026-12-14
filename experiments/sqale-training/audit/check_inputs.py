"""Audit saved SQaLe IDs and predictions; does not establish semantic independence."""
import collections, gzip, json, re
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text())
def rows(p):
    with gzip.open(p, 'rt', encoding='utf8') as f:
        for line in f: yield json.loads(line)
def normalized(s): return ' '.join(s.lower().split())
train_ids_list=read(ROOT/'full-run/data/train_question_ids.json')
train_ids=set(train_ids_list)
split=read(ROOT/'full-run/data/split.json')
train_schemas=set(split['train_schema_ids']); dev_schemas=set(split['dev_schema_ids'])
dev_rows=list(rows(ROOT/'full-run/results/predictions.jsonl.gz'))
dev_ids={r['question_id'] for r in dev_rows}
actual_dev_schemas={r['schema_id'] for r in dev_rows}
# IDs encode schema IDs in the recorded SQaLe version. Count exceptions, rather than silently guessing.
parsed={}; invalid=[]
for q in train_ids:
    m=re.match(r'^(schema_\d+)_', q)
    if m: parsed[q]=m.group(1)
    else: invalid.append(q)
train_actual_schemas=set(parsed.values())
queryfile=ROOT/'data/queries_train_0000.parquet'
partial_train_text={}; partial_dev_text={}
for rec in pq.read_table(queryfile, columns=['question_id','questions']).to_pylist():
    qid=rec['question_id']; questions=rec.get('questions') or {}; text=questions.get('verbose')
    if not isinstance(text,str) or not text.strip(): continue
    if qid in train_ids: partial_train_text[qid]=normalized(text)
    if qid in dev_ids: partial_dev_text[qid]=normalized(text)
lookup=collections.defaultdict(list)
for qid,text in partial_train_text.items(): lookup[text].append(qid)
text_matches=[{'dev_question_id':qid,'training_question_ids':lookup[text]} for qid,text in partial_dev_text.items() if text in lookup]
methods=collections.defaultdict(dict); duplicates=collections.Counter()
for file in [ROOT/'test-run/results/predictions.jsonl.gz', ROOT/'bm25/results/bm25_predictions.jsonl.gz']:
 for r in rows(file):
    method=r['method']; key=(r['question_id'],r['variant'])
    if key in methods[method]: duplicates[method]+=1
    methods[method][key]=r
ref=methods['word_overlap']; reference_keys=set(ref)
comparison={}
fields=['schema_id','question','gold_tables','candidate_count']
for method,items in sorted(methods.items()):
 keys=set(items); mismatch=collections.Counter(); examples={}
 for key in keys & reference_keys:
    a,b=ref[key],items[key]
    for field in fields:
     if a[field]!=b[field]:
      mismatch[field]+=1; examples.setdefault(field, list(key))
 comparison[method]={'records':len(items),'duplicate_keys':duplicates[method], 'missing_vs_word_overlap':len(reference_keys-keys),'extra_vs_word_overlap':len(keys-reference_keys),'field_mismatches':dict(mismatch),'example_mismatches':examples}
train={'recorded_training_id_count':len(train_ids_list),'unique_training_ids':len(train_ids),'id_without_parseable_schema':len(invalid),'recorded_train_schema_ids':len(train_schemas),'recorded_dev_schema_ids':len(dev_schemas),'recorded_train_dev_schema_overlap':len(train_schemas & dev_schemas),'actual_training_schemas_from_ids':len(train_actual_schemas),'actual_development_schemas_in_predictions':len(actual_dev_schemas),'training_dev_question_id_overlap':len(train_ids & dev_ids),'training_dev_schema_overlap':len(train_actual_schemas & actual_dev_schemas),'training_schemas_outside_recorded_train_split':len(train_actual_schemas-train_schemas),'development_schemas_outside_recorded_dev_split':len(actual_dev_schemas-dev_schemas),'development_question_ids':len(dev_ids),'first_shard_train_questions_checked_for_text':len(partial_train_text),'first_shard_dev_questions_checked_for_text':len(partial_dev_text),'first_shard_dev_exact_verbose_text_matches':len(text_matches),'first_shard_exact_matches_examples':text_matches[:10]}
report={'train_dev':train,'test_input_fields':comparison,'limitations':['Training question schema IDs extracted from SQaLe question IDs; no complete independent training schema provenance saved.','Text overlap checked only against locally available first query shard and verbose texts; no semantic duplicate audit.','Predictions save candidate counts and top ten, not the full table list or column descriptions. Full candidate and schema input equality cannot be proven from predictions alone.','BM25 was run using newly parsed schemas; SBERT used an earlier parsing environment.']}
out=ROOT/'audit/audit_results.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
