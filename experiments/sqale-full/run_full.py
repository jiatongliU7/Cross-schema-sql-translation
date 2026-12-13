"""Explore table retrieval on SQaLe test questions, grouped by schema."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
import torch
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
VARIANTS = ['verbose', 'evidence_supported', 'structured', 'requirements_list', 'short_ambiguous', 'short_high_level', 'casual', 'spelling_grammar_mistakes']


def tokens(text):
    return set(re.findall(r'[a-z0-9]+', text.lower()))


def schema_tables(ddl, expected):
    tables = {}
    for statement in sqlglot.parse(ddl, error_level='RAISE'):
        if isinstance(statement, exp.Create) and isinstance(statement.this, exp.Schema):
            node = statement.this
            if isinstance(node.this, exp.Table):
                tables[node.this.name] = [c.name for c in node.expressions if isinstance(c, exp.ColumnDef)]
        elif isinstance(statement, exp.Command):
            # Some source schemas contain malformed type definitions. Recover only
            # CREATE TABLE names and column names; never repair the reference SQL.
            raw = str(statement)
            match = re.match(r'(?is)^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([\w"`\[\].-]+)\s*\(', raw)
            if not match:
                continue
            name = match.group(1).split('.')[-1].strip('"`[]')
            body = raw[match.end():]
            parts, start, depth, quote = [], 0, 0, None
            for i, ch in enumerate(body):
                if quote:
                    if ch == quote:
                        quote = None
                elif ch in ('"', "'", '`'):
                    quote = ch
                elif ch == '(':
                    depth += 1
                elif ch == ')':
                    if depth == 0:
                        parts.append(body[start:i]); break
                    depth -= 1
                elif ch == ',' and depth == 0:
                    parts.append(body[start:i]); start = i + 1
            columns = []
            for part in parts:
                token = re.match(r'^\s*([\w"`\[\].-]+)', part)
                if token:
                    col = token.group(1).strip('"`[]')
                    if col.upper() not in {'CONSTRAINT','PRIMARY','FOREIGN','UNIQUE','CHECK','KEY','INDEX'}:
                        columns.append(col)
            if columns:
                tables[name] = columns
    if len(tables) != expected:
        raise ValueError(f'parsed {len(tables)} tables; expected {expected}')
    return tables


def sql_tables(sql, names):
    tree = sqlglot.parse_one(sql, error_level='RAISE')
    scopes = traverse_scope(tree)
    if not scopes:
        raise ValueError('no SELECT scopes')
    found = {obj.name for scope in scopes for _, obj in scope.sources.items() if isinstance(obj, exp.Table)}
    canonical = {n.lower(): n for n in names}
    if not found or any(n.lower() not in canonical for n in found):
        raise ValueError('unresolved SQL tables: ' + ', '.join(sorted(found)))
    return sorted({canonical[n.lower()] for n in found})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=str(ROOT / 'models/spider-run-epoch1'))
    parser.add_argument('--model-label', default='existing_schema_mapping_checkpoint')
    parser.add_argument('--out', default=str(HERE / 'output'))
    parser.add_argument('--max-schemas', type=int, default=0)
    parser.add_argument('--schema-list', help='JSON list of schema IDs to run')
    parser.add_argument('--top-k', type=int, default=10)
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    queries = pq.read_table(HERE / 'data/queries_test.parquet', columns=['question_id','schema_id','sql','questions','difficulty']).to_pylist()
    schemas = pq.read_table(HERE / 'data/schemas_test.parquet', columns=['schema_id','full_schema','number_of_tables']).to_pylist()
    groups = defaultdict(list)
    for q in queries:
        groups[q['schema_id']].append(q)
    if args.schema_list:
        selected = set(json.loads(Path(args.schema_list).read_text()))
        schemas = [s for s in schemas if s['schema_id'] in selected]
    if args.max_schemas:
        schemas = schemas[:args.max_schemas]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()

    def encode(items):
        blocks = []
        with torch.inference_mode():
            for i in range(0, len(items), 16):
                inputs = tokenizer(items[i:i+16], padding=True, truncation=True, max_length=256, return_tensors='pt')
                hidden = model(**inputs).last_hidden_state
                mask = inputs['attention_mask'].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                blocks.append(torch.nn.functional.normalize(pooled, p=2, dim=1).numpy())
        return np.concatenate(blocks)

    counts = Counter()
    totals = defaultdict(lambda: [0, 0.0, 0])
    paired = defaultdict(lambda: [0, 0.0, 0.0])
    errors = []
    with gzip.open(output / 'predictions.jsonl.gz', 'wt', encoding='utf-8') as sink:
        for si, schema in enumerate(schemas):
            sid = schema['schema_id']
            sq = groups.get(sid, [])
            counts['input_questions'] += len(sq)
            try:
                tables = schema_tables(schema['full_schema'], schema['number_of_tables'])
                if not tables:
                    raise ValueError('no tables')
            except Exception as exc:
                counts['schema_failures'] += 1
                counts['questions_in_failed_schemas'] += len(sq)
                errors.append({'schema_id':sid,'error':str(exc)[:500]})
                continue
            names = list(tables)
            descriptions = [n + ': ' + ', '.join(tables[n]) for n in names]
            vocab = [tokens(t) for t in descriptions]
            valid = []
            for q in sq:
                try:
                    gold = sql_tables(q['sql'], names)
                    valid.append((q, gold))
                except Exception as exc:
                    counts['sql_failures'] += 1
                    errors.append({'schema_id':sid,'question_id':q['question_id'],'error':str(exc)[:500]})
            if not valid:
                continue
            counts['valid_questions'] += len(valid)
            items = [(q,g,v,q['questions'].get(v)) for q,g in valid for v in VARIANTS
                     if isinstance(q['questions'].get(v), str) and q['questions'][v].strip()]
            counts['missing_variants'] += len(valid)*len(VARIANTS)-len(items)
            if not items:
                continue
            table_embeddings = encode(descriptions)
            q_embeddings = encode([item[3] for item in items])
            similarities = q_embeddings @ table_embeddings.T
            per_question = defaultdict(dict)
            for i,(q,gold,variant,question) in enumerate(items):
                qw = tokens(question)
                lex_scores = [len(qw & w) for w in vocab]
                lexical = sorted(range(len(names)), key=lambda j: (-lex_scores[j],names[j]))
                neural = sorted(range(len(names)), key=lambda j: (-float(similarities[i,j]),names[j]))
                for method,order,values in [('word_overlap',lexical,lex_scores),(args.model_label,neural,similarities[i])]:
                    top5 = {names[j] for j in order[:5]}
                    recall = len(top5.intersection(gold))/len(gold)
                    all_found = set(gold).issubset(top5)
                    vals = totals[(method,variant)]
                    vals[0]+=1; vals[1]+=recall; vals[2]+=int(all_found)
                    per_question[(q['question_id'],method)][variant] = recall
                    positions = {names[j]:rank+1 for rank,j in enumerate(order)}
                    record = {'question_id':q['question_id'],'schema_id':sid,'difficulty':q['difficulty'],
                        'variant':variant,'method':method,'question':question,'gold_tables':gold,
                        'candidate_count':len(names), 'ranked_tables':[{'table':names[j],'score':float(values[j])} for j in order[:args.top_k]],
                        'gold_ranks':{name:positions[name] for name in gold},'recall_at_5':recall,'all_tables_at_5':all_found}
                    sink.write(json.dumps(record,ensure_ascii=False)+'\n')
            for (qid,method),variants in per_question.items():
                if 'verbose' not in variants:
                    continue
                for variant,value in variants.items():
                    vals=paired[(method,variant)]; vals[0]+=1; vals[1]+=variants['verbose']; vals[2]+=value
            counts['processed_schemas'] += 1
            print(f'{si+1}/{len(schemas)} schemas; {counts["valid_questions"]} valid questions; {time.perf_counter()-started:.1f}s',flush=True)
    summary=[]
    for (method,variant),(n,rec,all_found) in sorted(totals.items()):
        p=paired.get((method,variant),[0,0,0]); pn=p[0]
        summary.append({'method':method,'variant':variant,'questions':n,'mean_recall_at_5':rec/n,
            'all_tables_at_5':all_found/n,'paired_questions':pn,
            'paired_verbose_recall_at_5':p[1]/pn if pn else None,
            'paired_variant_recall_at_5':p[2]/pn if pn else None,
            'paired_change':(p[2]-p[1])/pn if pn else None})
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
    (output/'errors.json').write_text(json.dumps(errors,indent=2))
    counts['seconds'] = round(time.perf_counter()-started,2)
    counts['schemas_requested'] = len(schemas)
    counts['dataset_test_questions_total'] = len(queries)
    counts['model'] = args.model
    counts['model_sha256'] = hashlib.sha256((Path(args.model)/'model.safetensors').read_bytes()).hexdigest() if (Path(args.model)/'model.safetensors').exists() else None
    (output/'metadata.json').write_text(json.dumps(dict(counts),indent=2))
    print(json.dumps(dict(counts),indent=2),flush=True)


if __name__ == '__main__':
    main()
