"""Small exploratory SQaLe table-retrieval timing; not a benchmark."""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import requests
import sqlglot
from sqlglot import exp
import torch
from transformers import AutoModel, AutoTokenizer

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
BASE = 'https://datasets-server.huggingface.co/rows'


def rows(dataset, length):
    r = requests.get(BASE, params={'dataset': 'trl-lab/SQaLe-2-text-to-SQL-' + dataset,
        'config': 'default', 'split': 'test', 'offset': 0, 'length': length}, timeout=60)
    r.raise_for_status()
    return [x['row'] for x in r.json()['rows']]


def words(s):
    return set(re.findall(r'[a-z0-9]+', s.lower()))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=str(ROOT / 'models/spider-run-epoch1'),
                        help='Local model directory or Hugging Face model ID')
    parser.add_argument('--output', default=str(OUT / 'results.local.json'),
                        help='Output JSON path; the committed example is not overwritten')
    args = parser.parse_args()
    timing = {}
    start = time.perf_counter()
    qs = rows('Queries', 30)
    schemas = rows('Schemas', 1)
    timing['download_seconds'] = time.perf_counter() - start
    schema = schemas[0]
    variants = ['verbose', 'spelling_grammar_mistakes']
    qs = [x for x in qs if x['schema_id'] == schema['schema_id']
          and all(isinstance(x['questions'].get(v), str) and x['questions'][v].strip() for v in variants)][:10]
    if not qs:
        raise ValueError('No queries matched the first schema')
    start = time.perf_counter()
    tables = {}
    for stmt in sqlglot.parse(schema['full_schema'], error_level='RAISE'):
        if isinstance(stmt, exp.Create):
            target = stmt.this
            if isinstance(target, exp.Schema) and isinstance(target.this, exp.Table):
                tables[target.this.name] = [c.name for c in target.expressions if isinstance(c, exp.ColumnDef)]
    if len(tables) != schema['number_of_tables']:
        raise ValueError(f'Parsed {len(tables)} tables, expected {schema["number_of_tables"]}')
    names = list(tables)
    texts = [n + ': ' + ', '.join(tables[n]) for n in names]
    clean = []
    for q in qs:
        tree = sqlglot.parse_one(q['sql'])
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        gold = sorted({t.name for t in tree.find_all(exp.Table) if t.name.lower() not in ctes})
        if not gold or not set(gold).issubset(tables):
            raise ValueError(f'Could not align gold tables: {gold}')
        clean.append((q, gold))
    timing['prepare_seconds'] = time.perf_counter() - start
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).eval()
    timing['model_load_seconds'] = time.perf_counter() - start

    def encode(text_list):
        result = []
        with torch.inference_mode():
            for i in range(0, len(text_list), 16):
                inputs = tokenizer(text_list[i:i+16], padding=True, truncation=True, max_length=256, return_tensors='pt')
                output = model(**inputs).last_hidden_state
                mask = inputs['attention_mask'].unsqueeze(-1)
                pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                result.append(torch.nn.functional.normalize(pooled, p=2, dim=1).numpy())
        return np.concatenate(result)

    start = time.perf_counter()
    emb_tables = encode(texts)
    timing['encode_tables_seconds'] = time.perf_counter() - start
    question_texts = [q['questions'][v] for q, _ in clean for v in variants]
    start = time.perf_counter()
    emb_questions = encode(question_texts)
    scores = emb_questions @ emb_tables.T
    timing['encode_questions_and_score_seconds'] = time.perf_counter() - start
    results = []
    start = time.perf_counter()
    for qi, (q, gold) in enumerate(clean):
        for vi, variant in enumerate(variants):
            question = q['questions'][variant]
            qw = words(question)
            lexical = sorted(range(len(names)), key=lambda i: (-len(qw & words(texts[i])), names[i]))
            neural = np.argsort(-scores[qi * len(variants) + vi]).tolist()
            for method, ranking in [('word_overlap', lexical), ('existing_schema_mapping_checkpoint', neural)]:
                predicted = [names[i] for i in ranking[:5]]
                hits = len(set(predicted) & set(gold))
                results.append({'question_id': q['question_id'], 'variant': variant, 'method': method,
                    'question': question, 'gold_tables': gold, 'top5': predicted,
                    'recall_at_5': hits / len(gold), 'all_at_5': hits == len(gold)})
    timing['lexical_and_evaluation_seconds'] = time.perf_counter() - start
    summary = {}
    for method in ['word_overlap', 'existing_schema_mapping_checkpoint']:
        for variant in variants:
            group = [r for r in results if r['method'] == method and r['variant'] == variant]
            summary[method + '/' + variant] = {'mean_recall_at_5': sum(r['recall_at_5'] for r in group)/len(group),
                'all_tables_at_5': sum(r['all_at_5'] for r in group)/len(group)}
    report = {'model': args.model, 'schema_id': schema['schema_id'], 'candidate_tables': len(names), 'questions': len(clean),
        'variants': variants, 'device': 'cpu', 'timing': timing, 'summary': summary, 'results': results}
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k:v for k,v in report.items() if k != 'results'}, indent=2))


if __name__ == '__main__':
    run()
