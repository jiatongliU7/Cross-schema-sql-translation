"""Re-score the two examples separately from the 120-question analysis."""

import argparse
from pathlib import Path
import json
import gzip
from sample import words
from files import (
    METHODS,
    UNIFIED,
    PRETRAINED,
    FINETUNED,
    DATA,
    WORK,
    read_rankings,
    read_sample,
    new_output,
)
from evaluate import neural, lexical, rank, HASHES
import torch


def run(args, case):
    row = next(s for s in read_sample(args.data) if s["id"] == case)
    baseline = read_rankings(args.data)[case]
    q = row["versions"]["verbose"]
    rel = "belong to the job named 'Backup_DDL_Statements_Beta' and "
    cond = " and have already been marked as completed"
    texts = {
        "original": q,
        "casual": row["versions"]["casual"],
        "hello": row["versions"]["hello"],
        "hey": row["versions"]["hey"],
        "verb": row["versions"]["synonym"],
        "entity_drop": row["versions"]["omitted"],
    }
    if case == "E02":
        assert rel in q and cond in q
        texts.update(
            relation=q.replace("belong to", "fall under"),
            condition=q.replace("completed", "finished"),
            condition_drop=q.replace(cond, ""),
            relation_and_entity_drop=q.replace(rel, ""),
        )
    else:
        restored = row["versions"]["restored"]
        assert "event named" in restored
        texts.update(
            restored=restored,
            neutral=restored.replace("event named", "one named"),
            event_called=restored.replace("event named", "event called"),
            event_only=restored.replace("event named", "event"),
        )
    with gzip.open(
        args.unified / "schema_snapshot.json.gz", "rt", encoding="utf8"
    ) as f:
        schema = json.load(f)[row["schema_id"]]
    names = list(schema)
    docs = [t + ": " + ", ".join(schema[t]) for t in names]
    questions = list(texts.values())
    s = lexical(docs, questions)
    torch.set_num_threads(3)
    for path, sha in zip((args.pretrained, args.finetuned), HASHES):
        out, lens = neural(path, sha)(docs, questions)
        s.append(out)
    res = {}
    for i, (name, text) in enumerate(texts.items()):
        res[name] = dict(
            text=text,
            tokens=len(words(text)),
            subwords=lens[i],
            methods={
                m: rank(names, row["gold_tables"], s[j][i])
                for j, m in enumerate(METHODS)
            },
        )
    for k, v in [
        ("original", "verbose"),
        ("casual", "casual"),
        ("hello", "hello"),
        ("hey", "hey"),
        ("entity_drop", "omitted"),
        ("verb", "synonym"),
    ]:
        assert res[k]["methods"] == baseline[v]["methods"]
    if case == "E12":
        assert res["restored"]["methods"] == baseline["restored"]["methods"]
    (args.out / ("example_" + case + ".json")).write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf8"
    )
    for k, v in res.items():
        print(
            k,
            v["tokens"],
            v["subwords"],
            [x["r5"] for x in v["methods"].values()],
            v["methods"][METHODS[-1]]["ranks"],
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=DATA)
    a.add_argument("--unified", type=Path, default=UNIFIED)
    a.add_argument("--out", type=Path, default=WORK / "examples")
    a.add_argument("--pretrained", type=Path, default=PRETRAINED)
    a.add_argument("--finetuned", type=Path, default=FINETUNED)
    args = a.parse_args()
    new_output(args.out)
    for case in ("E02", "E12"):
        run(args, case)
