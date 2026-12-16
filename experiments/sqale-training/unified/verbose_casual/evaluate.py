"""Run all four rankers locally and compare both original versions with the frozen run."""

from collections import Counter
from pathlib import Path
import argparse, gzip, hashlib, json, math
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sample import words
from files import (
    METHODS,
    UNIFIED,
    PRETRAINED,
    FINETUNED,
    DATA,
    WORK,
    read_sample,
    new_output,
    save_rankings,
)

HASHES = [
    "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "ccd1e940420e621b26de3858345fffe1a7053309a9ab34417a5be27dc6e75d4a",
]


def digest(x):
    return hashlib.sha256(x).hexdigest()


def lexical(documents, questions):
    docs = [words(t) for t in documents]
    n = len(docs)
    size = sum(map(len, docs)) / n
    tf = [Counter(d) for d in docs]
    df = Counter(w for d in docs for w in set(d))
    out = [[], []]
    for question in questions:
        q = set(words(question))
        out[0].append([len(q & set(x)) for x in docs])
        out[1].append(
            [
                sum(
                    math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    * f[t]
                    * 2.2
                    / (f[t] + 1.2 * (0.25 + 0.75 * len(doc) / size))
                    for t in sorted(q)
                    if f[t]
                )
                for doc, f in zip(docs, tf)
            ]
        )
    return out


def neural(path, expected):
    assert digest((path / "model.safetensors").read_bytes()) == expected
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()

    @torch.inference_mode()
    def encode(texts):
        result = []
        for a in range(0, len(texts), 32):
            v = tok(
                texts[a : a + 32],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            x = model(**v).last_hidden_state
            mask = v["attention_mask"].unsqueeze(-1)
            pooled = (x * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            result.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        return np.concatenate(result)

    def scores(docs, questions):
        lengths = [len(v) for v in tok(questions, truncation=False)["input_ids"]]
        assert max(lengths) <= 256
        vals = np.einsum("ij,kj->ik", encode(questions), encode(docs), optimize=False)
        assert np.isfinite(vals).all() and np.max(np.abs(vals)) <= 1.0001
        return vals, lengths

    return scores


def rank(names, gold, values):
    order = sorted(range(len(names)), key=lambda i: (-float(values[i]), names[i]))
    sorted_names = [names[i] for i in order]
    top = sorted_names[:5]
    return dict(
        top=top,
        ranks={n: sorted_names.index(n) + 1 for n in gold},
        r5=len(set(gold) & set(top)) / len(gold),
    )


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified", type=Path, default=UNIFIED)
    ap.add_argument(
        "--sample", type=Path, default=DATA, help="Directory with sample.jsonl"
    )
    ap.add_argument("--out", type=Path, default=WORK / "rerun")
    ap.add_argument("--pretrained", type=Path, default=PRETRAINED)
    ap.add_argument("--finetuned", type=Path, default=FINETUNED)
    args = ap.parse_args()
    new_output(args.out)
    torch.set_num_threads(4)
    with gzip.open(
        args.unified / "schema_snapshot.json.gz", "rt", encoding="utf8"
    ) as f:
        sp = json.load(f)
    assert (
        digest(
            json.dumps(
                sp, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode()
        )
        == "48ae09862f339e5cd3fddcb52401d82afd9c4f0b2f73068ff04b35ba0fe8498a"
    )
    items = read_sample(args.sample)
    selected = {r["question_id"] for r in items}
    original = {}
    with gzip.open(args.unified / "predictions.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["question_id"] in selected and r["variant"] in ("verbose", "casual"):
                key = r["question_id"], r["method"], r["variant"]
                assert key not in original
                original[key] = r
    print("original records", len(original), flush=True)
    assert len(original) == 8 * len(items)
    results = {}
    for step in range(3):
        if step > 0:
            path = args.pretrained if step == 1 else args.finetuned
            score = neural(path, HASHES[step - 1])
        for j, row in enumerate(items):
            code = row["id"]
            schema = sp[row["schema_id"]]
            names = list(schema)
            assert len(names) == row["candidate_count"]
            docs = [t + ": " + ", ".join(schema[t]) for t in names]
            texts = list(row["versions"].values())
            if step == 0:
                results[code] = {
                    v: dict(tokens=len(words(q)), methods={})
                    for v, q in row["versions"].items()
                }
                scores = dict(zip(METHODS[:2], lexical(docs, texts)))
            else:
                vals, lengths = score(docs, texts)
                scores = {METHODS[step + 1]: vals}
            for ix, ver in enumerate(row["versions"]):
                dst = results[code][ver]
                if step:
                    assert dst.setdefault("subwords", lengths[ix]) == lengths[ix]
                for method, table in scores.items():
                    dst["methods"][method] = rank(names, row["gold_tables"], table[ix])
            if (j + 1) % 40 == 0:
                print("pass", step, "schemas", j + 1, flush=True)
        if step:
            del score
    checks = Counter()
    for row in items:
        for ver in ("verbose", "casual"):
            for method in METHODS:
                gold = original[row["question_id"], method, ver]
                assert (
                    gold["question"] == row["versions"][ver]
                    and gold["schema_id"] == row["schema_id"]
                )
                assert set(gold["gold_tables"]) == set(row["gold_tables"])
                pred = results[row["id"]][ver]["methods"][method]
                checks["ordered_top5"] += pred["top"] == [
                    x["table"] for x in gold["ranked_tables"][:5]
                ]
                checks["reference_ranks"] += pred["ranks"] == gold["gold_ranks"]
                checks["recall"] += pred["r5"] == gold["recall_at_5"]
    print("matches", dict(checks), "total per check", len(original), flush=True)
    assert all(
        n == len(original) for n in checks.values()
    ), "Reference comparison failed. Check model versions and input snapshot."
    if args.out.resolve() != args.sample.resolve():
        (args.out / "sample.jsonl").write_bytes(
            (args.sample / "sample.jsonl").read_bytes()
        )
    save_rankings(args.out, results)
    versions = sum(len(q) for q in results.values())
    print(
        "versions",
        versions,
        "rankings",
        4 * versions,
        "longest question",
        max(v["subwords"] for q in results.values() for v in q.values()),
    )


if __name__ == "__main__":
    run()
