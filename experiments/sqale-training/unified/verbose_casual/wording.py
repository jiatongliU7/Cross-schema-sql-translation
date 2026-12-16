"""Describe natural SQaLe-2 variants and paired retrieval changes without retraining."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from files import DATA, METHODS, UNIFIED, WORK, new_output, write_csv
from sample import words

VARIANTS = ("verbose", "casual", "spelling_grammar_mistakes", "short_ambiguous")
CACHE = "wording_pairs.jsonl.gz"
SEED = 4705
DRAWS = 10000


def vocabulary(schema, names):
    return set(words(" ".join(" ".join([name, *schema[name]]) for name in names)))


def features(text, full, ref):
    toks = words(text)
    distinct = set(toks)
    lead = toks[1:] if toks[:1] == ["hey"] else toks
    return {
        "length": len(toks),
        "unique": len(distinct),
        "schema_hits": len(distinct & full),
        "ref_hits": len(distinct & ref),
        "request": int(lead[:2] in (["can", "you"], ["could", "you"])),
        "hey": int(toks[:1] == ["hey"]),
    }


def extract(folder):
    with gzip.open(folder / "schema_snapshot.json.gz", "rt", encoding="utf8") as f:
        schemas = json.load(f)
    vocab = {s: vocabulary(schema, schema) for s, schema in schemas.items()}
    by_id = {}
    gold_sets = {}
    question_text = {}
    with gzip.open(folder / "predictions.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            v = r["variant"]
            if v not in VARIANTS:
                continue
            k, s, m = r["question_id"], r["schema_id"], r["method"]
            assert m in METHODS and s in vocab
            assert len(schemas[s]) == r["candidate_count"]
            gold = set(r["gold_tables"])
            assert gold and gold <= set(schemas[s])
            assert gold_sets.setdefault(k, gold) == gold
            assert question_text.setdefault((k, v), r["question"]) == r["question"]
            item = by_id.setdefault(k, dict(question_id=k, schema_id=s, variants={}))
            assert item["schema_id"] == s
            if v not in item["variants"]:
                feat = features(r["question"], vocab[s], vocabulary(schemas[s], gold))
                item["variants"][v] = dict(**feat, r5={})
            scores = item["variants"][v]["r5"]
            assert m not in scores
            predicted = {t["table"] for t in r["ranked_tables"][:5]}
            assert predicted <= set(schemas[s])
            score = len(gold & predicted) / len(gold)
            assert score == r["recall_at_5"]
            scores[m] = score
    rows = [
        by_id[k] for k in sorted(by_id) if set(by_id[k]["variants"]) == set(VARIANTS)
    ]
    verify(rows)
    with (folder / "paired.csv").open(encoding="utf-8-sig", newline="") as f:
        targets = {(r["variant"], r["method"]): r for r in csv.DictReader(f)}
    for v in VARIANTS[1:]:
        for m in METHODS:
            expected = targets[v, m]
            x = np.array(
                [[r["variants"][t]["r5"][m] for t in ("verbose", v)] for r in rows]
            )
            delta = x[:, 1] - x[:, 0]
            assert len(rows) == int(expected["paired_questions"])
            assert int(expected["paired_schemas"]) == 416
            for key, val in [
                ("verbose_recall_at_5", x[:, 0].mean()),
                ("variant_recall_at_5", x[:, 1].mean()),
                ("change", delta.mean()),
                ("worse", (delta < 0).sum()),
                ("same", (delta == 0).sum()),
                ("better", (delta > 0).sum()),
            ]:
                assert abs(float(expected[key]) - val) < 1e-10, (v, m, key)
    print("All 12 original method-by-variant comparisons match paired.csv.")
    return rows


def verify(rows):
    assert len(rows) == len({r["question_id"] for r in rows}) == 7020
    assert len({r["schema_id"] for r in rows}) == 416
    for r in rows:
        assert set(r["variants"]) == set(VARIANTS)
        for t in r["variants"].values():
            assert 0 <= t["ref_hits"] <= t["schema_hits"] <= t["unique"] <= t["length"]
            assert t["unique"] > 0 and set(t["r5"]) == set(METHODS)
            assert all(0 <= v <= 1 for v in t["r5"].values())


def save(rows, folder):
    with (folder / CACHE).open("wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as out:
            for r in rows:
                out.write(
                    (
                        json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n"
                    ).encode()
                )


def profile(rows):
    out = []
    for key in VARIANTS:
        vs = [r["variants"][key] for r in rows]
        result = dict(
            variant=key,
            pairs=len(rows),
            schemas=len({r["schema_id"] for r in rows}),
            mean_tokens=mean(x["length"] for x in vs),
            median_tokens=median(x["length"] for x in vs),
            can_or_could_you_pct=100 * mean(x["request"] for x in vs),
            hey_pct=100 * mean(x["hey"] for x in vs),
        )
        for kind in ("schema", "ref"):
            result[kind + "_hits_mean"] = mean(x[kind + "_hits"] for x in vs)
            result[kind + "_share_pct"] = 100 * mean(
                x[kind + "_hits"] / x["unique"] for x in vs
            )
        result.update(
            {m + "_r5_pct": 100 * mean(x["r5"][m] for x in vs) for m in METHODS}
        )
        out.append(result)
    return out


def direction(v, c, k):
    # Compare fractions via integer products so exact ties remain ties.
    if k.endswith("_share"):
        hit = k.replace("_share", "_hits")
        d = c[hit] * v["unique"] - v[hit] * c["unique"]
    else:
        d = c[k] - v[k]
    return "lower" if d < 0 else "higher" if d > 0 else "same"


def stratify(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        v, c = (r["variants"][k] for k in VARIANTS[:2])
        length = direction(v, c, "length")
        groups["all", "none", "all"].append(i)
        groups["all", "length", length].append(i)
        for k in ("schema_hits", "ref_hits", "schema_share", "ref_share"):
            level = direction(v, c, k)
            groups["all", k, level].append(i)
            if k.endswith("_hits"):
                groups[length + "_length", k, level].append(i)
    return groups


def paired_results(rows):
    # Resampling the same schemas for all cells preserves within-schema dependence.
    schema, ix = np.unique([r["schema_id"] for r in rows], return_inverse=True)
    size = len(schema)
    weights = (
        np.random.default_rng(SEED)
        .multinomial(size, np.full(size, 1 / size), DRAWS)
        .astype(float)
    )
    x = np.array(
        [
            [[r["variants"][v]["r5"][m] * 100 for m in METHODS] for v in VARIANTS[:2]]
            for r in rows
        ]
    )
    diff = x[:, 1] - x[:, 0]
    out = []
    draws = {}
    centers = {}
    for name, selected in sorted(stratify(rows).items()):
        scope, measure, direction_label = name
        ids = ix[selected]
        before, after = x[selected].mean(axis=0)
        delta = diff[selected].mean(axis=0)
        n = np.bincount(ids, minlength=size)
        total = np.zeros((size, len(METHODS)))
        np.add.at(total, ids, diff[selected])
        denom = np.einsum("bs,s->b", weights, n, optimize=False)
        assert np.all(denom > 0)
        boot = np.einsum("bs,sm->bm", weights, total, optimize=False) / denom[:, None]
        assert np.isfinite(boot).all()
        draws[name] = boot
        centers[name] = delta
        for j, m in enumerate(METHODS):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            out.append(
                dict(
                    scope=scope,
                    feature=measure,
                    casual_vs_verbose=direction_label,
                    pairs=len(selected),
                    schemas=int((n > 0).sum()),
                    method=m,
                    verbose_pct=before[j],
                    casual_pct=after[j],
                    delta_pp=delta[j],
                    ci_low_pp=lo,
                    ci_high_pp=hi,
                )
            )
    contrasts = []
    for name in sorted(draws):
        scope, measure, level = name
        if level != "lower" or measure == "length":
            continue
        compare = (scope, measure, "same")
        diff_boot = draws[name] - draws[compare]
        for j, m in enumerate(METHODS):
            lo, hi = np.quantile(diff_boot[:, j], [0.025, 0.975])
            contrasts.append(
                dict(
                    scope=scope,
                    feature=measure,
                    method=m,
                    lower_minus_same_pp=centers[name][j] - centers[compare][j],
                    ci_low_pp=lo,
                    ci_high_pp=hi,
                )
            )
    return out, contrasts


def rounded(rows):
    return [
        {
            k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()
        }
        for row in rows
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unified", type=Path, default=UNIFIED)
    ap.add_argument(
        "--rebuild",
        action="store_true",
        help="Recreate the compact feature cache from unified predictions.",
    )
    ap.add_argument("--out", type=Path, default=WORK / "wording")
    args = ap.parse_args()
    folder = new_output(args.out)
    if args.rebuild:
        rows = extract(args.unified)
        save(rows, folder)
    else:
        with gzip.open(DATA / CACHE, "rt", encoding="utf8") as f:
            rows = [json.loads(s) for s in f]
        verify(rows)
    results, contrasts = paired_results(rows)
    write_csv(folder / "variant_profile.csv", rounded(profile(rows)))
    write_csv(folder / "wording_groups.csv", rounded(results))
    write_csv(folder / "wording_differences.csv", rounded(contrasts))
    print(
        "Wrote descriptive tables for 7,020 matched questions across 416 schemas to",
        folder,
    )


if __name__ == "__main__":
    main()
