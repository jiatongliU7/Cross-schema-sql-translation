"""Compute paired changes, uncertainty and matched model contrasts from cached rankings."""

import argparse
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from files import METHODS, DATA, WORK, read_sample, read_rankings, new_output, write_csv

SEED = 4705
DRAWS = 10000


def stats(sample, scores, allowed=None):
    assert len({r["schema_id"] for r in sample}) == len(sample)
    tests = defaultdict(list)
    for r in sample:
        cid = r["id"]
        for test, (a, b, group) in r["contrasts"].items():
            if allowed is not None and (cid, test) not in allowed:
                continue
            v = scores[cid][a]
            w = scores[cid][b]
            before = [v["methods"][m]["r5"] for m in METHODS]
            after = [w["methods"][m]["r5"] for m in METHODS]
            tests[test].append(
                (
                    r["schema_id"],
                    before,
                    after,
                    v["tokens"],
                    w["tokens"],
                    v["subwords"],
                    w["subwords"],
                )
            )
    out = {}
    # Every question comes from a different schema. All rankers use the same draws.
    for test, entries in tests.items():
        rng = np.random.default_rng(SEED)
        n = len(entries)
        draws = rng.integers(n, size=(DRAWS, n))
        before = np.asarray([z[1] for z in entries])
        after = np.asarray([z[2] for z in entries])
        delta = (after - before) * 100
        boot = delta[draws].mean(axis=1)
        contrast = boot[:, 3] - boot[:, 2]
        spread = lambda arr: [float(t) for t in np.quantile(arr, [0.025, 0.975])]
        report = dict(
            n=n,
            matched_words=sum(x[3] == x[4] for x in entries),
            matched_subwords=sum(x[5] == x[6] for x in entries),
            methods={},
            ft_vs_pre_pp=float(delta[:, 3].mean() - delta[:, 2].mean()),
            ft_vs_pre_ci=spread(contrast),
        )
        for j, m in enumerate(METHODS):
            a = before[:, j]
            b = after[:, j]
            dn = int((b < a).sum())
            up = int((b > a).sum())
            flip = int(((a == 1) & (b < 1)).sum())
            full = int((a == 1).sum())
            report["methods"][m] = dict(
                before=float(a.mean()),
                after=float(b.mean()),
                delta_pp=float(delta[:, j].mean()),
                ci_pp=spread(boot[:, j]),
                worse=dn,
                tie=n - dn - up,
                better=up,
                initial_full=full,
                failed_full=flip,
                conditional_failure=flip / full if full else None,
            )
        out[test] = report
    return out


def as_records(out):
    for name, row in out.items():
        for method, est in row["methods"].items():
            yield dict(
                test=name,
                method=method,
                n=row["n"],
                before_pct=round(est["before"] * 100, 6),
                after_pct=round(est["after"] * 100, 6),
                delta_pp=round(est["delta_pp"], 6),
                ci_low_pp=round(est["ci_pp"][0], 6),
                ci_high_pp=round(est["ci_pp"][1], 6),
                worse=est["worse"],
                tied=est["tie"],
                better=est["better"],
                matched_words=row["matched_words"],
                matched_subwords=row["matched_subwords"],
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=WORK / "summary")
    ap.add_argument(
        "--approved",
        type=Path,
        help="Optional JSON list of [case_id, contrast] pairs after adjudication",
    )
    a = ap.parse_args()
    d = new_output(a.out)
    sample = read_sample(a.data)
    scores = read_rankings(a.data)
    allow = None
    if a.approved:
        allow = {
            tuple(pair) for pair in json.loads(a.approved.read_text(encoding="utf8"))
        }
        eligible = {
            (r["id"], t)
            for r in sample
            for t, (_, _, kind) in r["contrasts"].items()
            if kind in {"preserve", "length_control"}
        }
        if not allow or not allow <= eligible:
            raise ValueError(
                "The reviewed analysis needs at least one approved preservation or length-control pair and no other edits."
            )
    out = stats(sample, scores, allow)
    name = "reviewed_summary" if a.approved else "summary"
    (d / (name + ".json")).write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    write_csv(d / (name + ".csv"), list(as_records(out)))
    print("Wrote", len(out), "paired comparisons across four methods to", d)


if __name__ == "__main__":
    main()
