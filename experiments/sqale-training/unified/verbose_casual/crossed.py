"""Exploratory 2 x 2 x 2 design. The unit of analysis is always the question."""

from pathlib import Path
import argparse, json
import numpy as np
from files import METHODS, DATA, WORK, new_output, read_sample, read_rankings, write_csv
from summarize import DRAWS, SEED


def crossed(samples, scores):
    ids = [r["id"] for r in samples if r["group"] == "entity"]
    assert len(ids) == 40
    # Axes: question, greeting, verb, entity drop, method
    cube = (
        np.array(
            [
                [
                    [
                        [
                            [scores[q][g + v + e]["methods"][m]["r5"] for m in METHODS]
                            for e in "kd"
                        ]
                        for v in "vs"
                    ]
                    for g in "hy"
                ]
                for q in ids
            ]
        )
        * 100
    )
    assert cube.shape == (40, 2, 2, 2, 4)
    draws = np.random.default_rng(SEED).integers(len(ids), size=(DRAWS, len(ids)))

    def calculate(x):
        result = {}
        for j, m in enumerate(METHODS):
            v = x[:, j]
            result[m] = {
                "delta_pp": float(v.mean()),
                "ci_pp": np.quantile(v[draws].mean(1), [0.025, 0.975]).tolist(),
                "worse": int((v < -1e-9).sum()),
                "better": int((v > 1e-9).sum()),
                "tied": int((np.abs(v) <= 1e-9).sum()),
            }
        return result

    results = {}
    main_effects = {}
    for idx, factor in enumerate(("greeting", "verb", "entity_drop"), 1):
        a = cube.mean(axis=tuple(i for i in range(1, 4) if i != idx))
        main_effects[factor] = a[:, 1] - a[:, 0]
        results[factor] = calculate(main_effects[factor])
    for factor in ["greeting", "verb"]:
        results["drop_minus_" + factor] = calculate(
            main_effects["entity_drop"] - main_effects[factor]
        )
    for first, second, name in ((1, 3, "greeting_by_drop"), (2, 3, "verb_by_drop")):
        mat = cube.mean(axis=next(i for i in range(1, 4) if i not in (first, second)))
        results[name] = calculate(
            (mat[:, 1, 1] - mat[:, 1, 0]) - (mat[:, 0, 1] - mat[:, 0, 0])
        )
    active = (
        np.array(
            [
                [
                    [scores[q][version]["methods"][m]["r5"] for m in METHODS]
                    for version in ("long", "verbose", "omitted", "matched")
                ]
                for q in ids
            ]
        )
        * 100
    )
    # Both endpoints have one of the two three-word spans. Other positions change.
    results["content_minus_preface"] = calculate(active[:, 3] - active[:, 1])
    # Difference between removing entity and removing preface at the same dual-span start.
    assert np.allclose(
        active[:, 3] - active[:, 1],
        (active[:, 3] - active[:, 0]) - (active[:, 1] - active[:, 0]),
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=WORK / "summary")
    args = p.parse_args()
    d = new_output(args.out)
    cases = read_sample(args.data)
    scores = read_rankings(args.data)
    summary = crossed(cases, scores)
    (d / "crossed.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    records = []
    for name, estimates in summary.items():
        for method, est in estimates.items():
            records.append(
                dict(
                    contrast=name,
                    method=method,
                    n=40,
                    delta_pp=round(est["delta_pp"], 6),
                    ci_low_pp=round(est["ci_pp"][0], 6),
                    ci_high_pp=round(est["ci_pp"][1], 6),
                    worse=est["worse"],
                    tied=est["tied"],
                    better=est["better"],
                )
            )
    write_csv(d / "crossed.csv", records)
    print("Wrote", len(summary), "contrasts across four methods to", d)
