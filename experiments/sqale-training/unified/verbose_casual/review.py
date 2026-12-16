"""Blind text review and optional agreement filter. This module does not load model outputs."""

import argparse
import json
import random
from pathlib import Path

from files import DATA, WORK, new_output, read_sample

CASES = read_sample(DATA)
INDEX = {
    (r["id"], t): (r["versions"][a], r["versions"][b], k)
    for r in CASES
    for t, (a, b, k) in r["contrasts"].items()
}
TAGS = sorted({t for _, t in INDEX})
LABELS = {
    "s": "same",
    "a": "ambiguous",
    "c": "changed",
    "u": "uncertain",
    "x": "unnatural",
}


def records(file):
    if not file.exists():
        return {}
    labels = {}
    for line in file.read_text(encoding="utf8").splitlines():
        item = json.loads(line)
        key = (item["id"], item["test"])
        if key not in INDEX or key in labels or item["label"] not in LABELS.values():
            raise ValueError("Invalid or repeated record " + repr(item))
        labels[key] = item["label"]
    return labels


def review(a):
    existing = records(a.file)
    new_output(a.file.parent)
    keys = [k for k in INDEX if k[1] in a.tests and k not in existing]
    random.Random(a.seed).shuffle(keys)
    if a.limit is not None:
        keys = keys[: a.limit]
    print(
        "Do both questions ask for the same answer? Consider outputs, entities, links and filters."
    )
    print(
        "s = same, a = now ambiguous, c = changed, u = uncertain, x = unnatural, q = save and quit"
    )
    for i, key in enumerate(keys, 1):
        x, y, _ = INDEX[key]
        print(f"\n{i}/{len(keys)}  {key[0]}\nA  {x}\nB  {y}")
        ans = ""
        while ans not in LABELS:
            ans = input("Label [s/a/c/u/x/q] > ").strip().lower()
            if ans == "q":
                return
        note = input("Brief reason (optional) > ").strip()
        with a.file.open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(id=key[0], test=key[1], label=LABELS[ans], note=note),
                    ensure_ascii=False,
                )
                + "\n"
            )


def compare(a):
    if a.first.resolve() == a.second.resolve():
        raise ValueError("Use two independent files.")
    x, y = records(a.first), records(a.second)
    keys = sorted(x.keys() & y.keys())
    if not keys:
        raise ValueError("No overlapping labels found.")
    approved = []
    disagreements = []
    for k in keys:
        if x[k] != y[k]:
            disagreements.append([*k, x[k], y[k]])
        elif x[k] == "same" and INDEX[k][2] in {"preserve", "length_control"}:
            approved.append(k)
    print(
        "Overlapping labels",
        len(keys),
        "agreements",
        len(keys) - len(disagreements),
        "single reviews",
        len(set(x) ^ set(y)),
        "agreed preserve pairs",
        len(approved),
    )
    if disagreements:
        print("Resolve these differences separately:", json.dumps(disagreements))
    new_output(a.output.parent)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(approved, f, indent=1)


def preview(out):
    # The pilot guide lists only wording and IDs, including all noun substitutions.
    klist = [r for r in CASES if "noun" in r["versions"]]
    guide = [
        "# Blind review | Entity nouns",
        "",
        "Both reviewers work independently. Each reviewer checks the output, object, relation and constraints.",
        "The reviewer compares B, C and D separately with A. Each decision needs a short reason.",
        "The labels are same, ambiguous, changed, uncertain and unnatural. The reader can use review.py to save them.",
        "",
    ]
    for r in klist:
        guide += ["## " + r["id"], ""]
        for letter, key in zip("ABCD", ("verbose", "noun", "generic", "omitted")):
            guide += ["**" + letter + "**  " + r["versions"][key], ""]
    (new_output(out) / "blind_review.md").write_text("\n".join(guide), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("label")
    z.add_argument("file", type=Path)
    z.add_argument("tests", nargs="+", choices=TAGS)
    z.add_argument("--seed", type=int, default=4705)
    z.add_argument("--limit", type=int)
    z = sub.add_parser("compare")
    z.add_argument("first", type=Path)
    z.add_argument("second", type=Path)
    z.add_argument("output", type=Path)
    z = sub.add_parser("preview")
    z.add_argument("--out", type=Path, default=WORK / "review")
    a = p.parse_args()
    if a.cmd == "label":
        review(a)
    elif a.cmd == "compare":
        compare(a)
    else:
        preview(a.out)
