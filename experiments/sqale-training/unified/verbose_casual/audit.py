"""Check the frozen release with the Python standard library. Build optional review sheets."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

from files import DATA, HERE, METHODS, read_sample, read_rankings, new_output, write_csv
from sample import make_versions, words

CORE = {
    "natural",
    "verb",
    "noun",
    "greeting",
    "modal",
    "relation",
    "threshold",
    "entity_drop",
    "entity_generic",
}
SAME_LENGTH = {
    "verb",
    "greeting",
    "modal",
    "relation",
    "threshold",
    "noun",
    "entity_generic",
    "opposite",
}


def audit(data):
    if not __debug__:
        raise RuntimeError("This audit requires assertions. Run Python without -O.")
    rows = read_sample(data)
    scores = read_rankings(data)
    excluded = set(
        json.loads((HERE / "excluded_schemas.json").read_text(encoding="utf8"))
    )
    assert (
        len(rows)
        == len({r["id"] for r in rows})
        == len({r["question_id"] for r in rows})
        == 120
    )
    assert len(excluded) == 73 and len({r["schema_id"] for r in rows} - excluded) == 120
    assert set(scores) == {r["id"] for r in rows}
    assert Counter(r["group"] for r in rows) == {
        "entity": 40,
        "threshold": 40,
        "relation": 40,
    }
    sheets = []
    pairs = defaultdict(list)
    recalls = {}
    count = 0
    for row in rows:
        uid = row["id"]
        gold = set(row["gold_tables"])
        assert 1 <= len(gold) == len(row["gold_tables"]) <= 5 < row["candidate_count"]
        assert make_versions(row["group"], row["versions"]) == (
            row["cue"],
            row["versions"],
            row["contrasts"],
        )
        assert set(row["versions"]) == set(scores[uid])
        for ver, rec in scores[uid].items():
            assert (
                rec["tokens"] == len(words(row["versions"][ver]))
                and rec["subwords"] <= 256
            )
            assert set(rec["methods"]) == set(METHODS)
            for method, estimate in rec["methods"].items():
                count += 1
                top = estimate["top"]
                ranks = estimate["ranks"]
                assert len(top) == len(set(top)) == 5 and set(ranks) == gold
                assert len(set(ranks.values())) == len(gold)
                for table, rank in ranks.items():
                    assert 1 <= rank <= row["candidate_count"]
                    if rank <= 5:
                        assert top[rank - 1] == table
                    else:
                        assert table not in top
                value = len(set(top) & gold) / len(gold)
                assert value == estimate["r5"]
                recalls[uid, ver, method] = value
        for test, (a, b, _) in row["contrasts"].items():
            left, right = scores[uid][a], scores[uid][b]
            if test in SAME_LENGTH:
                assert (left["tokens"], left["subwords"]) == (
                    right["tokens"],
                    right["subwords"],
                )
            for method in METHODS:
                pairs[test, method].append(
                    (recalls[uid, a, method], recalls[uid, b, method])
                )
                if test not in CORE:
                    continue
                bef = left["methods"][method]
                aft = right["methods"][method]
                t1, t2 = set(bef["top"]), set(aft["top"])
                for t in sorted((gold & t1) - t2):
                    sheets.append(
                        dict(
                            id=uid,
                            question_id=row["question_id"],
                            schema_id=row["schema_id"],
                            test=test,
                            method=method,
                            base=a,
                            edit=b,
                            lost_table=t,
                            rank_before=bef["ranks"][t],
                            rank_after=aft["ranks"][t],
                            recovered_tables=" | ".join(sorted((gold & t2) - t1)),
                            new_top5_entries=" | ".join(
                                k for k in aft["top"] if k not in t1
                            ),
                            failure_source="",
                            alternative_validity="",
                            evidence="",
                        )
                    )
    assert count == 6636 and len(sheets) == 172 and len(pairs) == 72
    print("Verified 120 questions, 120 schemas, 1,659 versions and 6,636 rankings.")
    return rows, recalls, pairs, sheets


def check_reports(data, rows, recalls, pairs):
    # This recomputes effects from table membership and explicit directed pairs.
    # It deliberately avoids the NumPy reduction used to produce the tables.
    def read(name):
        with (data / (name + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    flat = read("summary")
    report = json.loads((data / "summary.json").read_text(encoding="utf8"))
    assert len(flat) == len(pairs) and {(r["test"], r["method"]) for r in flat} == set(
        pairs
    )
    for r in flat:
        test, m = r["test"], r["method"]
        obs = pairs[test, m]
        before = mean(x for x, y in obs)
        after = mean(y for x, y in obs)
        change = 100 * (after - before)
        details = report[test]["methods"][m]
        assert len(obs) == int(r["n"]) == report[test]["n"]
        assert isclose(change, details["delta_pp"], abs_tol=1e-9)
        for k, v in [
            ("before_pct", 100 * before),
            ("after_pct", 100 * after),
            ("delta_pp", change),
            ("ci_low_pp", details["ci_pp"][0]),
            ("ci_high_pp", details["ci_pp"][1]),
        ]:
            assert abs(float(r[k]) - v) < 1e-6
        assert [int(r[k]) for k in ("worse", "tied", "better")] == [
            sum(y < x for x, y in obs),
            sum(x == y for x, y in obs),
            sum(y > x for x, y in obs),
        ]
    ids = [r["id"] for r in rows if r["group"] == "entity"]
    crossed = json.loads((data / "crossed.json").read_text(encoding="utf8"))
    table = read("crossed")
    assert len(table) == 32
    for row in table:
        method = row["method"]
        name = row["contrast"]
        rec = crossed[name][method]
        assert (
            sum(int(row[k]) for k in ("worse", "tied", "better"))
            == int(row["n"])
            == len(ids)
        )
        for k, v in [
            ("ci_low_pp", rec["ci_pp"][0]),
            ("ci_high_pp", rec["ci_pp"][1]),
            ("delta_pp", rec["delta_pp"]),
        ]:
            assert abs(float(row[k]) - v) < 1e-6
    for index, name in enumerate(("greeting", "verb", "entity_drop")):
        for m in METHODS:
            effects = []
            for uid in ids:
                differences = []
                for tag in product("hy", "vs", "kd"):
                    if tag[index] != "hvk"[index]:
                        continue
                    edit = list(tag)
                    edit[index] = "ysd"[index]
                    differences.append(
                        recalls[uid, "".join(edit), m] - recalls[uid, "".join(tag), m]
                    )
                assert len(differences) == 4
                effects.append(mean(differences))
            assert isclose(
                100 * mean(effects), crossed[name][m]["delta_pp"], abs_tol=1e-9
            )
    print(
        "Verified all 72 single-comparison means and 12 crossed main effects from the top five."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument(
        "--reports",
        action="store_true",
        help="Compare with the frozen CSV and JSON results.",
    )
    p.add_argument(
        "--export",
        type=Path,
        help="Write a fresh blank review template and question index.",
    )
    args = p.parse_args()
    rows, recalls, pairs, sheets = audit(args.data)
    if args.reports:
        check_reports(args.data, rows, recalls, pairs)
        with (args.data / "failure_review_template.csv").open(
            encoding="utf8", newline=""
        ) as f:
            blank = list(csv.DictReader(f))
        assert blank == [{k: str(v) for k, v in r.items()} for r in sheets]
    if args.export:
        out = new_output(args.export)
        if any(
            (out / n).exists() for n in ("failure_review_template.csv", "questions.csv")
        ):
            raise FileExistsError("Choose a fresh folder to protect previous notes.")
        write_csv(out / "failure_review_template.csv", sheets)
        write_csv(
            out / "questions.csv",
            [
                dict(
                    id=r["id"],
                    question_id=r["question_id"],
                    schema_id=r["schema_id"],
                    group=r["group"],
                    cue=r["cue"],
                    verbose=r["versions"]["verbose"],
                    casual=r["versions"]["casual"],
                    reference_tables=" | ".join(r["gold_tables"]),
                    reference_sql=r["reference_sql"],
                )
                for r in rows
            ],
        )
        print("Wrote 120 questions and 172 newly missed table records to", out)


if __name__ == "__main__":
    main()
