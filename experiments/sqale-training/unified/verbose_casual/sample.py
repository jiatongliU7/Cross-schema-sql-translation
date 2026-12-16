"""Freeze the question sample and edits. This script never selects on a model outcome."""

import argparse
import gzip
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from files import HERE, UNIFIED, WORK, new_output

SYN = {
    "Find": "Retrieve",
    "Retrieve": "Find",
    "Identify": "Find",
    "List": "Show",
    "Show": "Give",
    "Calculate": "Compute",
}
ENTITY = r"\bthe ([A-Za-z]+) (?:named|titled|called) (?=['\"])"
REL = r"\bassociated with\b"
OP = r"\bgreater than ([0-9]+(?:\.[0-9]+)?)(?![.,][0-9])"
ASK = r"^(?:Hey, )?(?:[Cc]an|[Cc]ould) you (.+)$"
TOK = re.compile("[a-z0-9]+")
SEED = 4705


def words(text):
    return TOK.findall(text.lower())


def stats(rows):
    return [len(rows), len({r["schema_id"] for r in rows})]


def get_pairs(folder):
    # Extract texts, IDs and reference tables only. Predictions are not used here.
    raw = defaultdict(dict)
    with gzip.open(folder / "predictions.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            x = json.loads(line)
            if x["method"] != "word_overlap" or x["variant"] not in (
                "verbose",
                "casual",
            ):
                continue
            rec = raw[x["question_id"]]
            for field in ["question_id", "schema_id", "gold_tables", "candidate_count"]:
                assert rec.setdefault(field, x[field]) == x[field]
            assert x["variant"] not in rec, "Duplicate paired question"
            rec[x["variant"]] = x["question"]
    return [r for r in raw.values() if "verbose" in r and "casual" in r]


def pools(pairs, excluded, sql):
    limited = [
        r
        for r in pairs
        if r["schema_id"] not in excluded
        and r["candidate_count"] > 5
        and 1 <= len(r["gold_tables"]) <= 5
    ]
    base = []
    for r in limited:
        q = r["verbose"]
        if not re.match(r"^(?:Find|Retrieve|List|Identify|Show|Calculate) ", q):
            continue
        if not (10 <= len(q.split()) <= 90 and q.endswith(".")):
            continue
        if chr(96) in q or "\n" in q or re.search(r"[.?!] [A-Z]", q):
            continue
        base.append(r)
    groups = {tag: [] for tag in ["threshold", "entity", "relation"]}
    for r in base:
        q = r["verbose"]
        if (
            len(re.findall(ENTITY, q)) == 1
            and sum(q.count(k + " ") for k in ("named", "titled", "called")) == 1
            and re.search(
                r"\bthe ([A-Za-z]+) (?:named|titled|called) (?:'[^']+'|\"[^\"]+\")", q
            )
            and not re.search(
                r" (?:that |the )?(?:in order to join|join the|table[s]?\b)", q
            )
            and not re.search(" (?:entity|record) (?:named|titled|called)", q)
        ):
            groups["entity"].append(r)
        if re.search(r"\b(?:join|table|tables|joining)\b", q, re.I):
            continue
        if len(r["gold_tables"]) >= 2 and len(re.findall(REL, q)) == 1:
            groups["relation"].append(r)
        match = re.findall(OP, q)
        if len(match) == 1 and re.search(
            r">\s*" + re.escape(match[0]) + r"(?![0-9])", sql[r["question_id"]]
        ):
            groups["threshold"].append(r)
    return limited, base, groups


def draw(groups):
    used = set()
    rng = random.Random(SEED)
    for tag, pool in groups.items():
        by_schema = defaultdict(list)
        for r in sorted(pool, key=lambda x: x["question_id"]):
            if r["schema_id"] not in used:
                by_schema[r["schema_id"]].append(r)
        print(
            tag,
            "eligible questions, schemas",
            stats(pool),
            "remaining schemas",
            len(by_schema),
        )
        for i, sid in enumerate(rng.sample(sorted(by_schema), 40), 1):
            used.add(sid)
            yield tag[0].upper() + f"{i:02}", tag, rng.choice(by_schema[sid])


def make_versions(tag, r):
    v, c = r["verbose"], r["casual"]
    stem = re.fullmatch(ASK, c).group(1)
    assert not stem.lower().startswith("please ")
    first, rest = v.split(" ", 1)
    preface = lambda q: "For this task, " + q[0].lower() + q[1:]
    texts = dict(
        verbose=v,
        casual=c,
        hello="Hello, could you " + stem,
        hey="Hey, could you " + stem,
        could="Could you " + stem,
        can="Can you " + stem,
        please="Could you please " + stem,
        synonym=SYN[first] + " " + rest,
        long=preface(v),
    )
    contrasts = {
        "natural": ["verbose", "casual", "observational"],
        "greeting": ["hello", "hey", "preserve"],
        "modal": ["could", "can", "preserve"],
        "politeness": ["could", "please", "preserve"],
        "verb": ["verbose", "synonym", "preserve"],
        "shorten": ["long", "verbose", "preserve"],
    }
    # Exploratory check on mimicking the original greeting, including the extra token.
    if c.startswith("Hey, "):
        aux = c[5:].split()[0]
        assert texts[aux].lower() == c[5:].lower()
        contrasts["natural_hey"] = [aux, "casual", "preserve"]
    if tag == "entity":
        target = re.search(ENTITY, v)[1]
        texts["omitted"] = re.sub(ENTITY, "", v, count=1)
        texts["matched"] = preface(texts["omitted"])
        contrasts["entity_drop"] = ["verbose", "omitted", "information"]
        contrasts["entity_length_match"] = ["verbose", "matched", "information"]
        contrasts["entity_preface_drop"] = ["long", "verbose", "length_control"]
        # Follow-up checks were specified after the initial exploratory run.
        # They keep the sample fixed. The crossed block varies three factors independently.
        generic = (
            "person"
            if target in {"customer", "owner", "member", "user", "speaker"}
            else "one"
        )
        texts["generic"] = re.sub(
            ENTITY, lambda m: m[0].replace(m[1], generic, 1), v, count=1
        )
        contrasts["entity_generic"] = ["verbose", "generic", "information"]
        # Small, exploratory set of context-dependent near-synonyms. Review meaning before use.
        alternate = {
            "resume": "CV",
            "conversation": "chat",
            "customer": "client",
            "issue": "ticket",
            "speaker": "presenter",
            "supplier": "vendor",
            "document": "file",
            "application": "app",
            "owner": "proprietor",
        }
        if target in alternate:
            texts["noun"] = re.sub(
                ENTITY, lambda m: m[0].replace(m[1], alternate[target], 1), v, count=1
            )
            contrasts["noun"] = ["verbose", "noun", "preserve"]
            contrasts["noun_vs_generic"] = ["noun", "generic", "information"]
            contrasts["noun_vs_drop"] = ["noun", "omitted", "information"]
        for gt, prefix in [("h", "Hello, could you "), ("y", "Hey, could you ")]:
            for vt, base in [("v", v), ("s", texts["synonym"])]:
                text = prefix + base[0].lower() + base[1:-1] + "?"
                texts[gt + vt + "k"] = text
                texts[gt + vt + "d"] = re.sub(ENTITY, "", text, count=1)
        # These seven hand-specified text edits are illustrative follow-ups.
        restores = {
            "department": (
                "the 'Junior Phonics Comprehension Unit'",
                "the department named 'Junior Phonics Comprehension Unit'",
            ),
            "event": (
                "the 'Summer Conference Summit'",
                "the event named 'Summer Conference Summit'",
            ),
            "user": (
                ("'Chung'", "the user named 'Chung'")
                if "'Chung'" in c
                else ("'nbugg'", "the user named 'nbugg'")
            ),
            "document": (
                "'ReleaseNotes_v3.txt'",
                "the document named 'ReleaseNotes_v3.txt'",
            ),
            "equipment": (
                "the 'Pneumatic Impact Wrench -010'",
                "the equipment named 'Pneumatic Impact Wrench -010'",
            ),
            "application": (
                "'Ultra Manager HD'",
                "the application named 'Ultra Manager HD'",
            ),
        }
        if target in restores and not re.search(r"\b" + target + r"\b", c, re.I):
            before, after = restores[target]
            if c.count(before) == 1:
                texts["restored"] = c.replace(before, after, 1)
                contrasts["casual_restore"] = ["casual", "restored", "bridge"]
    if tag == "relation":
        target = "associated with"
        texts["linked"] = re.sub(REL, "linked to", v, count=1)
        contrasts["relation"] = ["verbose", "linked", "preserve"]
    if tag == "threshold":
        target = "greater than " + re.search(OP, v)[1]
        texts["more"] = re.sub(OP, r"more than \1", v, count=1)
        texts["less"] = re.sub(OP, r"less than \1", v, count=1)
        contrasts["threshold"] = ["verbose", "more", "preserve"]
        contrasts["opposite"] = ["verbose", "less", "meaning_change"]
    for name, (a, b, _) in contrasts.items():
        assert texts[a] != texts[b]
        if name not in (
            "natural",
            "natural_hey",
            "shorten",
            "politeness",
            "entity_drop",
            "noun_vs_drop",
            "entity_preface_drop",
            "casual_restore",
        ):
            assert len(words(texts[a])) == len(words(texts[b])), name
        if name != "natural":
            assert re.findall("[0-9]+", texts[a]) == re.findall("[0-9]+", texts[b])
    return target, texts, contrasts


def main():
    import duckdb

    p = argparse.ArgumentParser()
    p.add_argument("--unified", type=Path, default=UNIFIED)
    p.add_argument(
        "--parquet", type=Path, required=True, help="SQaLe-2 Queries test Parquet"
    )
    p.add_argument("--out", type=Path, default=WORK / "rerun")
    a = p.parse_args()
    excluded = set(
        json.loads((HERE / "excluded_schemas.json").read_text(encoding="utf8"))
    )
    pairs = get_pairs(a.unified)
    records = duckdb.execute(
        "SELECT question_id, schema_id, sql, questions FROM read_parquet(?)",
        [str(a.parquet)],
    ).fetchall()
    sql = {q: s for q, _, s, _ in records}
    lookup = {q: (sid, questions) for q, sid, _, questions in records}
    limited, base, groups = pools(pairs, excluded, sql)
    print(
        "pairs",
        stats(pairs),
        "after exclusions and size limits",
        stats(limited),
        "after text filters",
        stats(base),
    )
    assert stats(pairs) == [7020, 416] and stats(base) == [2992, 320]
    out = []
    for code, tag, r in draw(groups):
        qid = r["question_id"]
        sid, qs = lookup[qid]
        assert sid == r["schema_id"] and all(
            qs[v] == r[v] for v in ("verbose", "casual")
        )
        cue, texts, contrasts = make_versions(tag, r)
        out.append(
            dict(
                id=code,
                group=tag,
                question_id=qid,
                schema_id=sid,
                reference_sql=sql[qid],
                candidate_count=r["candidate_count"],
                gold_tables=r["gold_tables"],
                cue=cue,
                versions=texts,
                contrasts=contrasts,
            )
        )
    assert stats(out) == [120, 120]
    new_output(a.out)
    (a.out / "sample.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf8"
    )


if __name__ == "__main__":
    main()
