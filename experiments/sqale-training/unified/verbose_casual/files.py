"""Shared paths and deterministic, UTF-8 data formats. No network I/O."""

from pathlib import Path
import csv
import gzip
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UNIFIED = ROOT / "results" / "unified"
DATA = UNIFIED / "verbose_casual"
WORK = ROOT / "work" / "verbose_casual"
PRETRAINED = ROOT / "models" / "pretrained-all-MiniLM-L6-v2"
FINETUNED = ROOT / "checkpoints" / "sqale-finetuned"
METHODS = ("word_overlap", "bm25", "pretrained_sbert", "finetuned_sbert")


def new_output(path):
    """Keep the checked-in results and the original team inputs read-only."""
    dest = path.resolve()
    if (
        dest == ROOT
        or dest.is_relative_to((ROOT / "results").resolve())
        or dest.is_relative_to(HERE)
    ):
        raise ValueError(
            "Choose a separate working directory outside results/ and the source folder."
        )
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def read_sample(folder):
    records = (folder / "sample.jsonl").read_text(encoding="utf8").splitlines()
    return [json.loads(x) for x in records]


def save_rankings(folder, scores):
    # One case and one question version per line. No user paths or timestamps.
    with (folder / "rankings.jsonl.gz").open("wb") as f:
        with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as sink:
            for cid, versions in scores.items():
                for tag, record in versions.items():
                    obj = dict(id=cid, version=tag, **record)
                    sink.write(
                        (
                            json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        ).encode("utf8")
                    )


def read_rankings(folder):
    scores = {}
    with gzip.open(folder / "rankings.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            record = json.loads(line)
            cid = record.pop("id")
            tag = record.pop("version")
            group = scores.setdefault(cid, {})
            if tag in group:
                raise ValueError(f"Duplicate case and version {cid}/{tag}")
            group[tag] = record
    return scores


def write_csv(dest, records):
    with dest.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
