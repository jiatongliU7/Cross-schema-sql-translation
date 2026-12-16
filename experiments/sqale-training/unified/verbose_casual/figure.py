"""Render the English README figure from the paired, within-question estimates."""

import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from files import DATA, WORK, new_output


def amount(x):
    d = Decimal(str(round(x, 8))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return ("+" if d > 0 else "") + str(d).replace("-", "−")


def render(data, out):
    estimates = json.loads((data / "crossed.json").read_text(encoding="utf8"))
    rows = [
        ("greeting", "Greeting", "Hello → Hey"),
        ("verb", "Request verb", "Find → Retrieve, etc."),
        ("entity_drop", "Entity description", "Remove “the customer named”, etc."),
    ]
    ink, teal, muted, brick = "#132F46", "#00736D", "#466174", "#B44522"
    fig = plt.figure(figsize=(11, 4.85), dpi=160, facecolor="white")

    def label(x, y, s, size=11, color=ink, bold=False, ha="left"):
        return fig.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontfamily="DejaVu Sans",
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    label(0.035, 0.93, "SQaLe-2     /     FINE-TUNED SBERT", 10, teal, True)
    label(
        0.965,
        0.93,
        "40 questions   ·   40 schemas   ·   8 versions per question",
        10,
        muted,
        ha="right",
    )
    label(0.035, 0.827, "How much does each edit change table Recall@5?", 19, ink, True)
    label(
        0.035,
        0.743,
        "Each point averages four matched comparisons per question. Lines show 95% paired bootstrap intervals.",
        11.1,
        muted,
    )
    label(0.035, 0.637, "EDIT", 9.5, muted, True)
    label(0.347, 0.637, "CHANGE IN PERCENTAGE POINTS", 9.5, muted, True)
    label(0.965, 0.637, "MEAN   [95% CI]", 9.5, muted, True, "right")
    ax = fig.add_axes([0.328, 0.155, 0.414, 0.45])
    ax.set_xlim(-21, 1.5)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([])
    ax.set_xticks([-20, -15, -10, -5, 0])
    ax.tick_params(axis="x", length=0, pad=6, labelsize=10, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for x in ax.get_xticks():
        ax.axvline(
            x,
            color="#95AEB7" if x == 0 else "#DCE6EB",
            linewidth=1.1 if x == 0 else 0.85,
            zorder=0,
        )
    for i, (key, name, edit) in enumerate(rows):
        item = estimates[key]["finetuned_sbert"]
        assert sum(item[k] for k in ("worse", "tied", "better")) == 40
        d, (lo, hi) = item["delta_pp"], item["ci_pp"]
        assert -21 <= lo <= d <= hi <= 1.5
        y = 0.53 - i * 0.15
        color = brick if i == 2 else teal
        label(0.035, y + 0.02, name, 12.4, ink, True)
        label(0.035, y - 0.032, edit, 10.3, muted)
        label(0.965, y + 0.02, amount(d), 14, color, True, "right")
        label(
            0.965,
            y - 0.035,
            f"[{amount(lo)}, {amount(hi)}]",
            10.8,
            muted,
            False,
            "right",
        )
        ax.plot([lo, hi], [2 - i] * 2, color=color, lw=2.5, solid_capstyle="round")
        ax.plot(d, 2 - i, marker="o", color=color, markersize=8)
    label(
        0.035,
        0.046,
        "The original SQL defines the reference tables. Deleting a description can make the request ambiguous.",
        10.4,
        muted,
    )
    fig.savefig(out / "effects.png", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=WORK / "summary")
    args = p.parse_args()
    render(args.data, new_output(args.out))
