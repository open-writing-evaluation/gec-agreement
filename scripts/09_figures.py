"""Figures, from the results files. No API calls.

  python scripts/09_figures.py      # writes results/figures/
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import ROOT  # noqa: E402

HUMAN, MODEL = "#1f1f1f", "#8c8c8c"                       # annotators / models
NONE, LIGHT, DARK = "#ececec", "#b0b0b0", "#3a3a3a"         # ordered shares: none < some < most
GRADES = [(6, "#ffffff", "o"), (7, "#c8c8c8", "s"), (8, "#7a7a7a", "^"), (9, "#1f1f1f", "D")]   # light to dark
INK, INK2, GRID = "#0b0b0b", "#4d4d4d", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round", "lines.dash_capstyle": "round", "pdf.fonttype": 42, "savefig.dpi": 300,
})
LINE = dict(lw=1.5, ms=5, mec="white", mew=1.0)


def load(path):
    p = ROOT / path
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def at(d, k):
    return d[k] if k in d else d[str(k)]


def end_labels(ax, items, x, gap):
    """Direct labels at the right end of lines, nudged apart so they never overlap. items: [(y, text)]."""
    items = sorted(items)
    placed = []
    for y, text in items:
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.pdf/.png")


def stacked(ax, x, parts, n, ramp_text):
    """100% stacked bars. parts: [(label, colour, values)] from bottom to top; n: edits per bar."""
    bottom = [0.0] * len(x)
    for lab, c, vals in parts:
        ax.bar(x, vals, bottom=bottom, color=c, width=0.7, edgecolor="white", linewidth=1, label=lab)
        for xx, b, v in zip(x, bottom, vals):
            if v >= 0.07:
                ax.text(xx, b + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if c in ramp_text else INK)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for xx, k in zip(x, n):
        ax.text(xx, 1.02, f"n={k:,}", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set(ylim=(0, 1.1), yticks=[0, 0.25, 0.5, 0.75, 1], xticks=x)
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)


def legend_below(ax, title):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, handlelength=1,
              columnspacing=0.8, title=title, title_fontsize=6.5, fontsize=6.5)


def fig_q1(R, out):
    fwd = R["q1"]["minimal"]["exact"]["forward"]
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    anyh = [r["made_by_any_annotator"] for r in fwd]
    mosth = [r["made_by_most_annotators"] for r in fwd]
    stacked(ax, [r["models"] for r in fwd],
            [("none", NONE, [1 - v for v in anyh]),
             ("under half", LIGHT, [v - w for v, w in zip(anyh, mosth)]),
             ("over half", DARK, mosth)], [r["edits"] for r in fwd], {DARK})
    ax.set(xlabel="# models making the edit", ylabel="Share of these edits")
    legend_below(ax, "annotators who also make it")
    save(fig, out, "fig_q1_support")


def fig_q1_reverse(R, out):
    rev = R["q1"]["minimal"]["exact"]["reverse"]
    M = len(R["settings"]["models"])
    most = M // 2 + 1
    key = next(k for k in rev[0] if k.startswith("proposed_by_") and k.endswith("plus_models"))
    anym = [r["proposed_by_any_model"] for r in rev]
    mostm = [r[key] for r in rev]
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    stacked(ax, list(range(len(rev))),
            [("none", NONE, [1 - v for v in anym]),
             (f"1–{most - 1}", LIGHT, [v - w for v, w in zip(anym, mostm)]),
             (f"{most}–{M}", DARK, mostm)], [r["edits"] for r in rev], {DARK})
    ax.set_xticklabels([r["annotator_share"].replace("%", "").replace("-", "–") for r in rev])
    ax.set(xlabel="% of annotators making the edit", ylabel="Share of these edits")
    legend_below(ax, "models that also make it")
    save(fig, out, "fig_q1_reverse")


def fig_spread(R, out):
    sp = R["q2"]["minimal"]["exact"].get("spread")
    if not sp:
        print("  fig_spread skipped: no spread results (rerun 04_yaclc.py)")
        return
    g = sp["group_size"]
    word = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}.get(g, str(g))

    # (a) all annotators of a sentence
    fig, a = plt.subplots(figsize=(3.1, 2.3))
    ks = sorted(int(c) for c in sp["all_annotators"])
    vs = [at(sp["all_annotators"], c) for c in ks]
    a.bar(ks, vs, color=HUMAN, width=0.7, edgecolor="white", linewidth=1)
    for c, v in zip(ks, vs):
        if c <= 3 or c == ks[-1]:
            a.text(c, v + 0.01 * max(vs), f"{v:,}", ha="center", va="bottom", fontsize=6, color=INK2)
    a.set(xticks=ks, xlabel="# annotators making the edit", ylabel="Number of distinct edits")
    a.grid(axis="x", visible=False)
    save(fig, out, "fig_spread_a")

    # (b) as many annotators as models, against the models
    fig, b = plt.subplots(figsize=(3.1, 2.3))
    cs = list(range(1, g + 1))
    h = [at(sp["annotators"], c) for c in cs]
    m = [at(sp["models"], c) for c in cs]
    w = 0.38
    b.bar([c - w / 2 for c in cs], h, w, color=HUMAN, edgecolor="white", linewidth=1,
          label=f"{word} annotators ({sum(h):,.0f} edits)")
    b.bar([c + w / 2 for c in cs], m, w, color=MODEL, edgecolor="white", linewidth=1,
          label=f"{word} models ({sum(m):,} edits)")
    top = max(h + m)
    for c in (1, g):                                     # label the two ends: one-off edits and edits all make
        b.text(c - w / 2, h[c - 1] + 0.01 * top, f"{h[c - 1]:,.0f}", ha="center", va="bottom", fontsize=6, color=INK2)
        b.text(c + w / 2 + (0.12 if c == 1 else 0), m[c - 1] + 0.01 * top, f"{m[c - 1]:,}", ha="center", va="bottom",
               fontsize=6, color=INK2)
    b.set(xticks=cs, xlabel=f"# of the {word} making the edit", ylabel="Number of distinct edits")
    b.grid(axis="x", visible=False)
    b.legend(loc="upper right", frameon=False, fontsize=6.5)
    save(fig, out, "fig_spread_b")


def y_range(values, step=0.05):
    """Axis limits on multiples of `step` with room around the data."""
    return math.floor((min(values) - 0.01) / step) * step, math.ceil((max(values) + 0.01) / step) * step


def cross_pool(R):
    cp = R.get("cross_pool")
    if not cp:
        print("  reference-set figures skipped: no cross-pool results (rerun 04_yaclc.py without --no-scoring)")
    return cp


def fig_ref_mix(R, out):
    """Sets of k references, from k annotators (left) to k models (right)."""
    cp = cross_pool(R)
    if not cp:
        return
    k = cp["pool_sizes"][-1]
    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    models_in_set = list(range(k + 1))
    ends, values = [], []
    for o, c, lab in (("annotator", HUMAN, "an annotator's correction"), ("model", MODEL, "a model's correction")):
        y = [at(cp["mixed"][o], k - m)["f0.5"] for m in models_in_set]
        ax.plot(models_in_set, y, color=c, marker="D", **LINE)
        ends.append((y[-1], lab))
        values += y
    end_labels(ax, ends, models_in_set[-1], 0.03)
    ax.set(xticks=models_in_set, xticklabels=[f"{k - m}+{m}" for m in models_in_set], ylim=y_range(values),
           xlim=(-0.2, k + 0.2), xlabel=f"Annotators + models in a set of {k}", ylabel="F0.5 (best reference per sentence)")
    save(fig, out, "fig_ref_mix")


def fig_ref_size(R, out):
    """Sets of 1 to k references from one source: annotators or models."""
    cp = cross_pool(R)
    if not cp:
        return
    sizes = cp["pool_sizes"]
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    spec = [("annotator vs annotators", HUMAN, "-", "o"), ("annotator vs models", HUMAN, "--", "s"),
            ("model vs annotators", MODEL, "-", "o"), ("model vs models", MODEL, "--", "s")]
    values = []
    for key, c, ls, mk in spec:
        y = [at(cp["table"][key], n)["f0.5"] for n in sizes]
        ax.plot(sizes, y, color=c, ls=ls, marker=mk, label=key, **LINE)
        values += y
    ax.set(xticks=sizes, ylim=(min(0.2, y_range(values)[0]), y_range(values)[1]), xlim=(0.8, sizes[-1] + 0.2), xlabel="References in the set",
           ylabel="F0.5 (best reference per sentence)")
    ax.legend(loc="lower right", frameon=False, fontsize=6.5, handlelength=3.6, borderaxespad=0.3, labelspacing=0.3,
              title="system output vs references", title_fontsize=6.5)
    save(fig, out, "fig_ref_size")


def fig_wif_types(W, out):
    """Dot plot: one row per error type, one marker per grade (shade + shape) on the row line; the grey bar
    spans the lowest to the highest grade value of the row."""
    types = W["q5"]["edits_per_100_words"]["types"]
    order = sorted(types, key=lambda t: sum(types[t]["by_grade"].values()))
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    for row, t in enumerate(order):
        vals = {g: types[t]["by_grade"][str(g)] for g, _, _ in GRADES}
        ax.plot([min(vals.values()), max(vals.values())], [row, row], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        for z, (g, c, mk) in enumerate(reversed(GRADES)):          # grade 6 drawn last, on top
            ax.plot(vals[g], row, mk, color=c, ms=4.5, mec=HUMAN, mew=0.6, zorder=2 + z,
                    label=f"grade {g}" if row == 0 else None)
    ax.set_yticks(range(len(order)), order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Agreed edits per 100 words")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.3,
              labelspacing=0.3)
    save(fig, out, "fig_wif_error_types")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder with yaclc/ and wif/ results (default results)")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"writing to {out}:")
    Y, W = load(f"{args.results}/yaclc/results.json"), load(f"{args.results}/wif/results.json")
    if Y:
        fig_q1(Y, out)
        fig_q1_reverse(Y, out)
        fig_spread(Y, out)
        fig_ref_mix(Y, out)
        fig_ref_size(Y, out)
    if W:
        fig_wif_types(W, out)


if __name__ == "__main__":
    main()
