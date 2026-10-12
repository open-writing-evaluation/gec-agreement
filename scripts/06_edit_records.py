"""Edit records in both corpora: operations, linked movements and the rebuild check. No API calls.

  python scripts/06_edit_records.py      # writes results/edit_records/
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from movement import link_movements

from analysis import MOVE, key_exact
from common import ROOT, edits_path, load_config, read_jsonl, use_edits, write_jsonl

SETS = {"yaclc": "Chinese (YACLC, reported sentences)", "wif": "French (WIF)"}
OPS = ["M", "R", "U", "W"]


def movements(edits, tokens, unit):
    """Linked movements in one target, as stored: [(U edit, M edit)], plus the links withheld as ambiguous
    and as crossing a sentence boundary (recounted with jp-errant's function on the same edits)."""
    units = list if unit == "char" else (lambda c: c.split(" ") if c else [])
    _, withheld = link_movements([(e[0], e[1], units(e[3])) for e in edits], tokens)
    pairs = defaultdict(dict)
    for e in edits:
        if len(e) > 6:
            pairs[tuple(e[6])][e[4]] = e
    return [(p["U"], p["M"]) for p in pairs.values()], withheld["ambiguous"], withheld["across_sentences"]


def logical_ops(edits):
    """Operations with each linked movement counted once, as W."""
    return ["W" if len(e) > 6 else e[4] for e in edits if not (len(e) > 6 and e[4] == "M")]


def material(s):
    return "words" if any(ch.isalnum() for ch in s) else "punctuation"


def distance(u, m):
    return u[0] - m[0] if m[0] < u[0] else m[0] - u[1]


def context(tokens, u, m, join, window=8):
    """The source around the movement: [[x]] where the material leaves, ^ where it goes."""
    lo, hi = max(0, min(u[0], m[0]) - window), min(len(tokens), max(u[1], m[0]) + window)
    out = ["…"] if lo > 0 else []
    for k in range(lo, hi + 1):
        if k == m[0]:
            out.append("^")
        if k == u[0]:
            out.append("[[")
        if k < hi:
            out.append(tokens[k])
        if k + 1 == u[1]:
            out.append("]]")
    return join(out + (["…"] if hi < len(tokens) else []))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edits", help="folder of edit records (default data/edits)")
    ap.add_argument("--out", default="results/edit_records")
    args = ap.parse_args()
    use_edits(args.edits)
    cfg = load_config()
    models = list(cfg["panel"])
    most = len(models) // 2 + 1
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    R, found_rows = {}, []
    for set_name, label in SETS.items():
        stats_path = edits_path(f"{set_name}.stats.json")
        stats = json.loads(stats_path.read_text(encoding="utf8")) if stats_path.exists() else None
        src = {r["item_id"]: r["tokens"] for r in read_jsonl(edits_path(f"{set_name}.sources.jsonl"))}
        rows = [r for r in read_jsonl(edits_path(f"{set_name}.jsonl")) if r.get("split") in (None, "eval")]
        if not rows:
            print(f"no edit records for {set_name}; skipped")
            continue
        join = "".join if rows[0]["unit"] == "char" else " ".join

        groups = defaultdict(lambda: {"targets": 0, "edits": 0, "ops": Counter(), "moves": Counter(), "ambiguous": 0,
                                      "across": 0, "distances": []})
        for r in rows:
            who = "annotators" if r["origin"] == "human" else "models"
            w = r["count"]
            found, ambiguous, across = movements(r["edits"], src[r["item_id"]], r["unit"])
            ops = logical_ops(r["edits"])
            for key in [(who, r["objective"])] + ([(r["origin"], r["objective"])] if who == "models" else []):
                g = groups[key]
                g["targets"] += w
                g["edits"] += w * len(ops)
                g["ops"].update({op: w * n for op, n in Counter(ops).items()})
                g["ambiguous"] += w * ambiguous
                g["across"] += w * across
                for u, m in found:
                    g["moves"][material(u[2])] += w
                    if material(u[2]) == "words":
                        g["moves"]["words, one unit"] += w * (u[1] - u[0] == 1)
                        g["distances"] += [distance(u, m)] * w
            for u, m in found:
                found_rows.append({"set": set_name, "item_id": r["item_id"], "origin": r["origin"],
                                   "objective": r["objective"], "material": u[2], "type": material(u[2]),
                                   "distance": distance(u, m), "deleted_at": u[:2], "inserted_at": m[0],
                                   "context": context(src[r["item_id"]], u, m, join)})

        # model edits (minimal) by support: movements proposed, and agreed edits (3+ models) that are movements
        support = defaultdict(Counter)
        for r in rows:
            if r["origin"] in models and r["objective"] == "minimal":
                support[r["item_id"]].update({key_exact(e) for e in r["edits"]})
        agreed = {(i, e) for i, c in support.items() for e, n in c.items() if n >= most}
        moves = [(e, n) for c in support.values() for e, n in c.items() if e[2].startswith(MOVE)]
        moves_minimal = {"proposed": len(moves), f"{most}+ models": sum(n >= most for _, n in moves)}

        R[set_name] = {
            "label": label, "unit": rows[0]["unit"], "rebuild": stats,
            "groups": {f"{who}/{obj}": {"targets": g["targets"], "edits": g["edits"],
                                         "edits_per_target": g["edits"] / g["targets"] if g["targets"] else None,
                                         "operations": {op: g["ops"].get(op, 0) for op in OPS},
                                         "operation_shares": {op: g["ops"].get(op, 0) / g["edits"] if g["edits"] else None for op in OPS},
                                         "linked_movements": dict(g["moves"]), "withheld_ambiguous": g["ambiguous"],
                                         "withheld_across_sentences": g["across"],
                                         "median_distance": statistics.median(g["distances"]) if g["distances"] else None}
                       for (who, obj), g in sorted(groups.items())},
            "model_movements_minimal": dict(moves_minimal),
            "agreed_edits_minimal": len(agreed),
            "agreed_edits_that_are_movements": sum(e[2].startswith(MOVE) for _, e in agreed)}

    write_jsonl(out / "movements.jsonl", found_rows)
    with open(out / "results.json", "w", encoding="utf8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)

    # ---- summary
    L = ["# Edit records (M/R/U/W) in both languages", "",
         "Annotator corrections are weighted by the number of annotators who wrote them; a linked movement counts once, "
         "as W. Linked movement: one U and one M with identical material in the same target and sentence, inserted "
         "outside the deleted span; links are withheld when the material repeats (ambiguous) or the positions are in "
         "different sentences."]
    for set_name, v in R.items():
        rb = v["rebuild"]
        L += ["", f"## {v['label']} (units: {'characters' if v['unit'] == 'char' else 'words'})", "",
              (f"Rebuild check (03_edits.py, all {rb['pairs']:,} source-target pairs of the set): "
               f"{rb['pairs'] - rb['rebuild_failures']:,} rebuilt exactly, {rb['rebuild_failures']} failures."
               if rb else "Rebuild check: {0}.stats.json not found; rerun 03_edits.py --set {0}.".format(set_name)),
              "", "| Origin / objective | Targets | Edits per target | M | R | U | W | Movements: words (one unit) | "
                  "Movements: punctuation | Withheld: ambiguous / across sentences | Median distance (units) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in v["groups"].items():
            who = key.split("/")[0]
            if who not in ("annotators", "models"):
                continue
            sh = g["operation_shares"]
            L.append(f"| {key} | {g['targets']:,} | {g['edits_per_target']:.2f} | " +
                     " | ".join(f"{100 * sh[op]:.1f}%" for op in OPS) +
                     f" | {g['linked_movements'].get('words', 0)} ({g['linked_movements'].get('words, one unit', 0)}) | "
                     f"{g['linked_movements'].get('punctuation', 0)} | {g['withheld_ambiguous']} / {g['withheld_across_sentences']} | "
                     f"{g['median_distance'] if g['median_distance'] is not None else '-'} |")
        mm = v["model_movements_minimal"]
        L.append(f"\nModels, minimal: {mm.get('proposed', 0)} distinct movement(s) proposed, {mm.get(f'{most}+ models', 0)} "
                 f"by {most}+ models; {v['agreed_edits_that_are_movements']} of {v['agreed_edits_minimal']:,} agreed edits are "
                 "movements (each counted once).")
        multi = [r for r in found_rows if r["set"] == set_name and r["type"] == "words" and r["deleted_at"][1] - r["deleted_at"][0] > 1]
        one = [r for r in found_rows if r["set"] == set_name and r["type"] == "words" and r["deleted_at"][1] - r["deleted_at"][0] == 1]
        ex = [r for r in multi if r["origin"] != "human"][:2] + [r for r in multi if r["origin"] == "human"][:1] + \
             [r for r in one if r["origin"] != "human"][:2]
        if ex:
            L += ["", "Examples ([[...]] leaves, ^ receives):", ""]
            L += [f"- {r['item_id']} {r['origin']}/{r['objective']}: {r['context']}" for r in ex]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/: summary.md, results.json, movements.jsonl")


if __name__ == "__main__":
    main()
