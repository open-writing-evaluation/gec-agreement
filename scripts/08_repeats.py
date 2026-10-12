"""Run-to-run check on 300 reported YACLC sentences that each model corrected twice. No API calls.

  python scripts/08_repeats.py      # writes results/repeats/
"""
import argparse
import json
import os
import random
from itertools import combinations
from pathlib import Path

import numpy as np

from analysis import boot, ci, key_exact, key_location, load_items, mean_f1, pair_arrays, record_edits, run_jobs
from common import DATA, ROOT, extract_edits, load_config, m2_gold, normalize, read_jsonl, tokenize, use_edits

KEYS = {"exact": key_exact, "location": key_location}
DRAWS = 20          # random annotator draws for human-human agreement
NAMES = ["precision", "recall", "f0.5"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=10, help="random annotator draws for the reference pools (default 10)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--edits", help="folder of edit records to analyse (default data/edits)")
    ap.add_argument("--scorer", choices=["jp-errant", "maxmatch"], default="jp-errant",
                    help="F0.5 by jp-errant's exact edit matching (default) or by MaxMatch")
    ap.add_argument("--out", default="results/repeats")
    args = ap.parse_args()
    use_edits(args.edits)
    cfg = load_config()
    models, seed = list(cfg["panel"]), cfg["seed"]
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    first = {k: load_items("yaclc", f) for k, f in KEYS.items()}
    second = {k: load_items("yaclc_repeat", f) for k, f in KEYS.items()}
    rows = {f"Y{r['sentence_id']}": r for r in read_jsonl(DATA / "yaclc" / "valid.jsonl")}
    sample = [it["item_id"] for it in read_jsonl(DATA / "items" / "yaclc_repeat.jsonl")]
    ids = [i for i in sample if i in second["exact"]
           and all(m in first["exact"][i].models["minimal"] and m in second["exact"][i].models["minimal"] for m in models)
           and sum(c["count"] for c in rows[i]["minimal"]) >= len(models)]
    n = len(ids)
    print(f"{n} of {len(sample)} sentences with both runs from every model and at least {len(models)} annotators")

    R = {"sentences": n, "sample": len(sample), "models": models}
    R["identical_twice"] = {m: float(np.mean([normalize(first["exact"][i].targets["minimal"][m]) ==
                                              normalize(second["exact"][i].targets["minimal"][m]) for i in ids]))
                            for m in models}

    # ---- edit agreement
    R["agreement"] = {}
    for key in KEYS:
        S1 = {m: [first[key][i].models["minimal"][m] for i in ids] for m in models}
        S2 = {m: [second[key][i].models["minimal"][m] for i in ids] for m in models}
        res = {"per_model": {}}
        for m in models:
            I, T = pair_arrays([(S1[m], S2[m])])
            Io, To = pair_arrays([(S1[m], S1[o]) for o in models if o != m])
            res["per_model"][m] = {"self": ci(boot(mean_f1, [I, T], seed)), "others": ci(boot(mean_f1, [Io, To], seed))}
        I, T = pair_arrays([(S1[m], S2[m]) for m in models])
        res["self_mean"] = ci(boot(mean_f1, [I, T], seed))
        I, T = pair_arrays([(S1[a], S1[b]) for a, b in combinations(models, 2)])
        res["between_models"] = ci(boot(mean_f1, [I, T], seed))
        rng = random.Random(seed)
        A = [[None] * n for _ in range(2 * DRAWS)]
        for d in range(DRAWS):
            for x, i in enumerate(ids):
                a, b = rng.sample(first[key][i].annotators("minimal"), 2)
                A[2 * d][x], A[2 * d + 1][x] = a, b
        I, T = pair_arrays([(A[2 * d], A[2 * d + 1]) for d in range(DRAWS)])
        res["between_annotators"] = ci(boot(mean_f1, [I, T], seed))
        R["agreement"][key] = res

    # ---- what a second reference adds
    src = {i: tokenize(rows[i]["source"], "char") for i in ids}
    texts = {i: [tokenize(c["text"], "char") for c in rows[i]["minimal"] for _ in range(c["count"])] for i in ids}
    records = {run: {i: record_edits(store["exact"][i], "minimal") for i in ids}
               for run, store in (("first", first), ("second", second))}

    def edits_to(i, units, run="first"):
        """Edits from the source to a minimal correction, for the scorer's references (see 04_yaclc.py)."""
        return [] if list(units) == src[i] else records[run][i][tuple(units)]

    medits = {(run, m): {i: edits_to(i, tokenize(store["exact"][i].targets["minimal"][m], "char"), run) for i in ids}
              for run, store in (("first", first), ("second", second)) for m in models}
    jobs = []

    def job(name, hyp, refs):
        jobs.append(("jperrant" if args.scorer == "jp-errant" else "m2", name, [hyp[i] for i in ids], [src[i] for i in ids],
                     [m2_gold(src[i], refs[i]) for i in ids], seed))

    for r in range(args.runs):
        rng = random.Random(seed + 4000 + r)
        hyp, ann, pair = {}, {}, {}
        for i in ids:
            pick = rng.sample(range(len(texts[i])), 3)
            hyp[i] = texts[i][pick[0]]
            ann[i] = [edits_to(i, texts[i][k]) for k in pick[1:]]
            pair[i] = rng.sample(models, 2)
        job(("annotators", 1, None, r), hyp, {i: ann[i][:1] for i in ids})
        job(("annotators", 2, None, r), hyp, ann)
        job(("different models", 2, None, r), hyp, {i: [medits[("first", m)][i] for m in pair[i]] for i in ids})
        for m in models:
            job(("one model", 1, m, r), hyp, {i: [medits[("first", m)][i]] for i in ids})
            job(("same model twice", 2, m, r), hyp, {i: [medits[("first", m)][i], medits[("second", m)][i]] for i in ids})
    res = run_jobs(jobs, args.workers, "F0.5")

    def mean(rows_):
        return dict(zip(NAMES, np.mean(rows_, axis=0).tolist()))

    R["second_reference"] = {
        "runs": args.runs,
        "one annotator": mean([v for k, v in res.items() if k[:2] == ("annotators", 1)]),
        "two annotators": mean([v for k, v in res.items() if k[:2] == ("annotators", 2)]),
        "one model": mean([v for k, v in res.items() if k[:2] == ("one model", 1)]),
        "two different models": mean([v for k, v in res.items() if k[:2] == ("different models", 2)]),
        "one model twice": mean([v for k, v in res.items() if k[:2] == ("same model twice", 2)]),
        "per_model": {m: {"one run": mean([v for k, v in res.items() if k[0] == "one model" and k[2] == m]),
                          "two runs": mean([v for k, v in res.items() if k[0] == "same model twice" and k[2] == m])}
                      for m in models}}
    (out / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1) + "\n", encoding="utf8")

    # ---- summary
    def f3(x):
        return f"{x:.3f}"

    def fci(c):
        return f"{f3(c['value'])} [{f3(c['ci'][0])}, {f3(c['ci'][1])}]"

    L = ["# Run-to-run check (minimal corrections)", "",
         f"{n} of {len(sample)} sampled reported YACLC sentences (every model answered in both runs; at least "
         f"{len(models)} annotators). Second run with identical settings. 95% CIs resample sentences.", "",
         "Edit agreement (pooled pairwise F1):", "",
         "| | Exact | Location |", "|---|---|---|",
         f"| A model with its own second run (mean of {len(models)}) | {fci(R['agreement']['exact']['self_mean'])} | {fci(R['agreement']['location']['self_mean'])} |",
         f"| Two different models (first runs) | {fci(R['agreement']['exact']['between_models'])} | {fci(R['agreement']['location']['between_models'])} |",
         f"| Two annotators ({DRAWS} random draws) | {fci(R['agreement']['exact']['between_annotators'])} | {fci(R['agreement']['location']['between_annotators'])} |",
         "", "| Model | Identical correction twice | F1 with itself | F1 with the other models |", "|---|---|---|---|"]
    L += [f"| {m} | {100 * R['identical_twice'][m]:.0f}% | {fci(v['self'])} | {fci(v['others'])} |"
          for m, v in R["agreement"]["exact"]["per_model"].items()]
    s2 = R["second_reference"]
    L += ["", f"What a second reference adds: a new annotator's correction scored with F0.5 by {args.scorer} "
              f"(best reference per sentence; mean of {args.runs} random draws; model rows averaged over models):", "",
          "| References | P / R / F0.5 |", "|---|---|"]
    L += [f"| {k} | " + " / ".join(f3(x) for x in s2[k].values()) + " |"
          for k in ("one annotator", "two annotators", "one model", "two different models", "one model twice")]
    L += ["", "| Model | One run as reference: F0.5 | Both runs as references: F0.5 |", "|---|---|---|"]
    L += [f"| {m} | {f3(v['one run']['f0.5'])} | {f3(v['two runs']['f0.5'])} |" for m, v in s2["per_model"].items()]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/: summary.md, results.json")


if __name__ == "__main__":
    main()
