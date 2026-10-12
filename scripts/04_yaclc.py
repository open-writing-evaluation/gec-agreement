"""YACLC analyses on the 900 reported sentences. No API calls.

  Q1  how many models propose an edit and how many annotators make it
  Q2  agreement among models, among annotators and between the two (pairwise edit F1)
  Q3  targets from agreement, scored with F0.5 (minimal) and GLEU (fluency)

Reads data/edits/yaclc.jsonl and writes results/yaclc/ (or --out).

  python scripts/04_yaclc.py
  python scripts/04_yaclc.py --scorer maxmatch --out results/checks/maxmatch
  python scripts/04_yaclc.py --edits data/edits_word --no-scoring --out results/checks/word_level
  python scripts/04_yaclc.py --strict --out results/checks/strict_parsing
  python scripts/04_yaclc.py --models claude,qwen,deepseek,mistral --out results/checks/drop_gpt
"""
import argparse
import json
import os
import random
import time
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analysis import (MOVE, REPS, boot, boot_idx, ci, consensus, corr_ci, drop_tolerant, f1_sets, key_exact,
                      key_location, load_items, mean_f1, pair_arrays, physical, ratio, record_edits, run_jobs,
                      select_candidate, sentence_gleu)
from common import (ROOT, DATA, edits_path, extract_edits, load_config, m2_gold, read_jsonl, tokenize, use_edits,
                    write_jsonl)

warnings.filterwarnings("ignore", category=RuntimeWarning)   # empty means in bootstrap samples become NaN

OBJECTIVES = ("minimal", "fluency")
KEYS = {"exact": key_exact, "location": key_location}
SUBSAMPLES = 20      # random annotator subsets for human-human and human-model comparisons
SHARE_BINS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, cfg, models, k, strict):
        self.cfg, self.models, self.k, self.seed = cfg, models, k, cfg["seed"]
        self.region = {m: cfg["panel"][m].get("region") for m in models}
        rows = [r for r in read_jsonl(DATA / "yaclc" / "valid.jsonl") if r["split"] == "eval"]
        self.ids = [f"Y{r['sentence_id']}" for r in rows]
        self.rows = dict(zip(self.ids, rows))
        self.src = {i: tokenize(r["source"], "char") for i, r in self.rows.items()}
        self.items = {}
        for name, keyf in KEYS.items():
            loaded = load_items("yaclc", keyf)
            self.items[name] = {i: loaded[i] for i in self.ids}
        self.dropped = drop_tolerant(self.items, "yaclc", self.ids, models, OBJECTIVES, cfg) if strict else {}
        self.unit = self.items["exact"][self.ids[0]].unit
        units = {r["item_id"]: r["tokens"] for r in read_jsonl(edits_path("yaclc.sources.jsonl"))}
        self.units = {i: units[i] for i in self.ids}    # source units of the edit records (characters or words)
        self.records = ({i: record_edits(self.items["exact"][i], "minimal") for i in self.ids}
                        if self.unit == "char" else None)

    def ref_edits(self, i, units):
        """Edits from the source of sentence i to a minimal correction (characters), for the scorer's references:
        the edit records, where a linked movement enters as its deletion and its insertion."""
        if self.records is None:
            return extract_edits(self.src[i], units)
        return [] if list(units) == self.src[i] else self.records[i][tuple(units)]

    def sets(self, key, obj, m, i):
        return self.items[key][i].models[obj][m]

    def has(self, obj, m, i):
        return m in self.items["exact"][i].models[obj]

    def complete(self, obj):
        """Sentences with a usable answer from every panel model."""
        return [i for i in self.ids if all(self.has(obj, m, i) for m in self.models)]

    def annotators(self, key, obj, i):
        return self.items[key][i].annotators(obj)

    def hyp(self, obj, m, i):
        """A model's corrected text in evaluation units; the source when the model gave no answer."""
        t = self.items["exact"][i].targets[obj].get(m)
        return self.src[i] if t is None else tokenize(t, "char")


# ---------------------------------------------------------------- Q1
def q1(d, obj, key, ids):
    M, n, most_models = len(d.models), len(ids), len(d.models) // 2 + 1
    f_cnt, f_share, f_any, f_most = (np.zeros((M + 1, n)) for _ in range(4))   # row = number of models
    r_cnt, r_sup, r_any, r_most = (np.zeros((5, n)) for _ in range(4))          # row = annotator-share bin
    sup, share, item = [], [], []
    for x, i in enumerate(ids):
        ann = d.annotators(key, obj, i)
        na = len(ann)
        ms = Counter(e for m in d.models for e in d.sets(key, obj, m, i))
        hs = Counter(e for s in ann for e in s)
        for e in set(ms) | set(hs):
            s, c = ms.get(e, 0), hs.get(e, 0)
            sup.append(s); share.append(c / na); item.append(x)
            if s:
                f_cnt[s, x] += 1; f_share[s, x] += c / na; f_any[s, x] += c > 0; f_most[s, x] += 2 * c > na
            if c:
                b = (5 * c + na - 1) // na - 1
                r_cnt[b, x] += 1; r_sup[b, x] += s; r_any[b, x] += s > 0; r_most[b, x] += s >= most_models
    fs = boot(ratio, [f_share[1:], f_cnt[1:]], d.seed)
    forward = [{"models": s, "edits": int(f_cnt[s].sum()),
                "mean_annotator_share": float(fs[0][s - 1]), "ci": [float(fs[1][s - 1]), float(fs[2][s - 1])],
                "made_by_any_annotator": float(f_any[s].sum() / f_cnt[s].sum()),
                "made_by_most_annotators": float(f_most[s].sum() / f_cnt[s].sum())}
               for s in range(1, M + 1) if f_cnt[s].sum()]
    rs = boot(ratio, [r_sup, r_cnt], d.seed)
    reverse = [{"annotator_share": SHARE_BINS[b], "edits": int(r_cnt[b].sum()),
                "mean_models": float(rs[0][b]), "ci": [float(rs[1][b]), float(rs[2][b])],
                "proposed_by_any_model": float(r_any[b].sum() / r_cnt[b].sum()),
                f"proposed_by_{most_models}plus_models": float(r_most[b].sum() / r_cnt[b].sum())}
               for b in range(5) if r_cnt[b].sum()]
    sup, share, item = np.array(sup), np.array(share), np.array(item)
    corr = {}
    for name, mask in (("model_edits", sup > 0), ("human_edits", share > 0)):
        x, y, it = sup[mask], share[mask], item[mask]
        vals = []
        for ix in boot_idx(n, d.seed):
            w = np.bincount(ix, minlength=n)[it]
            vals.append(spearmanr(np.repeat(x, w), np.repeat(y, w))[0])
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        corr[name] = ci((spearmanr(x, y)[0], lo, hi))
    return {"sentences": n, "forward": forward, "reverse": reverse, "spearman_models_vs_annotator_share": corr}


# ---------------------------------------------------------------- Q2
def q2(d, obj, key, ids, g, full=True):
    """ids: sentences with every model's answer and at least g annotators; g annotators are drawn
    per sentence (as many as the panel for minimal; two for fluency, which rarely has more)."""
    M, n = len(d.models), len(ids)
    S = {m: [d.sets(key, obj, m, i) for i in ids] for m in d.models}
    ann = [d.annotators(key, obj, i) for i in ids]
    rng = random.Random(d.seed)                          # the same draws for every edit key
    H = [[[None] * n for _ in range(g)] for _ in range(SUBSAMPLES)]   # [draw][slot][sentence]
    for r in range(SUBSAMPLES):
        for x in range(n):
            for j, s in enumerate(rng.sample(ann[x], g)):
                H[r][j][x] = s
    mm = list(combinations(d.models, 2))
    I_mm, T_mm = pair_arrays([(S[a], S[b]) for a, b in mm])
    I_hh, T_hh = pair_arrays([(H[r][a], H[r][b]) for r in range(SUBSAMPLES) for a, b in combinations(range(g), 2)])
    I_hm, T_hm = pair_arrays([(S[m], H[r][j]) for m in d.models for r in range(SUBSAMPLES) for j in range(g)])
    out = {"sentences": n, "annotators_per_draw": g,
           "model_model": ci(boot(mean_f1, [I_mm, T_mm], d.seed)),
           "human_human": ci(boot(mean_f1, [I_hh, T_hh], d.seed)),
           "human_model": ci(boot(mean_f1, [I_hm, T_hm], d.seed))}
    if not full:
        return out

    out["pairs"] = {f"{a}-{b}": float(mean_f1(I_mm[p].sum(), T_mm[p].sum())) for p, (a, b) in enumerate(mm)}
    per = (I_hm.reshape(M, -1, n).sum(-1), T_hm.reshape(M, -1, n).sum(-1))
    out["per_model"] = {m: {"region": d.region[m],
                            "with_other_models": float(np.mean([out["pairs"][f"{a}-{b}"] for a, b in mm if m in (a, b)])),
                            "with_annotators": float(mean_f1(per[0][j], per[1][j]))}
                        for j, m in enumerate(d.models)}
    same = [p for p, (a, b) in enumerate(mm) if d.region[a] == d.region[b]]
    cross = [p for p in range(len(mm)) if p not in same]
    if same and cross:
        # models with a same-region partner, so that a model without one does not weigh on cross only
        partnered = {m for p in same for m in mm[p]}
        cross_p = [p for p in cross if set(mm[p]) <= partnered]
        out["region"] = {
            "same_region_pairs": [f"{a}-{b}" for p, (a, b) in enumerate(mm) if p in same],
            "same_region": float(mean_f1(I_mm[same].sum(-1), T_mm[same].sum(-1))),
            "cross_region": float(mean_f1(I_mm[cross].sum(-1), T_mm[cross].sum(-1))),
            "difference": ci(boot(lambda I, T: mean_f1(I[same], T[same]) - mean_f1(I[cross], T[cross]),
                                  [I_mm, T_mm], d.seed))}
        if cross_p and len(cross_p) < len(cross):
            out["region"]["cross_region_partnered_models"] = float(mean_f1(I_mm[cross_p].sum(-1), T_mm[cross_p].sum(-1)))
            out["region"]["difference_partnered_models"] = ci(boot(
                lambda I, T: mean_f1(I[same], T[same]) - mean_f1(I[cross_p], T[cross_p]), [I_mm, T_mm], d.seed))

    # how much each group changes the text
    edits = {m: [len(s) for s in S[m]] for m in d.models}
    out["edits_per_sentence"] = {m: float(np.mean(v)) for m, v in edits.items()}
    out["edits_per_sentence"]["annotators"] = float(np.mean([np.mean([len(s) for s in a]) for a in ann]))
    out["unchanged_share"] = {m: float(np.mean([x == 0 for x in v])) for m, v in edits.items()}
    out["unchanged_share"]["annotators"] = float(np.mean([np.mean([len(s) == 0 for s in a]) for a in ann]))

    # do humans and models disagree on the same sentences?
    hd = np.array([1 - np.mean([f1_sets(a, b) for a, b in combinations(A, 2)]) for A in ann])
    md = np.array([1 - np.mean([f1_sets(S[a][x], S[b][x]) for a, b in mm]) for x in range(n)])
    length = np.array([len(d.src[i]) for i in ids], dtype=float)
    out["disagreement_correlation"] = {
        "spearman": corr_ci(hd, md, d.seed),
        "partial_spearman_controlling_length": corr_ci(hd, md, d.seed, control=length),
        "mean_human_disagreement": float(hd.mean()), "mean_model_disagreement": float(md.mean())}

    # each voter against the leave-one-out consensus of its own group and of the other group
    if g == M:
        rows = ["model vs other models", "annotator vs other annotators",
                "model vs annotator consensus", "annotator vs model consensus"]
        tp, pa, pb = (np.zeros((4, n)) for _ in range(3))

        def add(row, x, a, b):
            tp[row, x] += len(a & b); pa[row, x] += len(a); pb[row, x] += len(b)

        for x in range(n):
            ms = [S[m][x] for m in d.models]
            mcons = [consensus(ms[:j] + ms[j + 1:], d.k) for j in range(M)]
            for j in range(M):
                add(0, x, ms[j], mcons[j])
            for r in range(SUBSAMPLES):
                hs = [H[r][j][x] for j in range(g)]
                hcons = [consensus(hs[:j] + hs[j + 1:], d.k) for j in range(g)]
                for j in range(g):
                    add(1, x, hs[j], hcons[j])
                    for mj in range(M):
                        add(2, x, ms[mj], hcons[j])
                        add(3, x, hs[j], mcons[mj])
        p, lo, hi = boot(lambda t, a, b: np.stack([t / a, t / b, 2 * t / (a + b)]), [tp, pa, pb], d.seed)
        out["loo_consensus"] = {row: {name: {"value": float(p[c, k]), "ci": [float(lo[c, k]), float(hi[c, k])]}
                                      for c, name in enumerate(["precision", "recall", "f1"])}
                                for k, row in enumerate(rows)}
    return out


def spread(d, obj, key, ids):
    """How widely each edit is shared: distinct edits counted by how many correctors make them, among all
    annotators of a sentence, and among M annotators (the same random draws as q2) against the M models."""
    M, n = len(d.models), len(ids)
    ann = [d.annotators(key, obj, i) for i in ids]
    every, drawn, models = Counter(), Counter(), Counter()
    for x, i in enumerate(ids):
        every.update(Counter(e for s in ann[x] for e in s).values())
        models.update(Counter(e for m in d.models for e in d.sets(key, obj, m, i)).values())
    rng = random.Random(d.seed)
    for _ in range(SUBSAMPLES):
        for x in range(n):
            drawn.update(Counter(e for s in rng.sample(ann[x], M) for e in s).values())
    return {"sentences": n, "group_size": M,
            "all_annotators": {c: every[c] for c in sorted(every)},
            "annotators": {c: drawn[c] / SUBSAMPLES for c in range(1, M + 1)},
            "models": {c: models[c] for c in range(1, M + 1)}}


def chunk_pair(a, b, src, sep):
    """Two corrections as CLEME chunks: their edits (exact keys: start, end, replacement) are sorted by start
    and merged when they overlap or touch, following CLEME's merge rule (merge distance 0). Chunks are spans
    of text, so a linked movement enters as its deletion and its insertion (analysis.physical). Each
    correction's version of a chunk is the source span with that correction's edits applied. Returns (chunks
    both change into the same text, chunks both change, chunks a changes, chunks b changes)."""
    a, b = set(physical(a, src, sep)), set(physical(b, src, sep))
    spans = []
    for st, en in sorted((st, en) for st, en, _ in a | b):
        if spans and st <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], en)
        else:
            spans.append([st, en])

    def versions(edits):
        out = {}
        for cs, ce in spans:
            inside = sorted(e for e in edits if cs <= e[0] and e[1] <= ce)
            if inside:
                text, pos = [], cs
                for st, en, rep_ in inside:
                    text += ["".join(src[pos:st]), rep_]
                    pos = en
                out[(cs, ce)] = "".join(text) + "".join(src[pos:ce])
        return out

    va, vb = versions(a), versions(b)
    return sum(vb.get(c) == t for c, t in va.items()), len(va.keys() & vb.keys()), len(va), len(vb)


def chunk_agreement(d, obj, ids, g):
    """Pairwise agreement on CLEME chunks, for the same pairs and annotator draws as q2 (exact edit keys):
    exact (same chunk, same text) and location (same chunk changed in any way)."""
    n = len(ids)
    ann = [d.annotators("exact", obj, i) for i in ids]
    rng = random.Random(d.seed)                          # the same draws as q2
    H = [[[None] * n for _ in range(g)] for _ in range(SUBSAMPLES)]
    for r in range(SUBSAMPLES):
        for x in range(n):
            for j, s_ in enumerate(rng.sample(ann[x], g)):
                H[r][j][x] = s_
    S = {m: [d.sets("exact", obj, m, i) for i in ids] for m in d.models}
    src = [d.units[i] for i in ids]
    sep = "" if d.unit == "char" else " "

    def arrays(pairs):
        c = np.array([[chunk_pair(a, b, src[x], sep) for x, (a, b) in enumerate(zip(A, B))] for A, B in pairs], dtype=float)
        tot = c[..., 2] + c[..., 3]
        return (c[..., 0], tot), (c[..., 1], tot)

    groups = {"model_model": [(S[a], S[b]) for a, b in combinations(d.models, 2)],
              "human_human": [(H[r][a], H[r][b]) for r in range(SUBSAMPLES) for a, b in combinations(range(g), 2)],
              "human_model": [(S[m], H[r][j]) for m in d.models for r in range(SUBSAMPLES) for j in range(g)]}
    out = {"sentences": n, "annotators_per_draw": g, "exact": {}, "location": {}}
    for name, pairs in groups.items():
        ex, loc = arrays(pairs)
        out["exact"][name] = ci(boot(mean_f1, list(ex), d.seed))
        out["location"][name] = ci(boot(mean_f1, list(loc), d.seed))
    return out


# ---------------------------------------------------------------- Q3: selection
def select_minimal(d):
    sel = {}
    for i in d.ids:
        cands = {m: d.sets("exact", "minimal", m, i) for m in d.models if d.has("minimal", m, i)}
        m, score, cons = select_candidate(cands, d.k, d.models) if cands else (None, 0.0, frozenset())
        status = "abstained" if m is None else ("agreed unchanged" if not cands[m] else "retained")
        sel[i] = {"model": m, "score": score, "consensus_edits": len(cons), "status": status}
    return sel


def vote_target(d, i):
    """Edit-level majority vote: source plus every minimal edit proposed by most panel models.
    More than half of the models must agree, so two voted edits never overlap. Two insertions at the same
    position keep their order in the correction of the model that shares the most voted edits."""
    present = [m for m in d.models if d.has("minimal", m, i)]
    voted = consensus([d.sets("exact", "minimal", m, i) for m in present], len(d.models) // 2 + 1)
    it = d.items["exact"][i]
    best = max(present, key=lambda m: len(voted & d.sets("exact", "minimal", m, i)), default=None)
    rank = {(e[0], e[1], e[3]): n for n, e in enumerate(it.records["minimal"][it.targets["minimal"][best]])} if best else {}
    src, out, pos = d.src[i], [], 0
    for s, e, rep in sorted(physical(voted, src, ""), key=lambda x: (x[0], x[1], rank.get(x, len(rank)))):
        out += src[pos:s] + list(rep)
        pos = e
    return out + src[pos:]


def select_fluency(d):
    """Fluency: the candidate with the highest mean sentence GLEU against the other models (no abstention)."""
    sel = {}
    for i in d.ids:
        cands = {m: d.hyp("fluency", m, i) for m in d.models if d.has("fluency", m, i)}
        if not cands:
            sel[i] = {"model": None, "mean_gleu": None}
            continue
        score = {m: (np.mean([sentence_gleu(h, d.src[i], cands[o]) for o in cands if o != m]) if len(cands) > 1 else 1.0)
                 for m, h in cands.items()}
        best = max(cands, key=lambda m: (score[m], -len(d.sets("exact", "fluency", m, i)), -d.models.index(m)))
        sel[i] = {"model": best, "mean_gleu": float(score[best])}
    return sel


def q3_minimal(d, sel, runs, workers):
    retained = [i for i in d.ids if sel[i]["model"]]
    systems = {m: {i: d.hyp("minimal", m, i) for i in d.ids} for m in d.models}
    systems["selected"] = {i: d.hyp("minimal", sel[i]["model"], i) if sel[i]["model"] else d.src[i] for i in d.ids}
    systems["vote"] = {i: vote_target(d, i) for i in d.ids}
    refs = {i: [(d.ref_edits(i, tokenize(c["text"], "char")), c["count"], tokenize(c["text"], "char"))
                for c in d.rows[i]["minimal"]] for i in d.ids}
    loo_ids = [i for i in d.ids if sum(c for _, c, _ in refs[i]) >= 2]   # one can be left out
    jobs = []
    for r in range(-1, runs):                            # -1: all references
        gold, human = {}, {}
        rng = random.Random(d.seed + r)
        base = d.ids if r < 0 else loo_ids
        for i in base:
            if r < 0:
                gold[i] = m2_gold(d.src[i], [e for e, _, _ in refs[i]])
                continue
            pool = [j for j, (_, c, _) in enumerate(refs[i]) for _ in range(c)]
            out = pool[rng.randrange(len(pool))]         # the annotator left out
            human[i] = refs[i][out][2]
            gold[i] = m2_gold(d.src[i], [e for j, (e, c, _) in enumerate(refs[i]) if c - (j == out) > 0])
        run = "all_refs" if r < 0 else f"loo{r}"
        sysr = dict(systems, **({"human": human} if human else {}))
        for subset, ids in (("all", base), ("retained", [i for i in retained if i in gold])):
            for name, hyp in sysr.items():
                jobs.append((d.scorer, (run, subset, name), [hyp[i] for i in ids], [d.src[i] for i in ids],
                             [gold[i] for i in ids], d.seed))
    res = run_jobs(jobs, workers, "F0.5")
    names = ["human"] + list(d.models) + ["selected", "vote"]
    table = {}
    for subset in ("all", "retained"):
        table[subset] = {}
        for name in names:
            row = {}
            if ("all_refs", subset, name) in res:
                row["all_refs"] = dict(zip(["precision", "recall", "f0.5"], res[("all_refs", subset, name)]))
            loo = [res[(f"loo{r}", subset, name)] for r in range(runs) if (f"loo{r}", subset, name) in res]
            if loo:
                row["leave_one_out_mean"] = dict(zip(["precision", "recall", "f0.5"], np.mean(loo, axis=0).tolist()))
                row["leave_one_out_f0.5_range"] = [min(x[2] for x in loo), max(x[2] for x in loo)]
            table[subset][name] = row
    status = Counter(v["status"] for v in sel.values())
    return {"sentences": len(d.ids), "retained": len(retained), "coverage": len(retained) / len(d.ids),
            "status": dict(status), "winner": dict(Counter(v["model"] for v in sel.values() if v["model"])),
            "leave_one_out_runs": runs, "leave_one_out_sentences": len(loo_ids),
            "leave_one_out_retained": len(set(loo_ids) & set(retained)), "scores": table}


def cross_pool(d, ids, runs, workers):
    """Each output scored against n references from one pool, n = 1 .. M-1 (M = panel size), with F0.5
    (best reference per sentence).
      outputs: one annotator drawn at random per sentence, or each model
      pools:   other annotators (n of the M-1 drawn alongside the output, so pools are nested), or models
               (for a model: every combination of n of the other models; for an annotator: n of the M models,
               drawn at random per sentence)
    Mixed pools: M-1 references in all, h annotators (the first h drawn) and M-1-h models (drawn at random per
    sentence), h = 0 .. M-1; outputs: the drawn annotator, or a model drawn at random per sentence (its own
    correction never in the pool).
    Means over runs (random draws) and, for model outputs, over models and combinations."""
    k = len(d.models) - 1
    sizes = range(1, k + 1)
    texts = {i: [tokenize(c["text"], "char") for c in d.rows[i]["minimal"] for _ in range(c["count"])] for i in ids}
    mtok = {m: {i: d.hyp("minimal", m, i) for i in ids} for m in d.models}
    medits = {m: {i: d.ref_edits(i, mtok[m][i]) for i in ids} for m in d.models}
    jobs = []

    def job(name, hyp, refs):
        jobs.append((d.scorer, name, [hyp[i] for i in ids], [d.src[i] for i in ids],
                     [m2_gold(d.src[i], refs[i]) for i in ids], d.seed))

    for m in d.models:
        others = [o for o in d.models if o != m]
        for n in sizes:
            for c, combo in enumerate(combinations(others, n)):
                job(("model", "models", n, m, c), mtok[m], {i: [medits[o][i] for o in combo] for i in ids})
    for r in range(runs):
        rng = random.Random(d.seed + 2000 + r)
        hyp_h, drawn, mpools = {}, {}, {}
        for i in ids:
            pick = rng.sample(range(len(texts[i])), k + 1)
            hyp_h[i] = texts[i][pick[0]]
            drawn[i] = [d.ref_edits(i, texts[i][j]) for j in pick[1:]]
            mpools[i] = {n: rng.sample(d.models, n) for n in sizes}
        for n in sizes:
            refs_h = {i: drawn[i][:n] for i in ids}
            job(("annotator", "annotators", n, None, r), hyp_h, refs_h)
            job(("annotator", "models", n, None, r), hyp_h, {i: [medits[o][i] for o in mpools[i][n]] for i in ids})
            for m in d.models:
                job(("model", "annotators", n, m, r), mtok[m], refs_h)
        mix = random.Random(d.seed + 3000 + r)          # separate stream, so the draws above do not depend on it
        hyp_m, mix_a, mix_m = {}, {}, {}
        for i in ids:
            out = mix.choice(d.models)
            hyp_m[i] = mtok[out][i]
            mix_a[i] = {h: mix.sample(d.models, k - h) for h in range(k + 1)}
            mix_m[i] = {h: mix.sample([o for o in d.models if o != out], k - h) for h in range(k + 1)}
        for h in range(k + 1):
            job(("annotator", "mixed", h, None, r), hyp_h, {i: drawn[i][:h] + [medits[o][i] for o in mix_a[i][h]] for i in ids})
            job(("model", "mixed", h, None, r), hyp_m, {i: drawn[i][:h] + [medits[o][i] for o in mix_m[i][h]] for i in ids})
    res = run_jobs(jobs, workers, "cross-pool F0.5")
    names = ["precision", "recall", "f0.5"]

    def mean(rows):
        return dict(zip(names, np.mean(rows, axis=0).tolist()))

    table = {f"{o} vs {p}": {n: mean([v for (oo, pp, nn, m, x), v in res.items() if (oo, pp, nn) == (o, p, n)])
                             for n in sizes}
             for o in ("annotator", "model") for p in ("annotators", "models")}
    per_model = {m: {p: {n: mean([v for (oo, pp, nn, mm, x), v in res.items() if (mm, pp, nn) == (m, p, n)])
                         for n in sizes} for p in ("annotators", "models")} for m in d.models}
    mixed = {o: {h: mean([v for (oo, pp, hh, m, x), v in res.items() if (oo, pp, hh) == (o, "mixed", h)])
                 for h in range(k + 1)} for o in ("annotator", "model")}
    return {"sentences": len(ids), "pool_sizes": list(sizes), "runs": runs, "table": table, "per_model": per_model,
            "mixed": mixed}


def q3_fluency(d, sel, runs, workers):
    systems = {"source": dict(d.src)}
    systems.update({m: {i: d.hyp("fluency", m, i) for i in d.ids} for m in d.models})
    systems["selected"] = {i: d.hyp("fluency", sel[i]["model"], i) if sel[i]["model"] else d.src[i] for i in d.ids}
    flu = {i: [tokenize(c["text"], "char") for c in d.rows[i]["fluency"] for _ in range(c["count"])] for i in d.ids}
    mini = {i: [tokenize(c["text"], "char") for c in d.rows[i]["minimal"] for _ in range(c["count"])] for i in d.ids}
    some = [i for i in d.ids if flu[i]]                  # at least one fluency reference
    multi = [i for i in d.ids if len(flu[i]) >= 2]       # one can be left out
    jobs = []
    for r in range(-1, runs):
        rng = random.Random(d.seed + 1000 + r)
        for refset, ids in (("fluency", some if r < 0 else multi), ("fluency+minimal", d.ids if r < 0 else some)):
            refs, human = {}, {}
            for i in ids:
                f = list(flu[i])
                if r >= 0:
                    human[i] = f.pop(rng.randrange(len(f)))   # one fluency annotator left out
                refs[i] = f + (mini[i] if refset == "fluency+minimal" else [])
            run = "all_refs" if r < 0 else f"loo{r}"
            sysr = dict(systems, **({"human": human} if human else {}))
            for name, hyp in sysr.items():
                jobs.append(("gleu", (run, refset, name), [hyp[i] for i in ids], [d.src[i] for i in ids],
                             [refs[i] for i in ids], d.seed))
    res = run_jobs(jobs, workers, "GLEU")
    table = {}
    for refset in ("fluency", "fluency+minimal"):
        table[refset] = {}
        for name in ["human", "source"] + list(d.models) + ["selected"]:
            row = {}
            if ("all_refs", refset, name) in res:
                row["all_refs"] = res[("all_refs", refset, name)]
            loo = [res[(f"loo{r}", refset, name)] for r in range(runs) if (f"loo{r}", refset, name) in res]
            if loo:
                row["leave_one_out_mean"] = float(np.mean(loo))
            table[refset][name] = row
    return {"sentences": len(d.ids), "sentences_with_fluency_refs": len(some),
            "sentences_with_2plus_fluency_refs": len(multi),
            "winner": dict(Counter(v["model"] for v in sel.values() if v["model"])),
            "leave_one_out_runs": runs, "gleu": table}


# ---------------------------------------------------------------- summary
def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fci(c):
    return f"{f3(c['value'])} [{f3(c['ci'][0])}, {f3(c['ci'][1])}]"


def pct(x):
    return f"{100 * x:.0f}%"


def write_summary(R, d, path):
    s, M = R["settings"], len(d.models)
    most = M // 2 + 1
    hs = s["human_comparison_sentences"]
    L = ["# YACLC case study: results", "",
         f"Reported sentences: {s['sentences']} (eval split). Panel: {', '.join(s['models'])}. "
         f"Edits match exactly (same span and replacement) unless marked 'location'. "
         f"95% CIs resample sentences ({REPS} bootstrap samples).", "",
         f"- Sentences with an answer from every model: minimal {s['complete']['minimal']}, fluency {s['complete']['fluency']}.",
         f"- Comparisons with annotators (Q1, Q2) use sentences that also have at least {M} minimal annotators "
         f"({hs['minimal']}) or at least 2 fluency annotators ({hs['fluency']}).",
         f"- Selection consensus: an edit counts when at least {s['k']} of the other {M - 1} models propose it."]
    if s["strict"]:
        L.append(f"- Strict-parsing check: answers not read as strict JSON were treated as failures: {s['dropped']}.")

    for obj in OBJECTIVES:
        q = R["q1"][obj]["exact"]
        L += ["", f"## Q1. Model support and human support ({obj}{', contrast' if obj == 'fluency' else ''}; {q['sentences']} sentences)", "",
              "| Models proposing the edit | Edits | Mean share of annotators making it [95% CI] | Made by at least one annotator | Made by most annotators |",
              "|---|---|---|---|---|"]
        L += [f"| {r['models']} | {r['edits']:,} | {f3(r['mean_annotator_share'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}] | "
              f"{pct(r['made_by_any_annotator'])} | {pct(r['made_by_most_annotators'])} |" for r in q["forward"]]
        if obj == "minimal":
            L += ["", "Reverse view: edits made by annotators, grouped by the share of annotators making them.", "",
                  f"| Share of annotators | Edits | Mean number of models proposing it [95% CI] | Proposed by at least one model | Proposed by {most}+ models |",
                  "|---|---|---|---|---|"]
            L += [f"| {r['annotator_share']} | {r['edits']:,} | {f3(r['mean_models'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}] | "
                  f"{pct(r['proposed_by_any_model'])} | {pct(r[f'proposed_by_{most}plus_models'])} |" for r in q["reverse"]]
        L.append("")
        for key in KEYS:
            c = R["q1"][obj][key]["spearman_models_vs_annotator_share"]
            L.append(f"Spearman, number of models vs share of annotators ({key}): among model edits {fci(c['model_edits'])}; "
                     f"among annotator edits {fci(c['human_edits'])}.  ")
        if obj == "fluency":
            L.append("Fluency shares come from 2-6 annotators per sentence, so they are coarse.")

    L += ["", "## Q2. Agreement (pooled pairwise edit F1)", "",
          f"Human-human and human-model draw {M} annotators per sentence for minimal and 2 for fluency "
          f"({SUBSAMPLES} draws).", "",
          "| Objective | Edits | Sentences | Model-model | Human-human | Human-model |", "|---|---|---|---|---|---|"]
    for obj in OBJECTIVES:
        for key in KEYS:
            q = R["q2"][obj][key]
            L.append(f"| {obj} | {key} | {q['sentences']} | {fci(q['model_model'])} | {fci(q['human_human'])} | {fci(q['human_model'])} |")
    q = R["q2"]["minimal_on_fluency_sentences"]
    L.append(f"| minimal, same sentences as fluency | exact | {q['sentences']} | {fci(q['model_model'])} | {fci(q['human_human'])} | {fci(q['human_model'])} |")
    a, b = R["q2"]["minimal"]["exact"], R["q2"]["fluency"]["exact"]
    L.append(f"\nModel-model F1 on every sentence with all models' answers: minimal {fci(a['model_model_all_sentences'])} "
             f"({a['sentences_all']}), fluency {fci(b['model_model_all_sentences'])} ({b['sentences_all']}).")

    L += ["", "Edits per sentence and share of sentences left unchanged (exact edits, same sentences as the table above):", "",
          "| | Minimal: edits | Minimal: unchanged | Fluency: edits | Fluency: unchanged |", "|---|---|---|---|---|"]
    for m in list(d.models) + ["annotators"]:
        L.append(f"| {m} | {a['edits_per_sentence'][m]:.2f} | {pct(a['unchanged_share'][m])} | "
                 f"{b['edits_per_sentence'][m]:.2f} | {pct(b['unchanged_share'][m])} |")

    L += ["", "Per model (minimal, exact):", "", "| Model | Region | F1 with other models | F1 with annotators |", "|---|---|---|---|"]
    L += [f"| {m} | {v['region']} | {f3(v['with_other_models'])} | {f3(v['with_annotators'])} |" for m, v in a["per_model"].items()]
    L.append("")
    for obj in OBJECTIVES:
        for key in KEYS:
            g = R["q2"][obj][key].get("region")
            if g:
                line = (f"- Region ({obj}, {key}): same-region pairs ({', '.join(g['same_region_pairs'])}) {f3(g['same_region'])}, "
                        f"cross-region {f3(g['cross_region'])}, difference {fci(g['difference'])}")
                if "cross_region_partnered_models" in g:
                    line += (f"; cross-region among models that have a same-region partner {f3(g['cross_region_partnered_models'])}, "
                             f"difference {fci(g['difference_partnered_models'])}")
                L.append(line + ".")
    L += ["", "Do humans and models disagree on the same sentences? (disagreement = 1 - mean pairwise sentence F1)", ""]
    for obj in OBJECTIVES:
        for key in KEYS:
            c = R["q2"][obj][key]["disagreement_correlation"]
            L.append(f"- {obj}, {key}: Spearman {fci(c['spearman'])}; controlling for sentence length "
                     f"{fci(c['partial_spearman_controlling_length'])}.")
    for key in KEYS:
        t = R["q2"]["minimal"][key].get("loo_consensus")
        if t:
            L += ["", f"Each voter against the leave-one-out consensus of a group (minimal, {key}; {M - 1} other voters, "
                      f"an edit counts at {d.k}+):", "", "| | Precision | Recall | F1 |", "|---|---|---|---|"]
            L += [f"| {row} | {fci(v['precision'])} | {fci(v['recall'])} | {fci(v['f1'])} |" for row, v in t.items()]

    sp = R["q2"]["minimal"]["exact"].get("spread")
    if sp:
        g, every = sp["group_size"], sp["all_annotators"]
        tot = sum(every.values())
        L += ["", f"How widely each minimal edit is shared (exact; {sp['sentences']} sentences). All annotators: "
                  f"{tot:,} distinct edits, {every.get(1, every.get('1', 0)) / tot:.0%} made by one annotator. "
                  f"Distinct edits by how many of {g} make them ({g} annotators: mean of {SUBSAMPLES} draws):", "",
              "| | " + " | ".join(str(c) for c in range(1, g + 1)) + " | total |", "|---|" + "---|" * (g + 1)]
        for grp in ("annotators", "models"):
            v = [sp[grp].get(c, sp[grp].get(str(c), 0)) for c in range(1, g + 1)]
            L.append(f"| {g} {grp} | " + " | ".join(f"{x:,.0f}" for x in v) + f" | {sum(v):,.0f} |")

    ch = R["q2"]["minimal"].get("chunks")
    if ch:
        L += ["", f"Agreement on CLEME chunks (minimal; overlapping or touching edits of two corrections merged; "
                  f"{ch['sentences']} sentences, the same annotator draws):", "",
              "| | Model-model | Annotator-annotator | Annotator-model |", "|---|---|---|---|"]
        for view in ("exact", "location"):
            v = ch[view]
            L.append(f"| {view} | {fci(v['model_model'])} | {fci(v['human_human'])} | {fci(v['human_model'])} |")

    cp = R.get("cross_pool")
    if cp:
        sizes = cp["pool_sizes"]
        L += ["", f"Cross-pool scoring (minimal; F0.5 by {d.scorer_name}, best reference per sentence; {cp['sentences']} sentences; "
                  f"annotator outputs and pools: mean of {cp['runs']} random draws; model outputs: mean over models and over "
                  "every combination of the other models). F0.5 by number of references in the pool:", "",
              "| Output vs pool | " + " | ".join(f"{n} ref{'s' if n > 1 else ''}" for n in sizes) +
              f" | P / R with {sizes[-1]} |", "|---|" + "---|" * (len(sizes) + 1)]
        def at(v, n):
            return v[n] if n in v else v[str(n)]

        for key, v in cp["table"].items():
            last = at(v, sizes[-1])
            L.append(f"| {key} | " + " | ".join(f3(at(v, n)["f0.5"]) for n in sizes) +
                     f" | {f3(last['precision'])} / {f3(last['recall'])} |")
        L += ["", f"Mixed pools of {sizes[-1]} references, F0.5 by how many are annotators (the rest are models):", "",
              "| Output | " + " | ".join(f"{h} annotators + {sizes[-1] - h} models" for h in range(sizes[-1] + 1)) + " |",
              "|---|" + "---|" * (sizes[-1] + 1)]
        for o, v in cp["mixed"].items():
            L.append(f"| {'an annotator' if o == 'annotator' else 'a model'} | " +
                     " | ".join(f3(at(v, h)["f0.5"]) for h in range(sizes[-1] + 1)) + " |")
        L += ["", f"Per model, F0.5 with {sizes[-1]} references:", "", "| Model | vs annotators | vs other models |", "|---|---|---|"]
        for m, v in cp["per_model"].items():
            L.append(f"| {m} | {f3(at(v['annotators'], sizes[-1])['f0.5'])} | {f3(at(v['models'], sizes[-1])['f0.5'])} |")

    sel = R["q3"]["selection_minimal"]
    L += ["", "## Q3. Selection by agreement", "",
          f"Minimal: retained {sel['retained']} of {sel['sentences']} sentences ({pct(sel['coverage'])}); "
          f"status {sel['status']}; selected model {sel['winner']}."]
    m2 = R["q3"].get("minimal")
    if m2:
        L += ["", f"Minimal, F0.5 by {d.scorer_name} (characters). 'Selected' on all sentences outputs the source where selection "
              f"abstains. 'Vote' applies every edit proposed by {most}+ models. Leave-one-out columns: one annotator per "
              "sentence is left out ('human') and every row is scored against the same remaining references "
              f"(mean of {m2['leave_one_out_runs']} runs; {m2['leave_one_out_sentences']} sentences with at least two "
              f"annotators, {m2['leave_one_out_retained']} of them retained).", "",
              f"| System | All {sel['sentences']}: P / R / F0.5 | Retained {sel['retained']}: P / R / F0.5 | "
              "Leave one out, all: F0.5 | Leave one out, retained: F0.5 |", "|---|---|---|---|---|"]

        def prf(x):
            return " / ".join(f3(v) for v in x.values()) if x else "-"
        for name in ["human"] + list(d.models) + ["selected", "vote"]:
            x, y = m2["scores"]["all"].get(name, {}), m2["scores"]["retained"].get(name, {})
            la, lb = x.get("leave_one_out_mean"), y.get("leave_one_out_mean")
            L.append(f"| {name} | {prf(x.get('all_refs'))} | {prf(y.get('all_refs'))} | "
                     f"{f3(la['f0.5']) if la else '-'} | {f3(lb['f0.5']) if lb else '-'} |")
    fl = R["q3"].get("fluency")
    if fl:
        L += ["", f"Fluency, GLEU (characters). Selection: the candidate with the highest mean sentence GLEU against the other "
                  f"models, no abstention; selected model {fl['winner']}. Fluency references exist for "
                  f"{fl['sentences_with_fluency_refs']} sentences; 'fluency + minimal' uses all {fl['sentences']}. "
                  "Leave-one-out columns: one fluency annotator is left out ('human') and every row is scored against the "
                  f"same remaining references; the fluency-only version uses the {fl['sentences_with_2plus_fluency_refs']} "
                  "sentences with at least two fluency annotators.", "",
              "| System | Fluency refs | Fluency + minimal refs | Leave one out, fluency refs | Leave one out, fluency + minimal refs |",
              "|---|---|---|---|---|"]
        for name in ["human", "source"] + list(d.models) + ["selected"]:
            x, y = fl["gleu"]["fluency"].get(name, {}), fl["gleu"]["fluency+minimal"].get(name, {})
            L.append((f"| {name} | {f3(x.get('all_refs'))} | {f3(y.get('all_refs'))} | "
                      f"{f3(x.get('leave_one_out_mean'))} | {f3(y.get('leave_one_out_mean'))} |").replace("n/a", "-"))
    Path(path).write_text("\n".join(L) + "\n", encoding="utf8")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated subset of the panel (default: the whole panel)")
    ap.add_argument("--k", type=int, help="consensus threshold among the other models (default: a majority of them)")
    ap.add_argument("--strict", action="store_true", help="treat answers not read as strict JSON as failures")
    ap.add_argument("--no-scoring", action="store_true", help="skip the F0.5 and GLEU scoring")
    ap.add_argument("--runs", type=int, default=10,
                    help="leave-one-annotator-out runs and random annotator draws for cross-pool scoring (default 10)")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel scoring processes")
    ap.add_argument("--edits", help="folder of edit records to analyse (default data/edits)")
    ap.add_argument("--scorer", choices=["jp-errant", "maxmatch"], default="jp-errant",
                    help="F0.5 by jp-errant's exact edit matching (default) or by MaxMatch")
    ap.add_argument("--out", default="results/yaclc")
    args = ap.parse_args()
    use_edits(args.edits)

    cfg = load_config()
    models = list(cfg["panel"])
    if args.models:
        wanted = args.models.split(",")
        unknown = set(wanted) - set(models)
        if unknown:
            raise SystemExit(f"not in the panel: {sorted(unknown)}")
        models = [m for m in models if m in wanted]
    k = args.k or (len(models) - 1) // 2 + 1
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    d = Data(cfg, models, k, args.strict)
    d.scorer, d.scorer_name = ("jperrant" if args.scorer == "jp-errant" else "m2"), args.scorer
    if d.unit != "char" and not args.no_scoring:
        raise SystemExit("F0.5 is computed on characters: use --no-scoring with word-level edit records")
    rec = edits_path("yaclc.jsonl")
    R = {"settings": {"edits": str(rec.relative_to(ROOT) if rec.is_relative_to(ROOT) else rec),
                      "unit": d.unit, "scorer": args.scorer,
                      "sentences": len(d.ids), "models": models, "k": k, "strict": args.strict,
                      "dropped": d.dropped, "seed": d.seed, "bootstrap": REPS, "annotator_draws": SUBSAMPLES,
                      "complete": {obj: len(d.complete(obj)) for obj in OBJECTIVES}}}
    print(f"{len(d.ids)} sentences; panel {models}; k={k}; complete: {R['settings']['complete']}", flush=True)

    # Q1 and Q2 compare models with annotators: sentences with every model's answer and enough
    # annotators (as many as the panel for minimal; two for fluency, which rarely has more)
    need = {"minimal": len(models), "fluency": 2}
    hids = {obj: [i for i in d.complete(obj) if len(d.annotators("exact", obj, i)) >= need[obj]] for obj in OBJECTIVES}
    R["settings"]["human_comparison_sentences"] = {obj: len(v) for obj, v in hids.items()}
    R["q1"] = {obj: {key: q1(d, obj, key, hids[obj]) for key in KEYS} for obj in OBJECTIVES}
    print(f"Q1 done ({time.time() - t0:.0f}s)", flush=True)

    R["q2"] = {}
    for obj in OBJECTIVES:
        R["q2"][obj] = {key: q2(d, obj, key, hids[obj], need[obj]) for key in KEYS}
        for key in KEYS:
            S = [[d.sets(key, obj, m, i) for i in d.complete(obj)] for m in models]
            I, T = pair_arrays([(S[a], S[b]) for a, b in combinations(range(len(models)), 2)])
            R["q2"][obj][key]["model_model_all_sentences"] = ci(boot(mean_f1, [I, T], d.seed))
            R["q2"][obj][key]["sentences_all"] = len(d.complete(obj))
    both = [i for i in hids["fluency"] if i in set(hids["minimal"])]
    R["q2"]["minimal_on_fluency_sentences"] = q2(d, "minimal", "exact", both, need["minimal"], full=False)
    R["q2"]["minimal"]["exact"]["spread"] = spread(d, "minimal", "exact", hids["minimal"])
    R["q2"]["minimal"]["chunks"] = chunk_agreement(d, "minimal", hids["minimal"], need["minimal"])
    print(f"Q2 done ({time.time() - t0:.0f}s)", flush=True)

    sel_min, sel_flu = select_minimal(d), select_fluency(d)
    status = Counter(v["status"] for v in sel_min.values())
    R["q3"] = {"selection_minimal": {"sentences": len(d.ids), "retained": sum(1 for v in sel_min.values() if v["model"]),
                                     "coverage": sum(1 for v in sel_min.values() if v["model"]) / len(d.ids),
                                     "status": dict(status),
                                     "winner": dict(Counter(v["model"] for v in sel_min.values() if v["model"]))}}
    write_jsonl(out / "selection.jsonl", [{"item_id": i, "minimal": sel_min[i], "fluency": sel_flu[i]} for i in d.ids])
    if not args.no_scoring:
        R["cross_pool"] = cross_pool(d, hids["minimal"], args.runs, args.workers)
        R["q3"]["minimal"] = q3_minimal(d, sel_min, args.runs, args.workers)
        R["q3"]["fluency"] = q3_fluency(d, sel_flu, args.runs, args.workers)
    print(f"Q3 done ({time.time() - t0:.0f}s)", flush=True)

    with open(out / "results.json", "w", encoding="utf8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_summary(R, d, out / "summary.md")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/: summary.md, results.json, "
          f"selection.jsonl ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
