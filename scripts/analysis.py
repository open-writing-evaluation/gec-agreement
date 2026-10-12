"""Shared analysis helpers: edit sets, agreement, selection and GLEU.

Two edits agree exactly if they change the same source span in the same way, and by location if they change
the same span. A linked movement is one edit.
"""
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from common import edits_path, m2_score, read_jsonl, tokenize

REPS = 1000          # bootstrap resamples (sentences or texts)
MOVE = "\x00"        # marks a linked movement in an edit key (never part of a text)


# ---------------------------------------------------------------- items
def key_exact(e):
    if len(e) > 6:                       # one of the two edits of a linked movement
        start, end, dest = e[6]
        return (start, end, f"{MOVE}{dest}")
    return (e[0], e[1], e[3])


def key_location(e):
    return key_exact(e) if len(e) > 6 else (e[0], e[1])


def physical(keys, src, sep):
    """Exact edit keys as edits to apply, (start, end, correction): a linked movement becomes its deletion at
    the origin and its insertion at the destination. src: source units; sep joins units ("" for characters)."""
    out = []
    for s, e, c in keys:
        if c.startswith(MOVE):
            d = int(c[len(MOVE):])
            out += [(s, e, ""), (d, d, sep.join(src[s:e]))]
        else:
            out.append((s, e, c))
    return out


class Item:
    """One source with its human corrections and model corrections, as edit sets."""
    def __init__(self, item_id, split, unit=None):
        self.item_id, self.split, self.unit = item_id, split, unit
        self.human = defaultdict(list)      # objective -> [(edit set, count, target)]
        self.models = defaultdict(dict)     # objective -> {model: edit set}
        self.targets = defaultdict(dict)    # objective -> {model: target text}
        self.records = defaultdict(dict)    # objective -> {target text: edit records in file order}

    def annotators(self, objective):
        """One edit set per human annotator (identical corrections repeated by their count)."""
        return [s for s, n, _ in self.human[objective] for _ in range(n)]


def load_items(set_name, keyf=key_exact):
    items = {}
    for r in read_jsonl(edits_path(f"{set_name}.jsonl")):
        it = items.setdefault(r["item_id"], Item(r["item_id"], r.get("split"), r.get("unit")))
        edits = frozenset(keyf(e) for e in r["edits"])
        it.records[r["objective"]][r["target"]] = r["edits"]
        if r["origin"] == "human":
            it.human[r["objective"]].append((edits, r["count"], r["target"]))
        else:
            it.models[r["objective"]][r["origin"]] = edits
            it.targets[r["objective"]][r["origin"]] = r["target"]
    return items


def record_edits(item, objective):
    """Chinese (characters): {correction characters: [(start, end, replacement characters)]} for every human and
    model correction of one item, from its edit records in file order (the two edits of a linked movement
    included), in the format of common.extract_edits."""
    return {tuple(tokenize(t, "char")): [(e[0], e[1], tuple(e[3])) for e in recs]
            for t, recs in item.records[objective].items()}


def drop_tolerant(items_by_key, set_name, ids, models, objectives, cfg):
    """Strict-parsing check: answers not read as strict JSON count as generation failures.
    items_by_key: {key name: {item_id: Item}}; returns the number dropped per model/objective."""
    from runs import load_responses
    first = next(iter(items_by_key.values()))
    dropped = {}
    for m in models:
        for obj in objectives:
            resp = load_responses(set_name, m, obj, cfg["panel"][m], cfg["prompts"]["version"])
            bad = [i for i in ids if m in first[i].models[obj] and resp.get(i, {}).get("parse_method") != "json"]
            for i in bad:
                for items in items_by_key.values():
                    items[i].models[obj].pop(m, None)
                    items[i].targets[obj].pop(m, None)
            dropped[f"{m}/{obj}"] = len(bad)
    return dropped


# ---------------------------------------------------------------- agreement
def f1_sets(a, b):
    """Sentence-level edit F1; two empty sets agree (both leave the text unchanged)."""
    if not a and not b:
        return 1.0
    return 2 * len(a & b) / (len(a) + len(b))


def micro_f1(pairs):
    """Corpus-level edit F1 over (set, set) pairs; None if neither side has any edit."""
    inter = sum(len(a & b) for a, b in pairs)
    total = sum(len(a) + len(b) for a, b in pairs)
    return None if total == 0 else 2 * inter / total


def micro_prf(pairs):
    """Precision, recall, F1 of the first set against the second, pooled over pairs."""
    tp = sum(len(a & b) for a, b in pairs)
    pa = sum(len(a) for a, _ in pairs)
    pb = sum(len(b) for _, b in pairs)
    p = tp / pa if pa else None
    r = tp / pb if pb else None
    f = 2 * tp / (pa + pb) if pa + pb else None
    return p, r, f


def consensus(sets, k):
    c = Counter(e for s in sets for e in s)
    return frozenset(e for e, n in c.items() if n >= k)


def select_candidate(cands, k, order):
    """Leave-one-out consensus selection.

    cands: {model: edit set}. Each candidate is scored by edit F1 against the consensus of the
    other models (edits proposed by at least k of them); both empty counts as agreement. The best
    candidate wins; ties go to fewer edits, then to the fixed model order. The selection abstains
    when the winner shares nothing with its consensus (score 0). Returns (model or None, score, consensus).
    """
    scored = []
    for m, s in cands.items():
        cons = consensus([o for n, o in cands.items() if n != m], k)
        scored.append((f1_sets(s, cons), -len(s), -order.index(m), m, cons))
    scored.sort(reverse=True)
    score, _, _, m, cons = scored[0]
    return (m if score > 0 else None), score, cons


def pair_arrays(pairs):
    """pairs: [(edit sets over items, edit sets over items)] -> shared and total edit counts,
    arrays of shape (pair, item)."""
    inter = np.array([[len(a & b) for a, b in zip(A, B)] for A, B in pairs], dtype=float)
    total = np.array([[len(a) + len(b) for a, b in zip(A, B)] for A, B in pairs], dtype=float)
    return inter, total


def mean_f1(inter, total):
    """Mean over pairs (leading axes) of pooled edit F1: 2 x shared edits / edits of both."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nanmean(2 * inter / total)


def ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


# ---------------------------------------------------------------- bootstrap (resampling items)
def boot_idx(n, seed):
    return np.random.default_rng(seed).integers(0, n, size=(REPS, n))


def boot_draws(fn, arrays, seed):
    """fn(per-item sums) on the full data and on REPS resamples of items.
    arrays: numpy arrays whose last axis is the item; fn may return a number or an array."""
    point = fn(*(a.sum(-1) for a in arrays))
    draws = np.array([fn(*(a[..., ix].sum(-1) for a in arrays)) for ix in boot_idx(arrays[0].shape[-1], seed)],
                     dtype=float)
    return point, draws


def boot(fn, arrays, seed):
    """Point estimate and 95% percentile CI."""
    point, draws = boot_draws(fn, arrays, seed)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return point, lo, hi


def ci(t):
    return {"value": float(t[0]), "ci": [float(t[1]), float(t[2])]}


def partial_spearman(x, y, z):
    """Spearman correlation of x and y controlling for z (partial correlation of ranks)."""
    c = np.corrcoef([rankdata(x), rankdata(y), rankdata(z)])
    return (c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2))


def corr_ci(x, y, seed, control=None):
    """Spearman (or partial Spearman controlling for `control`) with a bootstrap CI over items."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    stat = (lambda ix: spearmanr(x[ix], y[ix])[0]) if control is None else \
           (lambda ix: partial_spearman(x[ix], y[ix], np.asarray(control, dtype=float)[ix]))
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = [stat(ix) for ix in boot_idx(len(x), seed)]
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return ci((stat(np.arange(len(x))), lo, hi))


# ---------------------------------------------------------------- GLEU (Napoles et al. 2016, "GLEU without tuning")
def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) + 1 - n))


def gleu_stats(hyp, src, ref, order=4):
    """Sufficient statistics as in the official gleu.py (one hypothesis, one reference)."""
    stats = [len(hyp), len(ref)]
    for n in range(1, order + 1):
        h, s, r = _ngrams(hyp, n), _ngrams(src, n), _ngrams(ref, n)
        s_diff = Counter({g: c for g, c in s.items() if g not in r})   # source n-grams absent from the reference
        stats.append(max(sum((h & r).values()) - sum((h & s_diff).values()), 0))
        stats.append(max(len(hyp) + 1 - n, 0))
    return stats


def gleu_score(stats, smooth=False):
    if smooth:
        stats = [s if s != 0 else 1 for s in stats]
    if any(x == 0 for x in stats):
        return 0.0
    c, r = stats[:2]
    log_prec = sum(math.log(x / y) for x, y in zip(stats[2::2], stats[3::2])) / 4
    return math.exp(min(0, 1 - r / c) + log_prec)


def corpus_gleu(hyps, srcs, refs, iterations=500, seed=2026):
    """Corpus GLEU with multiple references, as the official script: each iteration draws one
    reference per sentence at random and sums the statistics; the score is the mean over iterations.
    refs[i] is the list of references for sentence i (one per annotator)."""
    per = [np.array([gleu_stats(h, s, r) for r in rs], dtype=float) for h, s, rs in zip(hyps, srcs, refs)]
    n_refs = np.array([len(p) for p in per])
    offsets = np.concatenate([[0], np.cumsum(n_refs)[:-1]])
    flat = np.concatenate(per)
    rng = np.random.default_rng(seed)
    pick = offsets + (rng.random((iterations, len(per))) * n_refs).astype(int)
    totals = flat[pick].sum(axis=1)                     # (iterations, statistics)
    return float(np.mean([gleu_score(list(t)) for t in totals]))


def sentence_gleu(hyp, src, ref):
    return gleu_score(gleu_stats(hyp, src, ref), smooth=True)


# ---------------------------------------------------------------- parallel scoring (F0.5, GLEU)
# ---------------------------------------------------------------- F0.5 by jp-errant's exact edit matching
_EDITS = {}


def jperrant_edits(src, hyp):
    """jp-errant's character edits from src to hyp (as in 03_edits.py), as (start, end, correction units)."""
    key = (tuple(src), tuple(hyp))
    if key not in _EDITS:
        if "annotate" not in _EDITS:
            import importlib.util
            spec = importlib.util.spec_from_file_location("edits03", Path(__file__).resolve().parent / "03_edits.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EDITS["module"], _EDITS["annotate"] = mod, mod.make_parser("zh", "char")[1]
        mod = _EDITS["module"]
        _EDITS[key] = {(o0, o1, " ".join(c)) for o0, o1, _, c, _, _ in
                       _EDITS["annotate"](mod.char_doc("".join(src)), mod.char_doc("".join(hyp)))}
    return _EDITS[key]


def _fscore(tp, fp, fn, beta):
    p = tp / (tp + fp) if fp else 1.0
    r = tp / (tp + fn) if fn else 1.0
    return p, r, ((1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0)


def jperrant_score(hyp_tokens, src_tokens, golds, beta=0.5):
    """Corpus P, R, F0.5 as in jp-errant's (and ERRANT's) compare: the output is split into edits by jp-errant,
    like the references, an edit counts only if a reference has the same span and correction, and each sentence
    uses the reference that gives the best running F0.5."""
    TP = FP = FN = 0
    for hyp, src, gold in zip(hyp_tokens, src_tokens, golds):
        h, best = jperrant_edits(src, hyp), None
        for k in sorted(gold):
            r = {(s, e, cors[0]) for s, e, _, cors in gold[k]}
            tp, fp, fn = len(h & r), len(h - r), len(r - h)
            cand = (round(_fscore(TP + tp, FP + fp, FN + fn, beta)[2], 4), tp, -fp, -fn)
            if best is None or cand > best[0]:
                best = (cand, tp, fp, fn)
        TP, FP, FN = TP + best[1], FP + best[2], FN + best[3]
    return _fscore(TP, FP, FN, beta)


def _job(job):
    kind, name, hyps, srcs, refs, seed = job
    if kind == "jperrant":
        return name, jperrant_score(hyps, srcs, refs)
    if kind == "m2":
        return name, m2_score(hyps, srcs, refs)
    return name, corpus_gleu(hyps, srcs, refs, seed=seed)


def run_jobs(jobs, workers, label):
    """jobs: (kind "jperrant", "m2" (MaxMatch) or "gleu", name, hypotheses, sources, references, seed)."""
    import time
    from multiprocessing import Pool
    out, t0 = {}, time.time()
    with Pool(workers) as pool:
        for k, (name, res) in enumerate(pool.imap_unordered(_job, jobs), 1):
            out[name] = res
            if k % 20 == 0 or k == len(jobs):
                print(f"  {label}: {k}/{len(jobs)} scored ({time.time() - t0:.0f}s)", flush=True)
    return out
