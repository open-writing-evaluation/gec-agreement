"""WIF analyses on the 104 French texts. No API calls.

  Q4  targets without references: agreed edits, contested spots, agreement by grade
  Q5  checks without new annotation: documented learner forms, error types, LanguageTool

LanguageTool runs locally (Java 17 or later; downloaded on first use). Reads data/edits/wif.jsonl and writes
results/wif/ (or --out).

  python scripts/05_wif.py
  python scripts/05_wif.py --strict --out results/checks/strict_parsing_wif
"""
import argparse
import difflib
import hashlib
import json
import random
import re
import time
import unicodedata
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from analysis import (boot, boot_draws, ci, corr_ci, drop_tolerant, f1_sets, key_exact, key_location,
                      load_items, mean_f1, pair_arrays, select_candidate)
from common import DATA, ROOT, edits_path, load_config, normalize, read_jsonl, tokenize, use_edits, write_jsonl

warnings.filterwarnings("ignore", category=RuntimeWarning)   # empty means in bootstrap samples become NaN

OBJECTIVES = ("minimal", "fluency")
KEYS = {"exact": key_exact, "location": key_location}
GRADES = (6, 7, 8, 9)
LT_VERSION = "6.8"
LT_EXCLUDED = {"typographical", "whitespace", "style"}     # issue types that are formatting or style, not errors

# Lindqvist (2026, Section 2), summarizing Lindqvist (2021): variants found in WIF -> expected word
KNOWN_FORMS = {
    "mère": (["méré", "mere", "mére", "maire", "merè", "mèrè"], r"\bmères?\b"),
    "fille": (["fill"], r"\bfilles?\b"),
    "garçon": (["garcon", "garquon", "garzon"], r"\bgarçons?\b"),
    "panier": (["basquette", "basquet", "bascet", "baskuette", "basquete", "baskét", "basket", "korg"], r"\bpaniers?\b"),
    "manger": (["äta", "comer"], r"\bmang"),
}

# Coarse error types of word-level edits (error_type below); rules apply in the order listed there
ERROR_TYPES = ["other word form", "case or accents only", "word choice", "verb form", "determiner form",
               "missing word", "unneeded word", "word order", "punctuation"]


# ---------------------------------------------------------------- data
class Corpus:
    """Model edit sets for one corpus (WIF texts or YACLC sentences)."""
    def __init__(self, set_name, ids, models, cfg, strict):
        self.ids, self.models = ids, models
        self.items = {}
        for name, keyf in KEYS.items():
            loaded = load_items(set_name, keyf)
            self.items[name] = {i: loaded[i] for i in ids}
        self.dropped = drop_tolerant(self.items, set_name, ids, models, OBJECTIVES, cfg) if strict else {}

    def sets(self, key, obj, m, i):
        return self.items[key][i].models[obj][m]

    def has(self, obj, m, i):
        return m in self.items["exact"][i].models[obj]

    def complete(self, obj, ids=None):
        return [i for i in (self.ids if ids is None else ids) if all(self.has(obj, m, i) for m in self.models)]

    def target(self, obj, m, i):
        return self.items["exact"][i].targets[obj].get(m)


def is_word(token):
    return any(ch.isalnum() for ch in token)


def edit_info(set_name):
    """(item, exact edit key) -> (original, correction, operation, jp-errant category), from the model edits.
    A linked movement is a word-order change of the moved words."""
    info = {}
    for r in read_jsonl(edits_path(f"{set_name}.jsonl")):
        if r["origin"] != "human":
            for ed in r["edits"]:
                if len(ed) > 6:
                    if ed[4] == "U":
                        info.setdefault((r["item_id"], key_exact(ed)), (ed[2], ed[2], "W", ed[5]))
                else:
                    info.setdefault((r["item_id"], key_exact(ed)), (ed[2], ed[3], ed[4], ed[5]))
    return info


def _plain(s):
    """Lowercase, without diacritics."""
    return "".join(ch for ch in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(ch) != "Mn")


def error_type(o, c, op, cat):
    """A coarse error type for a word-level edit, from its operation, jp-errant's part-of-speech tags and
    how similar the original and corrected forms are (similar: difflib ratio >= 0.5 without diacritics)."""
    if not is_word(o) and not is_word(c):
        return "punctuation"
    if op == "W" or (o and c and sorted(o.split()) == sorted(c.split())):
        return "word order"
    if o and c and _plain(o) == _plain(c):
        return "case or accents only"
    if not o:
        return "missing word"
    if not c:
        return "unneeded word"
    if difflib.SequenceMatcher(None, _plain(o), _plain(c)).ratio() < 0.5:
        return "word choice"
    pos = cat.split(":", 1)[-1]
    if "DET" in pos:
        return "determiner form"
    if "VERB" in pos or "AUX" in pos:
        return "verb form"
    return "other word form"


def first_vs_rest(num, den, mask, seed):
    """Pooled rate per 100 words in the masked texts minus the rest, with a CI resampling texts."""
    m = np.asarray(mask, dtype=float)
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return ci(boot(lambda a, w, a1, w1: 100 * a1 / w1 - 100 * (a - a1) / (w - w1), [num, den, num * m, den * m], seed))


# ---------------------------------------------------------------- Q4
def agreement(c, obj, key, ids, seed):
    S = {m: [c.sets(key, obj, m, i) for i in ids] for m in c.models}
    I, T = pair_arrays([(S[a], S[b]) for a, b in combinations(c.models, 2)])
    return dict(ci(boot(mean_f1, [I, T], seed)), texts=len(ids))


def per_item_agreement(c, obj, key, ids):
    """Mean pairwise edit F1 among the models, per text (two unchanged texts agree)."""
    return np.array([np.mean([f1_sets(c.sets(key, obj, a, i), c.sets(key, obj, b, i))
                              for a, b in combinations(c.models, 2)]) for i in ids])


def agreement_first_vs_rest(c, obj, key, ids, mask, seed):
    """Pooled pairwise F1 in the masked texts minus the rest, with a CI resampling texts."""
    S = {m: [c.sets(key, obj, m, i) for i in ids] for m in c.models}
    I, T = pair_arrays([(S[a], S[b]) for a, b in combinations(c.models, 2)])
    m = np.asarray(mask, dtype=float)
    return ci(boot(lambda a, b, a1, b1: mean_f1(a1, b1) - mean_f1(a - a1, b - b1), [I, T, I * m, T * m], seed))


def edit_records(c, ids, obj, src, most):
    """Distinct edits per text with their support; agreed edits and contested spots."""
    rows, stats = [], {}
    for i in ids:
        by_model = {m: c.sets("exact", obj, m, i) for m in c.models if c.has(obj, m, i)}
        support = Counter(e for s in by_model.values() for e in s)
        spans = Counter((e[0], e[1]) for s in by_model.values() for e in s)
        agreed = {e for e, n in support.items() if n >= most}
        contested = [sp for sp, n in spans.items() if n >= most and not any((e[0], e[1]) == sp for e in agreed)]
        stats[i] = {"distinct": len(support), "agreed": len(agreed), "contested": len(contested),
                    "single": sum(1 for n in support.values() if n == 1),
                    "support": Counter(support.values()), "agreed_set": frozenset(agreed)}
        rows.append({"text_id": i, "objective": obj, "agreed_edits": len(agreed), "contested_spots": len(contested),
                     "edits": [{"start": s, "end": e, "original": " ".join(src[i][s:e]), "correction": rep,
                                "support": support[(s, e, rep)],
                                "models": [m for m, st in by_model.items() if (s, e, rep) in st]}
                               for s, e, rep in sorted(support)]})
    return rows, stats


def region_and_mistral(c, ids, region, seed):
    """Minimal, exact edits: per-model agreement with the others, same- vs cross-region pairs, Mistral's gap."""
    models = c.models
    mm = list(combinations(models, 2))
    S = {m: [c.sets("exact", "minimal", m, i) for i in ids] for m in models}
    I, T = pair_arrays([(S[a], S[b]) for a, b in mm])

    def with_others(Isum, Tsum):
        f1 = 2 * Isum / Tsum
        return {m: float(np.mean([f1[p] for p, pair in enumerate(mm) if m in pair])) for m in models}

    wo = with_others(I.sum(-1), T.sum(-1))
    out = {"sentences_or_texts": len(ids), "model_model": ci(boot(mean_f1, [I, T], seed)), "with_others": wo}
    same = [p for p, (a, b) in enumerate(mm) if region[a] == region[b]]
    partnered = {m for p in same for m in mm[p]}
    cross = [p for p, pair in enumerate(mm) if p not in same and set(pair) <= partnered]
    if same and cross:
        out["same_region"] = float(mean_f1(I[same].sum(-1), T[same].sum(-1)))
        out["cross_region_partnered"] = float(mean_f1(I[cross].sum(-1), T[cross].sum(-1)))
        out["same_minus_cross"] = ci(boot(lambda a, b: mean_f1(a[same], b[same]) - mean_f1(a[cross], b[cross]), [I, T], seed))
    draws = None
    if "mistral" in models and len(models) > 2:
        def gap(a, b):
            w = with_others(a, b)
            return w["mistral"] - np.mean([v for m, v in w.items() if m != "mistral"])
        point, draws = boot_draws(gap, [I, T], seed)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        out["mistral_gap"] = ci((point, lo, hi))
    return out, draws


# ---------------------------------------------------------------- Q5
def known_forms(c, ids, src, agreed, selected):
    """Documented learner variants in the sources: is each occurrence corrected to the expected word?"""
    out = {}
    for word, (variants, expected) in KNOWN_FORMS.items():
        occ = [(i, k) for i in ids for k, tok in enumerate(src[i]) if tok.lower() in variants]
        res = {"variants_found": dict(Counter(src[i][k].lower() for i, k in occ)), "occurrences": len(occ),
               "texts": len({i for i, _ in occ})}
        if not occ:
            out[word] = res
            continue

        def outcome(edits, k):
            cover = [rep for s, e, rep in edits if s <= k < e]
            if not cover:
                return "unchanged"
            return "expected" if any(re.search(expected, rep, re.I) for rep in cover) else "other"

        res["models"] = {m: dict(Counter(outcome(c.sets("exact", "minimal", m, i), k) for i, k in occ))
                         for m in c.models}
        res["agreed"] = dict(Counter(outcome(agreed[i], k) for i, k in occ))
        res["selected"] = dict(Counter(outcome(c.sets("exact", "minimal", selected[i], i) if selected[i] else (), k)
                                       for i, k in occ))
        out[word] = res
    return out


def languagetool(texts):
    """texts: {key: text}. LanguageTool matches per text, run locally and cached per LanguageTool version."""
    path = DATA / "wif" / f"languagetool_{LT_VERSION}.jsonl"
    cache = {r["sha1"]: r["matches"] for r in read_jsonl(path)}
    sha = {k: hashlib.sha1(t.encode("utf8")).hexdigest() for k, t in texts.items()}
    todo = {sha[k]: t for k, t in texts.items() if sha[k] not in cache}
    if todo:
        import language_tool_python
        print(f"LanguageTool {LT_VERSION}: checking {len(todo)} texts (the first run downloads LanguageTool, about 260 MB)",
              flush=True)
        tool = language_tool_python.LanguageTool("fr", language_tool_download_version=LT_VERSION)
        try:
            with open(path, "a", encoding="utf8") as f:
                for h, t in todo.items():
                    ms = [{"rule": m.rule_id, "category": m.category, "type": m.rule_issue_type,
                           "string": t[m.offset:m.offset + m.error_length]} for m in tool.check(t)]
                    cache[h] = ms
                    f.write(json.dumps({"sha1": h, "matches": ms}, ensure_ascii=False) + "\n")
        finally:
            tool.close()
    return {k: cache[sha[k]] for k in texts}


def lt_stats(lt, ids, words, versions):
    counted = lambda ms: [m for m in ms if m["type"] not in LT_EXCLUDED]
    key = lambda m: (m["rule"], m["string"].lower())
    W = sum(words[i] for i in ids)
    out = {}
    for v in versions:
        flags = [m for i in ids for m in counted(lt[(v, i)])]
        row = {"flags_per_100_words": 100 * len(flags) / W,
               "misspellings_per_100_words": 100 * sum(m["type"] == "misspelling" for m in flags) / W,
               "by_type": dict(Counter(m["type"] for m in flags))}
        if v != "source":
            total = cleared = new = 0
            for i in ids:
                s, t = Counter(map(key, counted(lt[("source", i)]))), Counter(map(key, counted(lt[(v, i)])))
                total += sum(s.values()); cleared += sum((s - t).values()); new += sum((t - s).values())
            row["source_flags_cleared"] = cleared / total if total else None
            row["new_flags_per_100_words"] = 100 * new / W
        out[v] = row
    return out


# ---------------------------------------------------------------- summary
def f3(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fci(c, d=3):
    f = (lambda x: "-" if x is None or np.isnan(x) else f"{x:.{d}f}")
    return f"{f(c['value'])} [{f(c['ci'][0])}, {f(c['ci'][1])}]"


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def write_summary(R, models, path):
    s = R["settings"]
    L = ["# WIF case study: results", "",
         f"{s['texts']} texts, {s['words']:,} words (punctuation excluded). Panel: {', '.join(models)}. "
         f"Agreed edit: proposed by {s['most']}+ of {len(models)} models. Edits match exactly (same span and replacement) "
         f"unless marked 'location'. 95% CIs resample texts."]
    if s["strict"]:
        L.append(f"Strict-parsing check: answers not read as strict JSON were treated as failures: {s['dropped']}.")
    L += ["", "## Corpus", "", "| Grade | Texts | Words | Words per text |", "|---|---|---|---|"]
    L += [f"| {g} | {v['texts']} | {v['words']:,} | {v['words'] / v['texts']:.0f} |" for g, v in R["corpus"].items()]
    L.append(f"\nUsable answers per model and objective: {R['usable']}.")

    q = R["q4"]
    L += ["", "## Q4. Documented targets (minimal)", "",
          "| Grade | Distinct edits /100 words | Agreed edits /100 words | Share of distinct edits agreed | "
          "Contested spots /100 words | Single-model edits (share) |", "|---|---|---|---|---|---|"]
    for g, v in q["records_by_grade"].items():
        L.append(f"| {g} | {v['distinct_per_100']:.1f} | {v['agreed_per_100']:.1f} | {pct(v['agreed_share'])} | "
                 f"{v['contested_per_100']:.1f} | {pct(v['single_share'])} |")
    sel = q["selection"]
    L.append(f"\nSupport of distinct minimal edits (number of models: edits): {q['support_distribution']}.")
    L.append(f"Text-level selection (YACLC rule): retained {sel['retained']} of {sel['texts']} texts; "
             f"status {sel['status']}; selected model {sel['winner']}.")

    L += ["", "Agreement by grade (pooled pairwise edit F1 among the models):", "",
          "| Grade | Texts | Minimal, exact | Minimal, location | Fluency, exact | Fluency, location |", "|---|---|---|---|---|---|"]
    for g, v in q["agreement_by_grade"].items():
        L.append(f"| {g} | {v['minimal']['exact']['texts']} | {fci(v['minimal']['exact'])} | {fci(v['minimal']['location'])} | "
                 f"{fci(v['fluency']['exact'])} | {fci(v['fluency']['location'])} |")
    t = q["agreement_trend"]
    L += ["", f"Trend with grade (Spearman, grade vs per-text agreement, exact): minimal {fci(t['minimal']['spearman'])}, "
              f"controlling for text length {fci(t['minimal']['partial_controlling_length'])}; fluency {fci(t['fluency']['spearman'])}.  ",
          f"Grade 6 minus grades 7-9 (pooled F1, exact): minimal {fci(t['minimal']['grade6_minus_rest'])}; "
          f"fluency {fci(t['fluency']['grade6_minus_rest'])}."]

    fc = q["french_vs_chinese"]
    zh, fr = fc["chinese"], fc["french"]
    L += ["", "French vs Chinese (minimal, exact; Chinese = the YACLC reported sentences):", "",
          "| | Chinese | French |", "|---|---|---|",
          f"| Items | {zh['sentences_or_texts']} | {fr['sentences_or_texts']} |",
          f"| Model-model F1 | {fci(zh['model_model'])} | {fci(fr['model_model'])} |"]
    if "same_region" in fr:
        L += [f"| Same-region pairs | {f3(zh['same_region'])} | {f3(fr['same_region'])} |",
              f"| Cross-region pairs (models with a same-region partner) | {f3(zh['cross_region_partnered'])} | {f3(fr['cross_region_partnered'])} |",
              f"| Difference | {fci(zh['same_minus_cross'])} | {fci(fr['same_minus_cross'])} |"]
    L += [f"| F1 with the other models: {m} | {f3(zh['with_others'][m])} | {f3(fr['with_others'][m])} |" for m in models]
    if "mistral_gap" in fr:
        L += [f"| Mistral minus the mean of the other models | {fci(zh['mistral_gap'])} | {fci(fr['mistral_gap'])} |",
              "", f"Mistral's gap, French minus Chinese: {fci(fc['mistral_gap_french_minus_chinese'])}."]

    q = R["q5"]
    L += ["", "## Q5. Plausibility checks", "",
          "Documented learner forms (Lindqvist 2026, Section 2). Share of occurrences corrected to the expected word:", "",
          "| Expected word | Variants found | Occurrences (texts) | Models: mean (range) | Agreed edits | Agreed edits: left unchanged | Selected text |",
          "|---|---|---|---|---|---|---|"]
    for word, v in q["known_forms"].items():
        if not v["occurrences"]:
            L.append(f"| {word} | none | 0 | - | - | - | - |")
            continue
        n = v["occurrences"]
        rates = [v["models"][m].get("expected", 0) / n for m in models]
        L.append(f"| {word} | {', '.join(f'{k} ({x})' for k, x in v['variants_found'].items())} | {n} ({v['texts']}) | "
                 f"{pct(np.mean(rates))} ({pct(min(rates))}-{pct(max(rates))}) | {pct(v['agreed'].get('expected', 0) / n)} | "
                 f"{pct(v['agreed'].get('unchanged', 0) / n)} | {pct(v['selected'].get('expected', 0) / n)} |")

    e = q["edits_per_100_words"]
    L += ["", "Minimal edits per 100 words, by grade:", "",
          "| Grade | " + " | ".join(models) + " | Mean | Agreed | Fluency mean |", "|---|" + "---|" * (len(models) + 3)]
    for g, v in e["by_grade"].items():
        L.append(f"| {g} | " + " | ".join(f"{v['minimal'][m]:.1f}" for m in models) +
                 f" | {v['minimal_mean']:.1f} | {v['agreed']:.1f} | {v['fluency_mean']:.1f} |")
    L += ["", f"Trend with grade (Spearman, grade vs per-text edits per 100 words): models' mean {fci(e['trend'])}; "
              f"agreed {fci(e['trend_agreed'])}.  ",
          f"Grade 6 minus grades 7-9 (pooled edits per 100 words): models' mean {fci(e['grade6_minus_rest'], 1)}; "
          f"agreed {fci(e['grade6_minus_rest_agreed'], 1)}."]
    L += ["", "Agreed minimal edits per 100 words by error type (coarse types from the edit operation, jp-errant's "
              "part-of-speech tags and form similarity):", "",
          "| Error type | Edits | Grade 6 | Grade 7 | Grade 8 | Grade 9 | Trend with grade (Spearman) | Grade 6 minus 7-9 | Examples |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t_, v in e["types"].items():
        L.append(f"| {t_} | {v['edits']} | " + " | ".join(f"{v['by_grade'][str(g)]:.1f}" for g in GRADES) +
                 f" | {fci(v['trend'], 2)} | {fci(v['grade6_minus_rest'], 1)} | {'; '.join(v['examples'][:3])} |")

    lt = q.get("languagetool")
    if lt:
        L += ["", f"LanguageTool {LT_VERSION} (local; issue types {', '.join(sorted(LT_EXCLUDED))} not counted; "
                  "a source flag is cleared when the target has no flag from the same rule on the same string):", "",
              "| Text | Flags /100 words | Misspellings /100 words | Source flags cleared | New flags /100 words |", "|---|---|---|---|---|"]
        for v, r in lt["all"].items():
            new = f"{r['new_flags_per_100_words']:.1f}" if v != "source" else "-"
            L.append(f"| {v} | {r['flags_per_100_words']:.1f} | {r['misspellings_per_100_words']:.1f} | "
                     f"{pct(r.get('source_flags_cleared'))} | {new} |")
        L += ["", "| Grade | Source: flags /100 words | Selected: flags /100 words | Selected: source flags cleared |", "|---|---|---|---|"]
        for g, r in lt["by_grade"].items():
            L.append(f"| {g} | {r['source']['flags_per_100_words']:.1f} | {r['selected']['flags_per_100_words']:.1f} | "
                     f"{pct(r['selected']['source_flags_cleared'])} |")
        L.append(f"\nCounted flags by issue type, source: {lt['all']['source']['by_type']}; selected: {lt['all']['selected']['by_type']}.")
    else:
        L += ["", "LanguageTool: not run."]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf8")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated subset of the panel (default: the whole panel)")
    ap.add_argument("--k", type=int, help="text-level selection: consensus threshold among the other models")
    ap.add_argument("--strict", action="store_true", help="treat answers not read as strict JSON as failures")
    ap.add_argument("--no-languagetool", action="store_true", help="skip the LanguageTool check")
    ap.add_argument("--edits", help="folder of edit records to analyse (default data/edits)")
    ap.add_argument("--out", default="results/wif")
    args = ap.parse_args()
    use_edits(args.edits)

    cfg = load_config()
    models = list(cfg["panel"])
    if args.models:
        wanted = args.models.split(",")
        if set(wanted) - set(models):
            raise SystemExit(f"not in the panel: {sorted(set(wanted) - set(models))}")
        models = [m for m in models if m in wanted]
    k = args.k or (len(models) - 1) // 2 + 1
    most = len(models) // 2 + 1
    seed = cfg["seed"]
    region = {m: cfg["panel"][m].get("region") for m in models}
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rows = read_jsonl(DATA / "wif" / "wif.jsonl")
    ids = [r["text_id"] for r in rows]
    grade = {r["text_id"]: r["grade"] for r in rows}
    text = {r["text_id"]: normalize(r["clean"]) for r in rows}
    words = {i: sum(is_word(t) for t in tokenize(text[i], "word")) for i in ids}
    src = {r["item_id"]: r["tokens"] for r in read_jsonl(edits_path("wif.sources.jsonl"))}
    c = Corpus("wif", ids, models, cfg, args.strict)
    by_grade = {g: [i for i in ids if grade[i] == g] for g in GRADES}

    R = {"settings": {"texts": len(ids), "words": sum(words.values()), "models": models, "k": k, "most": most,
                      "strict": args.strict, "dropped": c.dropped, "seed": seed}}
    R["corpus"] = {g: {"texts": len(v), "words": sum(words[i] for i in v)} for g, v in by_grade.items()}
    R["usable"] = {f"{m}/{obj}": sum(c.has(obj, m, i) for i in ids) for m in models for obj in OBJECTIVES}

    # ---- Q4
    comp = {obj: c.complete(obj) for obj in OBJECTIVES}
    rec_rows, rec = [], {}
    for obj in OBJECTIVES:
        r_rows, rec[obj] = edit_records(c, ids, obj, src, most)
        rec_rows += r_rows
    selected, status = {}, Counter()
    for i in ids:
        cands = {m: c.sets("exact", "minimal", m, i) for m in models if c.has("minimal", m, i)}
        m, score, _ = select_candidate(cands, k, models) if cands else (None, 0.0, frozenset())
        selected[i] = m
        status["abstained" if m is None else ("agreed unchanged" if not cands[m] else "retained")] += 1
    for r in rec_rows:
        r["grade"] = grade[r["text_id"]]
        r["selected_minimal"] = selected[r["text_id"]]
    write_jsonl(out / "edit_records.jsonl", rec_rows)

    def rec_summary(sub):
        st = [rec["minimal"][i] for i in sub]
        W = sum(words[i] for i in sub)
        distinct = sum(x["distinct"] for x in st)
        return {"texts": len(sub), "distinct_per_100": 100 * distinct / W,
                "agreed_per_100": 100 * sum(x["agreed"] for x in st) / W,
                "agreed_share": sum(x["agreed"] for x in st) / distinct if distinct else None,
                "contested_per_100": 100 * sum(x["contested"] for x in st) / W,
                "single_share": sum(x["single"] for x in st) / distinct if distinct else None}

    q4 = {"records_by_grade": {**{str(g): rec_summary(v) for g, v in by_grade.items()}, "all": rec_summary(ids)},
          "support_distribution": dict(sorted(sum((rec["minimal"][i]["support"] for i in ids), Counter()).items())),
          "selection": {"texts": len(ids), "retained": sum(1 for i in ids if selected[i]), "status": dict(status),
                        "winner": dict(Counter(selected[i] for i in ids if selected[i]))}}
    q4["agreement_by_grade"] = {
        str(g): {obj: {key: agreement(c, obj, key, c.complete(obj, v), seed) for key in KEYS} for obj in OBJECTIVES}
        for g, v in list(by_grade.items()) + [("all", ids)]}
    q4["agreement_trend"] = {}
    for obj in OBJECTIVES:
        sub = comp[obj]
        agr = per_item_agreement(c, obj, "exact", sub)
        q4["agreement_trend"][obj] = {
            "spearman": corr_ci([grade[i] for i in sub], agr, seed),
            "partial_controlling_length": corr_ci([grade[i] for i in sub], agr, seed, control=[words[i] for i in sub]),
            "grade6_minus_rest": agreement_first_vs_rest(c, obj, "exact", sub, [grade[i] == 6 for i in sub], seed)}
    print(f"Q4 (WIF) done ({time.time() - t0:.0f}s)", flush=True)

    yrows = [r for r in read_jsonl(DATA / "yaclc" / "valid.jsonl") if r["split"] == "eval"]
    y = Corpus("yaclc", [f"Y{r['sentence_id']}" for r in yrows], models, cfg, args.strict)
    zh, zh_draws = region_and_mistral(y, y.complete("minimal"), region, seed)
    fr, fr_draws = region_and_mistral(c, comp["minimal"], region, seed)
    q4["french_vs_chinese"] = {"chinese": zh, "french": fr}
    if fr_draws is not None:
        diff = fr_draws - zh_draws        # independent resamples of the two corpora
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        q4["french_vs_chinese"]["mistral_gap_french_minus_chinese"] = ci(
            (fr["mistral_gap"]["value"] - zh["mistral_gap"]["value"], lo, hi))
    R["q4"] = q4
    print(f"Q4 (French vs Chinese) done ({time.time() - t0:.0f}s)", flush=True)

    # ---- Q5
    agreed = {i: rec["minimal"][i]["agreed_set"] for i in ids}
    q5 = {"known_forms": known_forms(c, comp["minimal"], src, agreed, selected)}
    e = {"by_grade": {}}
    for g, sub in list(by_grade.items()) + [("all", ids)]:
        W = sum(words[i] for i in sub)
        row = {}
        for obj in OBJECTIVES:
            row[obj] = {m: 100 * sum(len(c.sets("exact", obj, m, i)) for i in sub if c.has(obj, m, i)) /
                        sum(words[i] for i in sub if c.has(obj, m, i)) for m in models}
            row[f"{obj}_mean"] = float(np.mean(list(row[obj].values())))
        row["agreed"] = 100 * sum(rec["minimal"][i]["agreed"] for i in sub) / W
        e["by_grade"][str(g)] = row
    sub = comp["minimal"]
    g_sub, w_sub, is6 = [grade[i] for i in sub], [words[i] for i in sub], [grade[i] == 6 for i in sub]
    n_mean = [np.mean([len(c.sets("exact", "minimal", m, i)) for m in models]) for i in sub]
    n_agreed = [len(agreed[i]) for i in sub]
    e["trend"] = corr_ci(g_sub, [100 * n / w for n, w in zip(n_mean, w_sub)], seed)
    e["trend_agreed"] = corr_ci(g_sub, [100 * n / w for n, w in zip(n_agreed, w_sub)], seed)
    e["grade6_minus_rest"] = first_vs_rest(n_mean, w_sub, is6, seed)
    e["grade6_minus_rest_agreed"] = first_vs_rest(n_agreed, w_sub, is6, seed)

    info = edit_info("wif")
    per_type = np.zeros((len(ERROR_TYPES), len(sub)))
    examples = {t_: [] for t_ in ERROR_TYPES}
    for x, i in enumerate(sub):
        for k_ in sorted(agreed[i]):
            o, c_, op, cat = info[(i, k_)]
            t_ = ERROR_TYPES.index(error_type(o, c_, op, cat))
            per_type[t_, x] += 1
            examples[ERROR_TYPES[t_]].append(f"{o or '∅'} → {c_ or '∅'}")
    rng = random.Random(seed)
    e["types"] = {}
    for t_, row in zip(ERROR_TYPES, per_type):
        e["types"][t_] = {
            "edits": int(row.sum()),
            "by_grade": {str(g): 100 * row[np.array(g_sub) == g].sum() / sum(w for w, gg in zip(w_sub, g_sub) if gg == g)
                         for g in GRADES},
            "trend": corr_ci(g_sub, 100 * row / np.array(w_sub), seed),
            "grade6_minus_rest": first_vs_rest(row, w_sub, is6, seed),
            "examples": rng.sample(examples[t_], min(5, len(examples[t_])))}
    q5["edits_per_100_words"] = e

    if not args.no_languagetool:
        try:
            texts = {("source", i): text[i] for i in sub}
            texts.update({(m, i): normalize(c.target("minimal", m, i)) for m in models for i in sub})
            lt = languagetool(texts)
            for i in sub:
                lt[("selected", i)] = lt[(selected[i], i)] if selected[i] else lt[("source", i)]
            versions = ["source"] + models + ["selected"]
            q5["languagetool"] = {"version": LT_VERSION, "texts": len(sub), "all": lt_stats(lt, sub, words, versions),
                                  "by_grade": {str(g): lt_stats(lt, [i for i in sub if grade[i] == g], words, ["source", "selected"])
                                               for g in GRADES}}
        except ImportError:
            print("LanguageTool skipped: language_tool_python is not installed (see README, 'LanguageTool').")
    R["q5"] = q5
    print(f"Q5 done ({time.time() - t0:.0f}s)", flush=True)

    with open(out / "results.json", "w", encoding="utf8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_summary(R, models, out / "summary.md")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/: summary.md, results.json, "
          f"edit_records.jsonl ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
