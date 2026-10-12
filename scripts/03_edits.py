"""Extract M/R/U/W edits for every source-correction pair with jp-errant. No API calls.

Units are characters for Chinese (words with --unit word) and words for French. A deletion and an insertion
of the same material in one correction are linked and count as one W edit (movement.py). Writes
data/edits/<set>.jsonl, with edits as [start, end, original, correction, op, category(, move)].

  python scripts/03_edits.py --set yaclc
  python scripts/03_edits.py --set yaclc --unit word     # writes data/edits_word/
  python scripts/03_edits.py --set yaclc_repeat
  python scripts/03_edits.py --set wif
"""
import argparse
import json
import sys
import time
import unicodedata
from collections import Counter
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, load_config, normalize, read_jsonl, tokenize, write_jsonl
from runs import load_items, load_responses

STANZA = {"zh": "tokenize,pos,lemma", "fr": "tokenize,mwt,pos,lemma"}
OBJECTIVES = ["minimal", "fluency"]
SET_OBJECTIVES = {"yaclc_repeat": ["minimal"]}


# ---------------------------------------------------------------- units
ILLEGIBLE = "[?]"                      # the placeholder for an illegible word (01_prepare)
ILLEGIBLE_TOKENS = ["[", "?", "]"]     # ... as Stanza tokenizes it


class _Unit:
    """A unit with the attributes jp-errant reads (text, lemma, part of speech)."""
    __slots__ = ("text", "lemma", "pos", "upos")

    def __init__(self, text, lemma, pos):
        self.text, self.lemma, self.pos, self.upos = text, lemma, pos, pos


class _Doc:
    """Units as a single 'sentence', shaped like a Stanza Document."""
    def __init__(self, units):
        sent = type("S", (), {})()
        sent.words = units
        self.sentences = [sent]


def char_doc(text):
    return _Doc([_Unit(c, c, "PUNCT" if unicodedata.category(c).startswith("P") else "X") for c in tokenize(text, "char")])


def word_doc(doc):
    """Stanza's words as units; the illegible-word placeholder [?] is one unit, a word."""
    ws, units, k = words(doc), [], 0
    while k < len(ws):
        if [w.text for w in ws[k:k + 3]] == ILLEGIBLE_TOKENS:
            units.append(_Unit(ILLEGIBLE, ILLEGIBLE, "X"))
            k += 3
        else:
            units.append(_Unit(ws[k].text, ws[k].lemma, ws[k].upos))
            k += 1
    return _Doc(units)


def words(doc):
    return [w for s in doc.sentences for w in s.words]


def op_of(o, c):
    """M, U, R or W for an edit from units o to units c."""
    if not o:
        return "M"
    if not c:
        return "U"
    lo, lc = [t.lower() for t in o], [t.lower() for t in c]
    return "W" if sorted(lo) == sorted(lc) and lo != lc else "R"


def make_parser(lang, unit):
    """Returns (parse_all, annotate): parse_all maps texts to documents; annotate gives the edits of one pair
    as [o_start, o_end, original units, correction units, op, category]."""
    from jp_errant.alignment import Alignment
    if unit == "char":
        def parse_all(texts):
            return {t: char_doc(t) for t in set(texts)}

        def annotate(src_doc, tgt_doc):
            src, tgt = [w.text for w in words(src_doc)], [w.text for w in words(tgt_doc)]
            steps = Alignment(src_doc, tgt_doc, lev=False).align_seq
            out = []
            for key, group in groupby(steps, lambda x: x[0][0] if x[0][0] in "MT" else "X"):
                if key == "M":
                    continue
                # transpositions are their own edits; other neighbouring changes form one edit
                runs = [[step] for step in group] if key == "T" else [list(group)]
                for run in runs:
                    o0, o1, c0, c1 = run[0][1], run[-1][2], run[0][3], run[-1][4]
                    out.append([o0, o1, src[o0:o1], tgt[c0:c1], op_of(src[o0:o1], tgt[c0:c1]), ""])
            return out
        return parse_all, annotate

    import stanza
    from jp_errant.annotator import Annotator
    from jp_errant.multi import classifier, merger
    nlp = stanza.Pipeline(lang, processors=STANZA[lang], use_gpu=False, download_method=None, logging_level="WARN")
    classifier.nlp = nlp
    ann = Annotator(lang, nlp, merger, classifier)

    def parse_all(texts, chunk=256):
        texts = sorted(set(texts))
        parsed = {}
        for k in range(0, len(texts), chunk):
            batch = texts[k:k + chunk]
            parsed.update(zip(batch, (word_doc(d) for d in nlp([stanza.Document([], text=t) for t in batch]))))
        return parsed

    def annotate(src_doc, tgt_doc):
        out = []
        for e in ann.annotate(src_doc, tgt_doc):
            if e.o_str == e.c_str:          # jp-errant "UNK": nothing actually changes
                continue
            o, c = [t.text for t in e.o_toks], [t.text for t in e.c_toks]
            out.append([e.o_start, e.o_end, o, c, op_of(o, c), e.type])
        return out
    return parse_all, annotate


def records(edits, src, sep):
    """Edits as stored: units joined into strings, and the movement link on both edits of a linked movement.
    Returns (records, links withheld)."""
    from movement import link_movements
    links, withheld = link_movements([(e[0], e[1], e[3]) for e in edits], src)
    out = []
    for k, (o0, o1, o, c, op, cat) in enumerate(edits):
        out.append([o0, o1, sep.join(o), sep.join(c), op, cat] + ([list(links[k])] if k in links else []))
    return out, withheld


def rebuilds(src, tgt, edits):
    out, pos = [], 0
    for s, e, _, c, *_ in sorted(edits, key=lambda x: (x[0], x[1])):
        out += src[pos:s] + list(c)
        pos = e
    return out + src[pos:] == tgt


# ---------------------------------------------------------------- pairs
def collect_pairs(cfg, set_name, items, allow_missing):
    version = cfg["prompts"]["version"]
    pairs = []
    objectives = SET_OBJECTIVES.get(set_name, OBJECTIVES)
    if set_name == "yaclc":                  # human references live with the main set only
        refs = {f"Y{r['sentence_id']}": r for r in read_jsonl(DATA / "yaclc" / "valid.jsonl")}
        for it in items:
            for obj in OBJECTIVES:
                for ref in refs[it["item_id"]][obj]:
                    pairs.append((it, "human", obj, ref["text"], ref["count"]))
    missing = []
    for key, m in cfg["panel"].items():
        for obj in objectives:
            resp = load_responses(set_name, key, obj, m, version)
            n_ok = 0
            for it in items:
                r = resp.get(it["item_id"])
                if r and r.get("correction"):
                    pairs.append((it, key, obj, r["correction"], 1)); n_ok += 1
            if n_ok < len(items):
                missing.append(f"{key}/{obj}: {len(items) - n_ok} of {len(items)} without an answer")
    if missing:
        print("Items without a model answer (generation failures or not yet collected):\n  " + "\n  ".join(missing))
        if not allow_missing and any(int(x.split(": ")[1].split()[0]) > 5 for x in missing):
            sys.exit("More than 5 answers missing for a model; collect all results first (or pass --allow-missing).")
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=["yaclc", "wif", "yaclc_repeat"])
    ap.add_argument("--unit", choices=["char", "word"], help="Chinese only: characters (default) or Stanza words")
    ap.add_argument("--test", type=int, metavar="N", help="process N items only (YACLC: dev items), print examples, write nothing")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out", help="folder for the edit records (default data/edits, or data/edits_word with --unit word)")
    args = ap.parse_args()
    cfg = load_config()

    items = load_items(args.set)
    if args.test:
        dev = [it for it in items if it.get("split") == "dev"]
        # YACLC: the first N dev items; WIF (no dev split): N texts spread across the grades
        items = dev[:args.test] if dev else items[::max(1, len(items) // args.test)][:args.test]
    lang = items[0]["lang"]
    if args.unit and lang != "zh":
        sys.exit("--unit is for Chinese only; French always uses words")
    unit = args.unit or ("char" if lang == "zh" else "word")
    sep = "" if unit == "char" else " "
    pairs = collect_pairs(cfg, args.set, items, args.allow_missing or bool(args.test))

    t0 = time.time()
    parse_all, annotate = make_parser(lang, unit)
    t1 = time.time()
    parsed = parse_all([normalize(it["source"]) for it in items] + [normalize(p[3]) for p in pairs])
    t2 = time.time()

    rows, failed, ops, logical, withheld = [], 0, Counter(), Counter(), Counter()
    for it, origin, obj, target, count in pairs:
        src_doc, tgt_doc = parsed[normalize(it["source"])], parsed[normalize(target)]
        src, tgt = [w.text for w in words(src_doc)], [w.text for w in words(tgt_doc)]
        ed = annotate(src_doc, tgt_doc)
        failed += not rebuilds(src, tgt, ed)
        recs, w = records(ed, src, sep)
        withheld.update(w)
        ops.update(e[4] for e in recs)
        logical.update("W" if len(e) > 6 else e[4] for e in recs if not (len(e) > 6 and e[4] == "M"))
        rows.append({"item_id": it["item_id"], "lang": lang, "unit": unit, "split": it.get("split"), "origin": origin,
                     "objective": obj, "target": target, "count": count, "edits": recs})
    t3 = time.time()

    stats = {"items": len(items), "pairs": len(pairs), "unit": unit, "operations": dict(ops),
             "operations_with_linked_movements_as_W": dict(logical), "linked_movements": logical["W"] - ops["W"],
             "links_withheld": dict(withheld), "rebuild_failures": failed}
    print(f"{len(items)} items, {len(pairs)} source-target pairs, {len(parsed)} distinct texts parsed ({unit} units)")
    print(f"time: load {t1 - t0:.0f}s, parse {t2 - t1:.0f}s, edits {t3 - t2:.0f}s")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("items", "pairs", "unit")}, ensure_ascii=False))

    if args.test:
        full = len(load_items(args.set))
        print(f"estimated full run ({full} items): about {(t3 - t1) * full / len(items) / 60:.0f} min\n")
        for it in items[:4]:
            print("=" * 70, "\nSOURCE:", it["source"])
            mine = [x for x in rows if x["item_id"] == it["item_id"]]
            for r in [x for x in mine if x["origin"] == "human"][:1] + \
                     [x for x in mine if x["origin"] != "human" and x["objective"] == "minimal"][:3]:
                print(f"\n  [{r['origin']}/{r['objective']}] {r['target']}")
                for e in r["edits"]:
                    print(f"     {e[4]}  {e[2] or '∅'} -> {e[3] or '∅'}" + (f"   ({e[5]})" if e[5] else "")
                          + (f"   [linked movement {e[6][0]}:{e[6][1]} -> {e[6][2]}]" if len(e) > 6 else ""))
        return

    out = Path(args.out) if args.out else DATA / ("edits_word" if unit == "word" and lang == "zh" else "edits")
    write_jsonl(out / f"{args.set}.jsonl", rows)
    write_jsonl(out / f"{args.set}.sources.jsonl",
                [{"item_id": it["item_id"], "tokens": [w.text for w in words(parsed[normalize(it["source"])])]} for it in items])
    (out / f"{args.set}.stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf8")
    print(f"wrote {out}/{args.set}.jsonl, {args.set}.sources.jsonl and {args.set}.stats.json")


if __name__ == "__main__":
    main()
