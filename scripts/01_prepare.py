"""Prepare the corpora for all later stages. No API calls.

Reads YACLC and, if present, WIF (paths in config.yaml) and writes data/yaclc/ (sentences, annotator
references, M2), data/wif/ (cleaned texts) and data/items/ (model inputs). YACLC is split by essay into
100 development sentences, which are not reported, and 900 reported sentences.

  python scripts/01_prepare.py
"""
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA, ROOT, apply_edits, extract_edits, load_config, m2_block,
                    read_jsonl, tokenize, write_jsonl)

ILLEGIBLE = "[?]"
MARKUP = "\ufeff"   # YACLC: a few corrections hold the annotation tool's edit codes, delimited by U+FEFF


# ---------------------------------------------------------------- YACLC
def prepare_yaclc(cfg):
    raw = read_jsonl(ROOT / cfg["data"]["yaclc_valid"])
    by_article = defaultdict(list)
    for r in raw:
        by_article[r["article_id"]].append(r["sentence_id"])
    articles = sorted(by_article)
    random.Random(cfg["seed"]).shuffle(articles)
    dev, n = set(), 0
    for a in articles:
        if n >= cfg["split"]["yaclc_dev_size"]:
            break
        dev.add(a); n += len(by_article[a])

    rows, failures, markup = [], 0, Counter()
    for r in raw:
        refs = {1: Counter(), 0: Counter()}
        dropped = {"minimal": 0, "fluency": 0}
        for a in r["sentence_annos"]:
            if MARKUP in a["correction"]:   # annotation-tool markup instead of a corrected text: unusable
                dropped["minimal" if a["is_grammatical"] else "fluency"] += a["annotator_count"]
                continue
            refs[a["is_grammatical"]][a["correction"]] += a["annotator_count"]
        as_list = lambda c: [{"text": t, "count": k} for t, k in sorted(c.items(), key=lambda x: (-x[1], x[0]))]
        row = {"sentence_id": r["sentence_id"], "article_id": r["article_id"],
               "split": "dev" if r["article_id"] in dev else "eval",
               "total_annotators": r["total_annotators"], "source": r["sentence_text"],
               "minimal": as_list(refs[1]), "fluency": as_list(refs[0]), "markup_dropped": dropped}
        if any(dropped.values()):
            markup["sentences"] += 1
            markup.update(dropped)
        src = tokenize(row["source"], "char")
        for ref in row["minimal"]:
            tgt = tokenize(ref["text"], "char")
            edits = extract_edits(src, tgt)
            failures += apply_edits(src, edits) != tgt
        rows.append(row)
    write_jsonl(DATA / "yaclc" / "valid.jsonl", rows)

    for part in ["all", "dev", "eval"]:
        blocks = []
        for r in rows:
            if part in ("all", r["split"]):
                src = tokenize(r["source"], "char")
                blocks.append(m2_block(src, [extract_edits(src, tokenize(m["text"], "char")) for m in r["minimal"]]))
        (DATA / "yaclc" / f"valid.{part}.minimal.m2").write_text("\n\n".join(blocks) + "\n", encoding="utf8")

    items = [{"item_id": f"Y{r['sentence_id']}", "lang": "zh", "split": r["split"], "source": r["source"]} for r in rows]
    write_jsonl(DATA / "items" / "yaclc.jsonl", items)
    n_dev = sum(r["split"] == "dev" for r in rows)
    print(f"YACLC: {len(rows)} sentences; dev {n_dev} ({len(dev)} articles), eval {len(rows) - n_dev}; "
          f"reference rebuild failures: {failures}")
    print(f"  corrections dropped as annotation markup (U+FEFF-delimited edit codes, not corrected text): "
          f"minimal {markup['minimal']}, fluency {markup['fluency']}, in {markup['sentences']} sentences")
    return items


# ---------------------------------------------------------------- WIF
def read_background(cfg):
    wb = openpyxl.load_workbook(ROOT / cfg["data"]["wif_background"], read_only=True)
    keys = ["pupil", "collected", "l1", "l2a", "l2b", "french_years", "other_french",
            "time_in_french_country", "dog_story", "words_total"]
    info = {}
    for ws, grade in zip(wb.worksheets, [6, 7, 8, 9]):
        for values in list(ws.iter_rows(values_only=True))[1:]:
            if values[0]:
                rec = dict(zip(keys, values))
                rec["collected"] = str(rec["collected"])[:10] if rec["collected"] else None
                info[(grade, rec["pupil"])] = rec
    return info


def clean_wif_text(raw):
    marks = []
    def drop(m):
        marks.append({"mark": m.group(0), "offset": m.start(), "action": "removed"}); return ""
    def keep(m):
        marks.append({"mark": m.group(0), "offset": m.start(), "action": "placeholder"}); return ILLEGIBLE
    text = re.sub(r"\[oläsligt\]", keep, raw)
    text = re.sub(r"\[(?:S|L\s*)\]", drop, text)
    unknown = re.findall(r"\[[^\]]*\]", text.replace(ILLEGIBLE, ""))
    lines = [re.sub(r"[ \t ]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln), marks, unknown


def prepare_wif(cfg):
    info = read_background(cfg)
    rows = []
    for path in sorted((ROOT / cfg["data"]["wif_txt_dir"]).glob("ak*/*.txt")):
        header, _, body = path.read_text(encoding="utf-8-sig").partition("\n")
        m = re.fullmatch(r"\[Grade (\d) (P\d+)\]\s*", header)
        assert m, f"unexpected header in {path}"
        grade, pupil = int(m.group(1)), m.group(2)
        clean, marks, unknown = clean_wif_text(body)
        assert not unknown, f"unknown transcriber marks in {path}: {unknown}"
        bg = info[(grade, pupil)]
        rows.append({"text_id": f"G{grade}_{pupil}", "grade": grade, "pupil": pupil,
                     "background": {k: v for k, v in bg.items() if k != "pupil"},
                     "raw": body.strip(), "clean": clean, "marks": marks,
                     "n_words": len(tokenize(clean, "word"))})
    rows.sort(key=lambda r: (r["grade"], int(r["pupil"][1:])))
    write_jsonl(DATA / "wif" / "wif.jsonl", rows)
    items = [{"item_id": r["text_id"], "lang": "fr", "grade": r["grade"], "source": r["clean"]} for r in rows]
    write_jsonl(DATA / "items" / "wif.jsonl", items)
    print(f"WIF: {len(rows)} texts {dict(sorted(Counter(r['grade'] for r in rows).items()))}; "
          f"{sum(r['n_words'] for r in rows)} word tokens; transcriber marks handled: "
          f"{sum(len(r['marks']) for r in rows)}")
    return items


def select_repeat(cfg, yaclc_items):
    """Reported sentences for the run-to-run check: the panel generates them a second time."""
    pool = [it for it in yaclc_items if it["split"] == "eval"]
    n = cfg["repeat"]["yaclc_sentences"]
    chosen = sorted(random.Random(cfg["seed"]).sample(range(len(pool)), n))
    write_jsonl(DATA / "items" / "yaclc_repeat.jsonl", [pool[k] for k in chosen])
    print(f"Repeat check: {n} of {len(pool)} reported YACLC sentences")


if __name__ == "__main__":
    cfg = load_config()
    y = prepare_yaclc(cfg)
    if (ROOT / cfg["data"]["wif_txt_dir"]).exists():
        prepare_wif(cfg)
    else:
        print("WIF not found; skipped (see README).")
    select_repeat(cfg, y)
