"""Worked example: one WIF passage, its edit records and a generated explanation.

Settings are in config.yaml (worked_example). The explanation takes one API call; the reply is saved in
data/raw/explain/.

  python scripts/07_worked_example.py --dry-run    # no API call
  python scripts/07_worked_example.py
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import DATA, ROOT, edits_path, load_config, read_jsonl, use_edits


def detok(tokens):
    text = " ".join(tokens).replace("[ ? ]", "[?]")
    text = re.sub(r"(\w)' ", r"\1'", text)          # elision: n' a -> n'a
    return re.sub(r" ([,.])", r"\1", text)           # no space before , and . (French keeps one before ? ! : ;)


def show(s):
    return s.replace("[ ? ]", "[?]") if s else "∅"


def passage_edits(row, start, end, text_id):
    """The record's edits inside [start, end), with offsets relative to the passage."""
    inside, crossing = [], []
    for s, e, o, c, op, *rest in row["edits"]:
        if start <= s and e <= end and not (s == e == end):
            if rest[1:]:
                raise SystemExit(f"{text_id}: {row['origin']} moves words into or out of the passage (a linked movement); "
                                 "choose other tokens")
            inside.append((s - start, e - start, o, c, op))
        elif s < end and e > start:
            crossing.append((s, e, o, c))
    if crossing:
        raise SystemExit(f"{text_id}: edits by {row['origin']} cross the passage boundary {crossing}; choose other tokens")
    return inside


def apply(tokens, edits):
    out, pos = [], 0
    for s, e, o, c, op in sorted(edits, key=lambda x: (x[0], x[1])):
        out += tokens[pos:s] + (c.split(" ") if c else [])
        pos = e
    return out + tokens[pos:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no API call: layers 1-2 and the filled prompt")
    ap.add_argument("--refresh", action="store_true", help="ask the model again even if a reply is cached")
    ap.add_argument("--edits", help="folder of edit records (default data/edits)")
    ap.add_argument("--out", default="results/worked_example")
    args = ap.parse_args()
    use_edits(args.edits)
    cfg = load_config()
    wc = cfg["worked_example"]
    models = list(cfg["panel"])
    most = len(models) // 2 + 1
    text_id, (start, end) = wc["text_id"], wc["tokens"]
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    tokens = {r["item_id"]: r["tokens"] for r in read_jsonl(edits_path("wif.sources.jsonl"))}[text_id][start:end]
    info = {r["text_id"]: r for r in read_jsonl(DATA / "wif" / "wif.jsonl")}[text_id]
    rows = {(r["origin"], r["objective"]): r for r in read_jsonl(edits_path("wif.jsonl")) if r["item_id"] == text_id}
    edits = {(m, obj): passage_edits(rows[(m, obj)], start, end, text_id)
             for m in models for obj in ("minimal", "fluency") if (m, obj) in rows}

    # ---- layer 1: corpus
    corrections = {obj: {m: detok(apply(tokens, edits[(m, obj)])) for m in models if (m, obj) in edits}
                   for obj in ("minimal", "fluency")}
    support = Counter((s, e, o, c) for m in models for s, e, o, c, op in edits.get((m, "minimal"), []))
    by = {k: [m for m in models if any((s, e, o, c) == k for s, e, o, c, op in edits.get((m, "minimal"), []))] for k in support}
    agreed = sorted(k for k, n in support.items() if n >= most)
    spans = Counter((s, e) for m in models for s, e, o, c, op in edits.get((m, "minimal"), []))
    contested = sorted(sp for sp, n in spans.items() if n >= most and not any(k[:2] == sp for k in agreed))

    def where(s, e):
        if s < e:
            return " ".join(tokens[s:e])
        return f"(nothing; inserted before \"{tokens[s]}\")" if s < len(tokens) else "(nothing; inserted at the end)"

    # ---- layer 2: M2 records
    m2 = ["S " + " ".join(tokens)]
    for a, m in enumerate(models):
        ed = edits.get((m, "minimal"), [])
        if not ed:
            m2.append(f"A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||{a}")
        for s, e, o, c, op in sorted(ed):
            m2.append(f"A {s} {e}|||{op}|||{c or '-NONE-'}|||REQUIRED|||-NONE-|||{a}")

    # ---- layer 3: feedback
    bg = info["background"]
    student = (f"in grade {info['grade']} in Sweden (about {info['grade'] + 6} years old); first language {bg['l1']}, "
               f"second language {re.sub(r' *[(].*', '', bg['l2a'] or 'English')}; French is a third language, "
               f"studied for about {bg['french_years']} years.")

    def change(s, e, o, c):
        if not o:
            return f'add "{show(c)}" ' + (f'before "{tokens[s]}"' if s < len(tokens) else "at the end")
        if not c:
            return f'remove "{show(o)}"'
        return f'"{show(o)}" -> "{show(c)}"'

    def option(c, n):
        return (f'"{show(c)}"' if c else "removed") + f" ({n} of {len(models)})"
    letters = "ABCDEFGHIJ"
    slots = {
        "{student}": student,
        "{source}": detok(tokens),
        "{candidates}": "\n".join(f"System {letters[k]}: {corrections['minimal'][m]}" for k, m in enumerate(models)
                                  if m in corrections["minimal"]),
        "{agreed}": "\n".join(f"- {change(s, e, o, c)} ({support[(s, e, o, c)]} of {len(models)} systems)"
                              for s, e, o, c in agreed) or "(none)",
        "{contested}": "\n".join(f"- {where(*sp)}: " + "; ".join(option(c, n) for (s, e, o, c), n in support.most_common()
                                                                if (s, e) == sp)
                                 for sp in contested) or "(none)",
        "{rewrites}": "\n".join(f"- {t} ({n} of {len(models)} systems)"
                                for t, n in Counter(corrections["fluency"].values()).most_common()),
        "{language}": wc["feedback_language"],
    }
    template = (ROOT / "prompts" / f"{wc['prompt']}.txt").read_text(encoding="utf8")
    prompt = template
    for k, v in slots.items():
        prompt = prompt.replace(k, v)

    explanation, record = None, None
    cache = DATA / "raw" / "explain" / f"{text_id}_{start}-{end}__{wc['explainer']}__{wc['prompt']}.json"
    if not args.dry_run:
        model_cfg = cfg["panel"][wc["explainer"]]
        if cache.exists() and not args.refresh:
            record = json.loads(cache.read_text(encoding="utf8"))
            if record["prompt"] != prompt or record["params"] != model_cfg.get("params"):
                raise SystemExit(f"{cache} was made with another prompt or settings; rerun with --refresh")
        else:
            from llm import call_model
            reply = call_model(model_cfg, prompt, cfg)
            record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model_cfg["model"],
                      "params": model_cfg.get("params"), "prompt_name": wc["prompt"],
                      "prompt_sha": hashlib.sha1(template.encode("utf8")).hexdigest()[:12], "prompt": prompt, **reply}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
        text = record["text"]
        try:
            explanation = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]
        except ValueError:
            explanation = None

    # ---- outputs
    R = {"text_id": text_id, "tokens": [start, end], "source": detok(tokens), "student": student,
         "corrections": corrections,
         "minimal_edits": [{"start": s, "end": e, "original": o, "correction": c, "support": n, "models": by[(s, e, o, c)],
                            "status": "agreed" if n >= most else ("contested spot" if (s, e) in contested else "minority")}
                           for (s, e, o, c), n in sorted(support.items())],
         "contested_spots": [list(sp) for sp in contested], "m2_minimal": m2,
         "prompt": prompt, "explanation": explanation, "explanation_raw": record["text"] if record else None,
         "explainer": wc["explainer"]}
    (out / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1) + "\n", encoding="utf8")

    L = [f"# Worked example: {text_id}, words {start}-{end - 1}", "", f"Source: **{detok(tokens)}**", "",
         "## Layer 1: corpus targets", "", "| Model | Minimal | Fluency |", "|---|---|---|"]
    L += [f"| {m} | {corrections['minimal'].get(m, '-')} | {corrections['fluency'].get(m, '-')} |" for m in models]
    L += ["", "Minimal edits and their support:", "", "| Words | Original | Correction | Models | Status |", "|---|---|---|---|---|"]
    L += [f"| {x['start']}-{x['end']} | {show(x['original'])} | {show(x['correction'])} | {x['support']} ({', '.join(x['models'])}) | {x['status']} |"
          for x in R["minimal_edits"]]
    L += ["", "## Layer 2: edit records (M2; annotators " + ", ".join(f"{a} = {m}" for a, m in enumerate(models)) + ")",
          "", "```", *m2, "```", "", "## Layer 3: feedback", ""]
    if args.dry_run:
        L += ["Not generated (--dry-run). The prompt that would be sent:", "", "```", prompt, "```"]
    elif explanation:
        L += [f"Generated by {wc['explainer']} ({record['model']}), prompt {wc['prompt']}, {record['time']}.", ""]
        L += [f"- **{x.get('change', '')}**: {x.get('explanation', '')}" for x in explanation.get("agreed", [])]
        L += [f"- **Open question, {x.get('words', '')}**: {x.get('explanation', '')}" for x in explanation.get("open_questions", [])]
        if explanation.get("optional"):
            L.append(f"- **Optional**: {explanation['optional']}")
    else:
        L += ["The reply could not be read as JSON; raw reply:", "", "```", record["text"], "```"]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/: summary.md, results.json"
          + ("" if args.dry_run else f"; reply cached in {cache.relative_to(ROOT)}"))


if __name__ == "__main__":
    main()
