"""Shared by the generation scripts: item sets, model selection and the response files.
"""
import json
import sys
from datetime import datetime, timezone

from common import DATA, read_jsonl

SETS = {
    "yaclc": ("yaclc.jsonl", None),          # all 1,000 (dev + eval); results use eval only
    "yaclc_dev": ("yaclc.jsonl", "dev"),
    "yaclc_eval": ("yaclc.jsonl", "eval"),
    "wif": ("wif.jsonl", None),
    "yaclc_repeat": ("yaclc_repeat.jsonl", None),   # 300 eval sentences, generated a second time (minimal only)
}


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_items(name):
    fname, split = SETS[name]
    items = read_jsonl(DATA / "items" / fname)
    if not items:
        sys.exit(f"No items in data/items/{fname}; run scripts/01_prepare.py first.")
    return [it for it in items if split is None or it.get("split") == split]


def select_models(cfg, spec):
    pool = cfg["panel"]
    if spec == "panel":
        return dict(pool)
    keys = [k.strip() for k in spec.split(",")]
    unknown = [k for k in keys if k not in pool]
    if unknown:
        sys.exit(f"Unknown model keys: {unknown}. Known: {sorted(pool)}")
    return {k: pool[k] for k in keys}


def raw_path(set_name, model_key, objective):
    return DATA / "raw" / set_name / f"{model_key}__{objective}.jsonl"


def last_records(path):
    return {r["item_id"]: r for r in read_jsonl(path)}


def is_current(rec, model_cfg, version):
    """A cached response counts only if it came from the current model, parameters and prompt version."""
    return (rec.get("model") == model_cfg["model"] and rec.get("params") == model_cfg.get("params")
            and rec.get("prompt_version") == version)


def pending(set_name, items, model_key, model_cfg, version, objectives, retry_errors, exclude=()):
    """(item, objective) pairs that still need a request: no current cached response, or (with
    retry_errors) the last attempt was an API error. Custom IDs in `exclude` are skipped.
    Responses made with other parameters or prompt versions are ignored."""
    todo = []
    for obj in objectives:
        last = {}
        for r in read_jsonl(raw_path(set_name, model_key, obj)):
            if is_current(r, model_cfg, version):
                last[r["item_id"]] = r
        for it in items:
            prev = last.get(it["item_id"])
            if (prev is None or (retry_errors and prev.get("api_error"))) and custom_id(it, obj) not in exclude:
                todo.append((it, obj))
    return todo


def load_responses(set_name, model_key, objective, model_cfg, version):
    """Last current response per item, with the correction re-parsed from the raw text by the
    current parser (so parser fixes never need new requests)."""
    from llm import parse_answer
    out = {}
    for r in read_jsonl(raw_path(set_name, model_key, objective)):
        if not is_current(r, model_cfg, version):
            continue
        if not r.get("api_error"):
            a = parse_answer(r.get("raw_text"))
            r.update({"correction": a["correction"], "parse_error": a["error"],
                      "n_answers": a["n_answers"], "parse_method": a["method"]})
        out[r["item_id"]] = r
    return out


def custom_id(item, objective):
    return f"{item['item_id']}__{objective}"


def base_record(set_name, item, objective, model_key, model_cfg, version, sha, mode):
    return {"item_id": item["item_id"], "set": set_name, "lang": item["lang"], "objective": objective,
            "model_key": model_key, "provider": model_cfg["provider"], "model": model_cfg["model"],
            "params": model_cfg.get("params"), "prompt_version": version, "prompt_sha1": sha,
            "mode": mode, "time_utc": now_utc()}


def append_record(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
