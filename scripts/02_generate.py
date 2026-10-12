"""Generate corrections with live requests.

Each response is saved in data/raw/<set>/<model>__<objective>.jsonl as soon as it arrives, so the script can
be stopped and rerun. Items with a saved response are skipped; add --retry-errors to retry API errors.

  python scripts/02_generate.py --set yaclc --models qwen,deepseek
  python scripts/02_generate.py --set wif --models qwen,deepseek
  python scripts/02_generate.py --set yaclc_repeat --objectives minimal
"""
import argparse
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config
from llm import call_model, parse_correction, render_prompt
from runs import SETS, append_record, base_record, load_items, pending, raw_path, select_models


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--models", default="panel", help="panel, or comma-separated model keys")
    ap.add_argument("--objectives", default="minimal,fluency")
    ap.add_argument("--retry-errors", action="store_true", help="re-request items whose last attempt was an API error")
    args = ap.parse_args()

    cfg = load_config()
    gen = cfg["generation"]
    version = cfg["prompts"]["version"]
    items = load_items(args.set)
    models = select_models(cfg, args.models)
    objectives = [o.strip() for o in args.objectives.split(",")]

    batchable = [k for k, m in models.items() if m["provider"] in gen.get("batch_providers", [])]
    if batchable and not args.retry_errors:
        ans = input(f"{', '.join(batchable)} can run as a batch at half price (scripts/02_batch.py). "
                    "Send live requests anyway? [y/N] ")
        if ans.strip().lower() != "y":
            sys.exit("Stopped. Use scripts/02_batch.py for these models, or pass only the live models with --models.")

    tasks = [(key, m, obj, it) for key, m in models.items()
             for it, obj in pending(args.set, items, key, m, version, objectives, args.retry_errors)]
    print(f"Set {args.set}: {len(items)} items × {len(models)} models × {len(objectives)} objectives; "
          f"{len(tasks)} requests to send (the rest are cached).")
    if not tasks:
        return

    sems = defaultdict(lambda: threading.Semaphore(gen["workers_per_model"]))
    lock = threading.Lock()

    def run(task):
        key, m, obj, it = task
        prompt, sha = render_prompt(it["lang"], obj, version, it["source"])
        rec = base_record(args.set, it, obj, key, m, version, sha, mode="live")
        with sems[key]:
            try:
                r = call_model(m, prompt, cfg)
                corr, perr, n_ans = parse_correction(r["text"])
                rec.update({"raw_text": r["text"], "correction": corr, "parse_error": perr, "n_answers": n_ans, "api_error": None,
                            "usage": r["usage"], "latency_s": r["latency_s"],
                            "finish_reason": r["finish_reason"], "response_model": r["response_model"]})
            except Exception as exc:  # noqa: BLE001
                rec.update({"raw_text": None, "correction": None, "parse_error": None,
                            "api_error": f"{type(exc).__name__}: {str(exc)[:500]}"})
        with lock:
            append_record(raw_path(args.set, key, obj), rec)
        return key, obj, rec

    status = Counter()
    start = time.time()
    with ThreadPoolExecutor(max_workers=gen["workers_per_model"] * len(models)) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), unit="req"):
            key, obj, rec = fut.result()
            state = "api_error" if rec["api_error"] else ("parse_fail" if rec["parse_error"] else "ok")
            status[(key, obj, state)] += 1

    print(f"\nDone in {time.time() - start:.0f}s. New responses by model and objective:")
    for key in models:
        for obj in objectives:
            c = {s: status[(key, obj, s)] for s in ("ok", "parse_fail", "api_error")}
            print(f"  {key:<15} {obj:<8} ok {c['ok']:>4}   parse failures {c['parse_fail']:>3}   API errors {c['api_error']:>3}")
    if any(s == "api_error" for (_, _, s) in status):
        print("Some requests failed (see 'api_error' in the files). Rerun with --retry-errors after fixing the cause.")


if __name__ == "__main__":
    main()
