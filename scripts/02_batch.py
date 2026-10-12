"""Generate corrections through the batch APIs of OpenAI, Anthropic and Mistral (half the price).

Requests are the same as in 02_generate.py, and results are saved in the same files.

  python scripts/02_batch.py submit  --set yaclc
  python scripts/02_batch.py status  --set yaclc
  python scripts/02_batch.py collect --set yaclc --wait
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, load_config, read_jsonl, write_jsonl
from llm import anthropic_thinking, batch_body, get_client, parse_correction, render_prompt
from runs import (SETS, append_record, base_record, custom_id, is_current, load_items, now_utc, pending,
                  raw_path, select_models)

DONE = {"openai": {"completed", "failed", "expired", "cancelled"},
        "anthropic": {"ended"},
        "mistral": {"SUCCESS", "FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}}


# ---------------------------------------------------------------- Mistral REST helpers
def mistral(cfg, method, path, **kw):
    pcfg = cfg["providers"]["mistral"]
    headers = {"Authorization": f"Bearer {os.environ[pcfg['key_env']]}"}
    r = httpx.request(method, pcfg["base_url"].rstrip("/") + path, headers=headers, timeout=300, **kw)
    r.raise_for_status()
    return r


# ---------------------------------------------------------------- submit
def build_requests(set_name, model_cfg, todo, version):
    reqs, shas = [], set()
    for it, obj in todo:
        prompt, sha = render_prompt(it["lang"], obj, version, it["source"])
        shas.add((obj, it["lang"], sha))
        reqs.append((custom_id(it, obj), [{"role": "user", "content": prompt}]))
    return reqs, sorted(shas)


def submit_job(cfg, set_name, key, m, reqs, out_dir):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    req_file = out_dir / f"{key}_{stamp}.requests.jsonl"
    provider = m["provider"]
    if provider == "openai":
        lines = [{"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                  "body": batch_body(m, msgs)} for cid, msgs in reqs]
        write_jsonl(req_file, lines)
        client = get_client("openai", cfg["providers"], 300)
        with open(req_file, "rb") as f:
            up = client.files.create(file=f, purpose="batch")
        job = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h",
                                    metadata={"project": "future_gec", "set": set_name, "model_key": key})
        return job.id, req_file
    if provider == "anthropic":
        lines = [{"custom_id": cid, "params": batch_body(m, msgs)} for cid, msgs in reqs]
        write_jsonl(req_file, lines)
        client = get_client("anthropic", cfg["providers"], 300)
        job = client.messages.batches.create(requests=lines)
        return job.id, req_file
    if provider == "mistral":
        lines = [{"custom_id": cid, "body": {k: v for k, v in batch_body(m, msgs).items() if k != "model"}}
                 for cid, msgs in reqs]
        write_jsonl(req_file, lines)
        with open(req_file, "rb") as f:
            up = mistral(cfg, "POST", "/files", files={"file": (req_file.name, f)}, data={"purpose": "batch"}).json()
        job = mistral(cfg, "POST", "/batch/jobs", json={
            "input_files": [up["id"]], "model": m["model"], "endpoint": "/v1/chat/completions",
            "metadata": {"project": "future_gec", "set": set_name, "model_key": key}}).json()
        return job["id"], req_file
    raise ValueError(f"no batch support implemented for provider {provider}")


def cmd_submit(cfg, args):
    version = cfg["prompts"]["version"]
    batch_providers = cfg["generation"].get("batch_providers", [])
    items = load_items(args.set)
    objectives = [o.strip() for o in args.objectives.split(",")]
    out_dir = DATA / "batches" / args.set
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_file = out_dir / "jobs.jsonl"
    jobs = read_jsonl(jobs_file)
    for key, m in select_models(cfg, args.models).items():
        if m["provider"] not in batch_providers:
            print(f"{key}: provider {m['provider']} is not in batch_providers; run it with 02_generate.py")
            continue
        open_ids = {cid for j in jobs if j["model_key"] == key and j["state"] == "submitted"
                    and j["model"] == m["model"] and j["params"] == m.get("params") and j["prompt_version"] == version
                    for cid in j["custom_ids"]}
        todo = pending(args.set, items, key, m, version, objectives, args.retry_errors, exclude=open_ids)
        if not todo:
            print(f"{key}: nothing to submit (all cached or already in an open batch)")
            continue
        reqs, shas = build_requests(args.set, m, todo, version)
        job_id, req_file = submit_job(cfg, args.set, key, m, reqs, out_dir)
        job = {"job_id": job_id, "provider": m["provider"], "model_key": key, "model": m["model"],
               "params": m.get("params"), "prompt_version": version, "prompt_sha1": shas,
               "objectives": objectives, "n": len(reqs), "custom_ids": [cid for cid, _ in reqs],
               "request_file": req_file.name, "submitted_utc": now_utc(), "state": "submitted"}
        jobs.append(job)
        write_jsonl(jobs_file, jobs)
        print(f"{key}: submitted {len(reqs)} requests as batch {job_id}")


# ---------------------------------------------------------------- status
def job_status(cfg, job):
    p = job["provider"]
    if p == "openai":
        b = get_client("openai", cfg["providers"], 300).batches.retrieve(job["job_id"])
        rc = b.request_counts
        return b.status, f"{rc.completed}/{rc.total} done, {rc.failed} failed" if rc else "", b
    if p == "anthropic":
        b = get_client("anthropic", cfg["providers"], 300).messages.batches.retrieve(job["job_id"])
        rc = b.request_counts
        return b.processing_status, (f"{rc.succeeded} succeeded, {rc.errored} errored, {rc.processing} processing, "
                                     f"{rc.expired} expired, {rc.canceled} canceled"), b
    if p == "mistral":
        b = mistral(cfg, "GET", f"/batch/jobs/{job['job_id']}").json()
        return b["status"], (f"{b.get('succeeded_requests')}/{b.get('total_requests')} succeeded, "
                             f"{b.get('failed_requests')} failed"), b
    raise ValueError(p)


def cmd_status(cfg, args):
    jobs = read_jsonl(DATA / "batches" / args.set / "jobs.jsonl")
    if not jobs:
        print("No batches for this set.")
    for job in jobs:
        if job["state"] in ("collected", "cancelled"):
            print(f"{job['model_key']:<15} {job['job_id']}  {job['state']} ({job['n']} requests)")
            continue
        status, detail, _ = job_status(cfg, job)
        print(f"{job['model_key']:<15} {job['job_id']}  {status}  {detail}")


# ---------------------------------------------------------------- collect
def from_chat_body(body):
    """Text, usage etc. from an OpenAI-style chat completion body (OpenAI and Mistral)."""
    choice = body["choices"][0]
    content = choice["message"].get("content") or ""
    if isinstance(content, list):  # some reasoning models return content chunks
        content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
    u = body.get("usage") or {}
    usage = {"input": u.get("prompt_tokens"), "output": u.get("completion_tokens")}
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if rt is not None:
        usage["reasoning"] = rt
    return content, usage, choice.get("finish_reason"), body.get("model")


def fetch_results(cfg, job, b):
    """Yield (custom_id, text, usage, finish_reason, reported_model, error)."""
    p = job["provider"]
    if p == "anthropic":
        for r in get_client("anthropic", cfg["providers"], 300).messages.batches.results(job["job_id"]):
            if r.result.type == "succeeded":
                msg = r.result.message
                text = "".join(x.text for x in msg.content if getattr(x, "type", "") == "text")
                usage = {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens,
                         **anthropic_thinking(msg.content)}
                yield r.custom_id, text, usage, msg.stop_reason, msg.model, None
            else:
                err = getattr(r.result, "error", None)
                yield r.custom_id, None, None, None, None, f"batch {r.result.type}: {err}"
        return
    if p == "openai":
        client = get_client("openai", cfg["providers"], 300)
        files = [b.output_file_id, b.error_file_id]
        lines = [json.loads(x) for fid in files if fid for x in client.files.content(fid).text.splitlines() if x.strip()]
    else:  # mistral
        files = [b.get("output_file"), b.get("error_file")]
        lines = [json.loads(x) for fid in files if fid
                 for x in mistral(cfg, "GET", f"/files/{fid}/content").text.splitlines() if x.strip()]
    for line in lines:
        resp, err = line.get("response") or {}, line.get("error")
        body = resp.get("body")
        if body and resp.get("status_code", 200) == 200 and not err:
            yield (line["custom_id"], *from_chat_body(body), None)
        else:
            yield line["custom_id"], None, None, None, None, f"batch error: {err or resp}"[:500]


def cmd_collect(cfg, args):
    jobs_file = DATA / "batches" / args.set / "jobs.jsonl"
    jobs = read_jsonl(jobs_file)
    items = {it["item_id"]: it for it in load_items(args.set)}
    while True:
        waiting = 0
        for job in jobs:
            if job["state"] != "submitted":
                continue
            status, detail, b = job_status(cfg, job)
            if status not in DONE[job["provider"]]:
                waiting += 1
                print(f"{job['model_key']:<15} {job['job_id']}  {status}  {detail}")
                continue
            # label results with the settings the batch was submitted with, not the current config
            m = {"provider": job["provider"], "model": job["model"], "params": job["params"]}
            sha = {(o, lang): s for o, lang, s in job["prompt_sha1"]}
            have = set()   # (item, objective) already answered with these settings: never overwrite
            for obj in job["objectives"]:
                for r in read_jsonl(raw_path(args.set, job["model_key"], obj)):
                    if is_current(r, m, job["prompt_version"]) and not r.get("api_error"):
                        have.add((r["item_id"], obj))
            seen, skipped = set(), 0
            for cid, text, usage, finish, reported, err in fetch_results(cfg, job, b):
                item_id, obj = cid.rsplit("__", 1)
                seen.add(cid)
                if (item_id, obj) in have:
                    skipped += 1
                    continue
                it = items[item_id]
                rec = base_record(args.set, it, obj, job["model_key"], m, job["prompt_version"],
                                  sha.get((obj, it["lang"])), mode="batch")
                rec.update({"batch_id": job["job_id"], "submitted_utc": job["submitted_utc"]})
                if err:
                    rec.update({"raw_text": None, "correction": None, "parse_error": None, "api_error": err})
                else:
                    corr, perr, n_ans = parse_correction(text)
                    rec.update({"raw_text": text, "correction": corr, "parse_error": perr, "n_answers": n_ans,
                                "api_error": None,
                                "usage": usage, "latency_s": None, "finish_reason": finish,
                                "response_model": reported})
                append_record(raw_path(args.set, job["model_key"], obj), rec)
            for cid in set(job["custom_ids"]) - seen:  # e.g. expired without a result line
                item_id, obj = cid.rsplit("__", 1)
                if (item_id, obj) in have:
                    continue
                it = items[item_id]
                rec = base_record(args.set, it, obj, job["model_key"], m, job["prompt_version"],
                                  sha.get((obj, it["lang"])), mode="batch")
                rec.update({"batch_id": job["job_id"], "raw_text": None, "correction": None,
                            "parse_error": None, "api_error": f"missing from batch results (status {status})"})
                append_record(raw_path(args.set, job["model_key"], obj), rec)
            job.update({"state": "collected", "final_status": status, "collected_utc": now_utc(),
                        "n_results": len(seen)})
            write_jsonl(jobs_file, jobs)
            print(f"{job['model_key']:<15} {job['job_id']}  {status}: {len(seen)} of {job['n']} results returned"
                  + (f", {skipped} skipped (already answered)" if skipped else ""))
        if not (args.wait and waiting):
            break
        time.sleep(120)
    if not any(j["state"] == "submitted" for j in jobs):
        print("All batches for this set are collected.")


# ---------------------------------------------------------------- cancel
def cmd_cancel(cfg, args):
    jobs_file = DATA / "batches" / args.set / "jobs.jsonl"
    jobs = read_jsonl(jobs_file)
    keys = set(select_models(cfg, args.models))
    for job in jobs:
        if job["state"] != "submitted" or job["model_key"] not in keys:
            continue
        p = job["provider"]
        if p == "openai":
            get_client("openai", cfg["providers"], 300).batches.cancel(job["job_id"])
        elif p == "anthropic":
            get_client("anthropic", cfg["providers"], 300).messages.batches.cancel(job["job_id"])
        elif p == "mistral":
            mistral(cfg, "POST", f"/batch/jobs/{job['job_id']}/cancel")
        job.update({"state": "cancelled", "cancelled_utc": now_utc()})
        write_jsonl(jobs_file, jobs)
        print(f"{job['model_key']:<15} {job['job_id']}  cancelled; its items can now be sent live or resubmitted")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["submit", "status", "collect", "cancel"])
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    ap.add_argument("--models", default="panel", help="panel, or comma-separated model keys")
    ap.add_argument("--objectives", default="minimal,fluency")
    ap.add_argument("--retry-errors", action="store_true", help="(submit) include items whose last attempt was an API error")
    ap.add_argument("--wait", action="store_true", help="(collect) keep polling every 2 minutes until all batches finish")
    args = ap.parse_args()
    cfg = load_config()
    {"submit": cmd_submit, "status": cmd_status, "collect": cmd_collect, "cancel": cmd_cancel}[args.command](cfg, args)


if __name__ == "__main__":
    main()
