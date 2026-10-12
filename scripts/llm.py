"""Model access: prompts, API calls with retries, and answer parsing.

OpenAI, Together and Mistral are called through the OpenAI client, Claude through the Anthropic client.
Model parameters come from config.yaml.
"""
import hashlib
import json
import os
import re
import time

from common import ROOT

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


# ---------------------------------------------------------------- prompts
def prompt_template(lang, objective, version):
    return (ROOT / "prompts" / f"{lang}_{objective}_{version}.txt").read_text(encoding="utf8")


def render_prompt(lang, objective, version, source):
    template = prompt_template(lang, objective, version)
    return template.replace("{source}", source), hashlib.sha1(template.encode("utf8")).hexdigest()[:12]


# ---------------------------------------------------------------- clients
_clients = {}


def get_client(provider, providers_cfg, timeout):
    if provider in _clients:
        return _clients[provider]
    pcfg = providers_cfg[provider]
    key = os.environ.get(pcfg["key_env"])
    if not key:
        raise RuntimeError(f"Environment variable {pcfg['key_env']} is not set (needed for {provider}).")
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=0)
    else:
        import openai
        client = openai.OpenAI(api_key=key, base_url=pcfg.get("base_url"), timeout=timeout, max_retries=0)
    _clients[provider] = client
    return client


def anthropic_thinking(blocks):
    """Claude reports thinking inside output tokens; record how much of the reply was thinking."""
    thinking = [b for b in blocks if getattr(b, "type", "") in ("thinking", "redacted_thinking")]
    return {"thinking_blocks": len(thinking),
            "thinking_chars": sum(len(getattr(b, "thinking", "") or "") for b in thinking)}


def _status(exc):
    for attr in ("status_code", "status"):
        code = getattr(exc, attr, None)
        if isinstance(code, int):
            return code
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None)


def _retryable(exc):
    name = type(exc).__name__
    if any(k in name for k in ("Timeout", "Connection", "RateLimit", "InternalServer", "Overloaded")):
        return True
    return _status(exc) in RETRYABLE_STATUS


def call_model(model_cfg, prompt, cfg):
    """One request with retries. Returns a dict with text, usage, latency; raises on final failure."""
    gen = cfg["generation"]
    client = get_client(model_cfg["provider"], cfg["providers"], gen["timeout_s"])
    params = dict(model_cfg.get("params") or {})
    messages = [{"role": "user", "content": prompt}]
    for attempt in range(gen["max_retries"] + 1):
        start = time.time()
        try:
            if model_cfg["provider"] == "anthropic":
                resp = client.messages.create(model=model_cfg["model"], messages=messages, **params)
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                usage = {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens,
                         **anthropic_thinking(resp.content)}
                finish, reported = resp.stop_reason, resp.model
            else:
                resp = client.chat.completions.create(model=model_cfg["model"], messages=messages, **params)
                choice = resp.choices[0]
                text = choice.message.content or ""
                u = resp.usage
                usage = {"input": getattr(u, "prompt_tokens", None), "output": getattr(u, "completion_tokens", None)}
                details = getattr(u, "completion_tokens_details", None)
                if details is not None and getattr(details, "reasoning_tokens", None) is not None:
                    usage["reasoning"] = details.reasoning_tokens
                finish, reported = choice.finish_reason, resp.model
            return {"text": text, "usage": usage, "latency_s": round(time.time() - start, 2),
                    "finish_reason": finish, "response_model": reported}
        except Exception as exc:  # noqa: BLE001
            if attempt < gen["max_retries"] and _retryable(exc):
                time.sleep(min(60, 2 ** attempt + 1))
                continue
            raise


# ---------------------------------------------------------------- parsing
_DECODER = json.JSONDecoder(strict=False)
_LENIENT = re.compile(r'\{\s*"correction"\s*:\s*"(.*?)"\s*(?:\}|\Z)', re.S)   # closing brace may be missing at the very end
_MARKER = re.compile(r"(?:final answer|final corrected (?:sentence|text|version)|final correction|final version|"
                     r"final|corrected (?:sentence|text)|I'll go with|let me finalize)\s*[:：]\s*", re.I)
_WRAP = "\"'“”「」`"


def _corrections_in(obj):
    """All "correction" strings in a decoded JSON value, including JSON nested inside strings
    (e.g. a reply wrapped in an invented tool call)."""
    if isinstance(obj, dict):
        c = obj.get("correction")
        if isinstance(c, str) and c.strip():
            return [c.strip()]
        return [x for v in obj.values() for x in _corrections_in(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _corrections_in(v)]
    if isinstance(obj, str) and '"correction"' in obj:
        return [c for _, _, c in _json_answers(obj)]
    return []


def _json_answers(t):
    """(start, end, correction) for each top-level JSON object carrying a correction."""
    found, pos = [], 0
    while True:
        k = t.find("{", pos)
        if k < 0:
            return found
        try:
            obj, end = _DECODER.raw_decode(t, k)
        except json.JSONDecodeError:
            pos = k + 1
            continue
        found += [(k, end, c) for c in _corrections_in(obj)]
        pos = end


def parse_answer(text):
    """Extract a model's final correction. Returns a dict with correction, error, n_answers, method.

    Rules, applied identically to every model; when a reply contains several answers, the one
    that appears LAST counts (models sometimes revise themselves in the reply):
      json         a JSON object with a "correction" string (also when wrapped in other JSON)
      json_lenient the requested JSON with unescaped quotation marks inside the correction, or with
                   the final closing brace missing at the very end of the reply
      marked       no JSON after it, but an explicit marker ("Final answer:", "Final version:", "Final:",
                   "Let me finalize:", ...); the answer is the first paragraph after the last marker
    Anything else is a generation failure.
    """
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    answers = [(k, e, c, "json") for k, e, c in _json_answers(t)]
    if not answers:
        answers = [(m.start(), m.end(), m.group(1).replace('\\"', '"').replace("\\n", "\n").strip(), "json_lenient")
                   for m in _LENIENT.finditer(t)]
    markers = list(_MARKER.finditer(t))
    if markers and (not answers or markers[-1].start() >= answers[-1][1]):
        tail = t[markers[-1].end():].strip().split("\n\n")[0]   # the answer is the first paragraph after the marker
        tail = tail.strip().strip("`").strip().strip(_WRAP).strip()
        if tail and '"correction"' not in tail:
            answers.append((markers[-1].start(), len(t), tail, "marked"))
    answers = [a for a in answers if a[2]]
    if not answers:
        return {"correction": None, "error": "no answer found", "n_answers": 0, "method": None}
    _, _, corr, method = answers[-1]
    return {"correction": corr, "error": None, "n_answers": len(answers), "method": method}


def parse_correction(text):
    """(correction, error, n_answers); see parse_answer."""
    a = parse_answer(text)
    return a["correction"], a["error"], a["n_answers"]


def batch_body(model_cfg, messages):
    """Request body for batch files: config params with any extra_body merged in, as the live client would send."""
    params = dict(model_cfg.get("params") or {})
    extra = params.pop("extra_body", None) or {}
    return {"model": model_cfg["model"], "messages": messages, **params, **extra}
