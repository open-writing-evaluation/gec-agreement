"""Shared utilities: configuration, I/O, units, normalization, simple edits and M2 scoring.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EDITS = DATA / "edits"      # edit records (03_edits.py); the analysis scripts read another folder with --edits


# ---------------------------------------------------------------- config and I/O
def load_config():
    with open(ROOT / "config.yaml", encoding="utf8") as f:
        return yaml.safe_load(f)


def use_edits(folder):
    """Read the edit records from `folder` (absolute, or relative to the future_gec folder) instead of data/edits."""
    global EDITS
    if folder:
        EDITS = Path(folder) if Path(folder).is_absolute() else ROOT / folder


def edits_path(name):
    """A file of the edit records in use: data/edits/<name>, or <name> in the folder given with --edits."""
    return EDITS / name


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- evaluation units
UNIT = {"zh": "char", "fr": "word"}

_LETTER = r"[^\W\d_]"
_FR_TOKEN = re.compile(
    r"\[\?\]"                       # illegible-word placeholder
    r"|aujourd['’]hui"              # keep as one word
    rf"|{_LETTER}+['’](?={_LETTER})"  # elided forms: l' d' qu' c' j' n' s' ...
    r"|\w+(?:[-‐]\w+)*"             # words, including hyphenated compounds
    r"|[^\w\s]",                    # any other single non-space character
    re.IGNORECASE,
)


_TYPOGRAPHIC = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201a": "'", "\u201c": '"', "\u201d": '"', "\u201e": '"',
                              "\u0153": "oe", "\u0152": "OE", "\u00e6": "ae", "\u00c6": "AE"})


def normalize(text):
    """Typographic normalization applied before any comparison (never sent to models).

    NFKC unifies full- and half-width forms (e.g. Chinese ， and ,) and non-breaking spaces;
    curly quotes and apostrophes become straight ones; the ligatures œ and æ become oe and ae
    (French "soeur" is the usual keyboard spelling of "sœur"; the WIF transcriptions use both).
    These differences are formatting, not corrections: one model replaced full-width commas with
    half-width ones, which would otherwise count as edits. The ideographic full stop 。 is
    not affected.
    """
    return unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHIC)


def tokenize(text, unit):
    """Normalize, then split. char: characters, whitespace dropped (Chinese). word: French word tokens."""
    text = normalize(text)
    if unit == "char":
        return [c for c in text if not c.isspace()]
    if unit == "word":
        return _FR_TOKEN.findall(text)
    raise ValueError(unit)


# ---------------------------------------------------------------- edits
def align(src, tgt):
    """Levenshtein alignment; ops are ('=', i, j), ('S', i, j), ('D', i, None), ('I', None, j)."""
    n, m = len(src), len(tgt)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        prev, row, si = dp[i - 1], dp[i], src[i - 1]
        for j in range(1, m + 1):
            row[j] = prev[j - 1] if si == tgt[j - 1] else 1 + min(prev[j - 1], prev[j], row[j - 1])
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and src[i - 1] == tgt[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("=", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("S", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", i - 1, None)); i -= 1
        else:
            ops.append(("I", None, j - 1)); j -= 1
    ops.reverse()
    return ops


def extract_edits(src, tgt):
    """Edits as (start, end, replacement_tuple); adjacent changed units are merged."""
    edits, cur, pos = [], None, 0
    for op, _, j in align(src, tgt):
        if op == "=":
            if cur:
                edits.append(cur); cur = None
            pos += 1
            continue
        if cur is None:
            cur = [pos, pos, []]
        if op in "SD":
            cur[1] += 1; pos += 1
        if op in "SI":
            cur[2].append(tgt[j])
    if cur:
        edits.append(cur)
    return [(s, e, tuple(r)) for s, e, r in edits]


def edit_distance(src, tgt):
    return sum(op != "=" for op, _, _ in align(src, tgt))


def edit_op(edit):
    s, e, repl = edit
    return "M" if s == e else ("U" if not repl else "R")


def apply_edits(src, edits):
    out, pos = [], 0
    for s, e, repl in sorted(edits, key=lambda x: (x[0], x[1])):
        out.extend(src[pos:s]); out.extend(repl); pos = e
    out.extend(src[pos:])
    return out


def edit_f1(a, b):
    """Micro edit F1 between two lists of edit sets (exact match on span and replacement)."""
    inter = sum(len(set(x) & set(y)) for x, y in zip(a, b))
    total = sum(len(set(x)) for x in a) + sum(len(set(y)) for y in b)
    return None if total == 0 else 2 * inter / total


# ---------------------------------------------------------------- M2
def m2_block(src_tokens, edit_lists):
    """One M2 block; each element of edit_lists is one annotator's complete correction."""
    lines = ["S " + " ".join(src_tokens)]
    for k, edits in enumerate(edit_lists):
        if not edits:
            lines.append(f"A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||{k}")
        for s, e, repl in edits:
            corr = " ".join(repl) if repl else "-NONE-"
            lines.append(f"A {s} {e}|||{edit_op((s, e, repl))}|||{corr}|||REQUIRED|||-NONE-|||{k}")
    return "\n".join(lines)


def m2_gold(src_tokens, edit_lists):
    """Gold edits in the structure the M2 scorer builds from an M2 block."""
    gold = {k: [(s, e, " ".join(src_tokens[s:e]), [" ".join(repl)]) for s, e, repl in edits]
            for k, edits in enumerate(edit_lists)}
    return gold or {0: []}


def m2_score(hyp_tokens, src_tokens, golds, beta=0.5, max_unchanged=2):
    """Corpus-level MaxMatch P, R, F_beta (official YACLC scorer logic, Python 3 port)."""
    path = str(Path(__file__).resolve().parent / "m2scorer")
    if path not in sys.path:
        sys.path.insert(0, path)
    import levenshtein
    hyps = [" ".join(t) for t in hyp_tokens]
    srcs = [" ".join(t) for t in src_tokens]
    return levenshtein.batch_multi_pre_rec_f1(hyps, srcs, golds, max_unchanged, beta, False, False, False)
