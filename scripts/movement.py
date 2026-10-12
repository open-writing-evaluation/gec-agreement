"""Linked movements for jp-errant edits.

Within one correction, a deletion (U) and an insertion (M) of the same material are linked when the insertion
point lies outside the deleted span without touching it and both positions are in the same sentence (no
. ! ? 。 ！ ？ between them). A link is withheld when the material occurs in more than one deletion or more than
one insertion of the correction. Both edits stay in the record, so the correction can still be rebuilt; together
they count as one word-order (W) edit. In M2 they are written with LINK=w<n>;TO=<destination> on the deletion and
LINK=w<n>;FROM=<start>:<end> on the insertion.
"""
SENTENCE_END = {".", "!", "?", "。", "！", "？"}


def link_movements(edits, orig):
    """edits: [(o_start, o_end, correction tokens)] of one correction; orig: the source tokens (texts).
    Returns ({edit index: (origin start, origin end, destination)}, {"ambiguous": n, "across_sentences": n})."""
    deletions, insertions = {}, {}
    for k, (start, end, corr) in enumerate(edits):
        if start < end and not corr:
            deletions.setdefault(tuple(orig[start:end]), []).append(k)
        elif start == end and corr:
            insertions.setdefault(tuple(corr), []).append(k)
    links, withheld = {}, {"ambiguous": 0, "across_sentences": 0}
    for material in deletions.keys() & insertions.keys():
        if len(deletions[material]) > 1 or len(insertions[material]) > 1:
            withheld["ambiguous"] += 1
            continue
        u, m = deletions[material][0], insertions[material][0]
        start, end, _ = edits[u]
        point = edits[m][0]
        if start <= point <= end:                # put back where it was: no movement
            continue
        between = orig[point:start] if point < start else orig[end:point]
        if SENTENCE_END & set(between):
            withheld["across_sentences"] += 1
            continue
        links[u] = links[m] = (start, end, point)
    return links, withheld


def m2_comment(o_start, o_end, link, n):
    """The M2 comment of one edit of a linked movement: LINK=w<n>;TO=<destination> on the deletion,
    LINK=w<n>;FROM=<start>:<end> on the insertion. link: (origin start, origin end, destination)."""
    start, end, point = link
    return f"LINK=w{n};TO={point}" if o_start < o_end else f"LINK=w{n};FROM={start}:{end}"
