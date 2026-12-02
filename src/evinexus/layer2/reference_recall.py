"""A bounded union of semantic recall and per-utterance earlier records."""

from collections import Counter
from math import log, sqrt
import re

STOP = set(
    (
        "about after also another are been before being both can could does from great have here "
        "like more most next really said some that them then there these they thing this those "
        "time very want were what when where which while will with would your"
    ).split()
)


def terms(value):
    words = re.findall(r"[a-z][a-z0-9]+", value.casefold())
    normalized = set()
    for word in words:
        if len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if len(word) >= 3 and word not in STOP:
            normalized.add(word)
    return normalized


def extend_reference_candidates(fragment, recalled, cached_nodes, limit=8):
    """Retain the original candidates and let individual turns recover missed topics."""
    considered = {n["id"] for n in recalled}
    # The writer supplies only earlier records from this conversation.
    corpus = [
        (
            n,
            terms(
                n.get("content", "")
                + " "
                + " ".join(f.get("predicate", "") for f in n.get("frames") or ())
            ),
        )
        for n in cached_nodes.values()
        if n.get("layer") == 2 and n.get("active", True)
    ]
    if not corpus:
        return recalled
    frequency = Counter(w for _, words in corpus for w in words)
    weights = {w: log(1 + len(corpus) / (n + 1)) for w, n in frequency.items()}
    passages = [
        terms(re.sub(r"^(?:\[[^\[\]\n]*\])+\s*", "", line))
        for line in fragment.get("content", "").splitlines()
    ]
    candidates = {}
    for utterance in (p for p in passages if len(p) >= 3):
        q = utterance & weights.keys()
        if len(q) < 2:
            continue
        total = sum(weights[w] for w in sorted(q))
        best = []
        for node, words in corpus:
            if node["id"] in considered:
                continue
            shared = q & words
            if len(shared) < 2:
                continue
            score = sum(weights[w] for w in sorted(shared)) / sqrt(total * max(10, len(words)))
            best.append((score, node["id"], node))
        for score, nid, node in sorted(best, key=lambda row: (-row[0], row[1]))[:2]:
            if score > candidates.get(nid, (0, None))[0]:
                candidates[nid] = score, node
    additional = sorted(candidates.values(), key=lambda row: (-row[0], row[1]["id"]))[:limit]
    return [*recalled, *(node for _, node in additional)]
