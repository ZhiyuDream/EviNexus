"""Local, extractive selection of complete conversation evidence blocks."""

from collections import Counter, defaultdict
import hashlib
import math
import re
import threading

import tiktoken

from copy import deepcopy

DEFAULT_EVIDENCE_POLICY = {
    "token_budget": 8000,
    "max_fragments": 12,
    "max_blocks": 64,
    "blocks_per_fragment": 8,
    "block_tokens": 1400,
    "user_role_bonus": 3,
}


class SemanticEvidence:
    """Rank intact conversation units, retaining row/code boundaries and roles."""

    STOP = set(
        (
            "please can could would should tell remind remember previous conversation chat "
            "checking looking look back going our us we me about regarding suggest suggestions "
            "something some give help know need want current currently"
        ).split()
    )
    TURN = re.compile(r"(?im)^\[(user|assistant|system)\](?:\[([^\]\n]*)\])?")
    HEADING = re.compile(r"(?i)^(?:#{1,6}\s|chapter\s+\w+|::[^\n]+::)")

    def __init__(self, policy=None):
        self.context_aware = True
        self.policy = {**DEFAULT_EVIDENCE_POLICY, **(policy or {})}
        if any(
            not isinstance(v, int) or v <= 0
            for k, v in self.policy.items()
            if k not in ("user_role_bonus", "max_fragments")
        ):
            raise ValueError("Evidence policy limits must be positive integers")
        if not isinstance(self.policy["max_fragments"], int) or self.policy["max_fragments"] < 0:
            raise ValueError(
                "max_fragments must be nonnegative; zero permits every retrieved source"
            )
        if (
            not isinstance(self.policy["user_role_bonus"], int)
            or self.policy["user_role_bonus"] < 0
        ):
            raise ValueError("User role bonus must be a nonnegative integer")
        self.encoding = tiktoken.get_encoding("o200k_base")
        self.block_cache = {}
        self.view_cache = {}
        self._thread_state = threading.local()
        self.last_stats = {}

    @property
    def last_stats(self):
        return getattr(self._thread_state, "last_stats", {})

    @last_stats.setter
    def last_stats(self, value):
        self._thread_state.last_stats = value

    def tokens(self, text):
        return len(self.encoding.encode(text, disallowed_special=()))

    @staticmethod
    def _query_terms(text):
        stop = set(
            "a an the what which who when where why how did does do is are was were "
            "has have had of to in on at for from with and or as by it its this that "
            "these those their his her they them he she you your i my s kind type".split()
        )

        def stem(term):
            if len(term) > 5 and term.endswith("ing"):
                return term[:-3]
            if len(term) > 4 and term.endswith("ed"):
                return term[:-2]
            if len(term) > 4 and term.endswith("s"):
                return term[:-1]
            return term

        return [stem(t) for t in re.findall(r"[^\W_]+", text.casefold()) if t not in stop]

    @classmethod
    def terms(cls, text):
        return [t for t in cls._query_terms(text) if t not in cls.STOP]

    def _bounded_units(self, text):
        """Split oversized units at complete lines/sentences, never characters."""
        if self.tokens(text) <= self.policy["block_tokens"]:
            return [text]
        lines = text.splitlines(keepends=True)
        table = len(lines) > 2 and "|" in lines[0] and re.search(r"[-:]{3}", lines[1])
        fence = bool(lines and re.match(r"^\s*(```|~~~)", lines[0]))
        prefix = "".join(lines[:2]) if table else lines[0] if fence else ""
        suffix = lines[-1] if fence and re.match(r"^\s*(```|~~~)", lines[-1]) else ""
        units = (
            lines[2:]
            if table
            else lines[1:-1]
            if fence and suffix
            else lines[1:]
            if fence
            else lines
        )
        if len(units) <= 1:
            # Keep the original whitespace so adjoining sentences remain exact
            # extractive quotes after packing them into a block.
            units = re.findall(r".+?(?:[.!?。！？](?:\s+|$)|$)", text, re.S) or [text]
            prefix = suffix = ""
        chunks, pending = [], ""
        for unit in units:
            if (
                pending
                and self.tokens(prefix + pending + unit + suffix) > self.policy["block_tokens"]
            ):
                chunks.append(prefix + pending + suffix)
                pending = ""
            pending += unit
        if pending:
            chunks.append(prefix + pending + suffix)
        return chunks

    def blocks(self, fragment):
        text = fragment.get("content", "")
        digest = hashlib.sha256(text.encode()).hexdigest()
        key = (fragment["id"], digest)
        if key in self.block_cache:
            return self.block_cache[key]
        markers = list(self.TURN.finditer(text))
        turns = []
        if not markers or markers[0].start() > 0:
            turns.append((0, markers[0].start() if markers else len(text), "unspecified", ""))
        turns.extend(
            (
                m.end(),
                markers[i + 1].start() if i + 1 < len(markers) else len(text),
                m.group(1).lower(),
                m.group(2) or "",
            )
            for i, m in enumerate(markers)
        )
        blocks = []
        for start, end, role, speaker in turns:
            spans, cursor, current, in_fence = [], start, None, False
            for line in text[start:end].splitlines(keepends=True):
                if line.strip() and current is None:
                    current = cursor
                if re.match(r"^\s*(```|~~~)", line):
                    in_fence = not in_fence
                if not line.strip() and not in_fence and current is not None:
                    spans.append((current, cursor))
                    current = None
                cursor += len(line)
            if current is not None:
                spans.append((current, end))
            i = 0
            while i < len(spans):
                a, b = spans[i]
                if self.HEADING.match(text[a:b].strip()) and i + 1 < len(spans):
                    i += 1
                    b = spans[i][1]
                for part, body in enumerate(self._bounded_units(text[a:b].strip())):
                    if body.strip():
                        blocks.append(
                            {
                                "id": fragment["id"],
                                "role": role,
                                "speaker": speaker,
                                "start": a,
                                "end": b,
                                "turn_start": start,
                                "order": len(blocks),
                                "part": part,
                                "content": body.strip(),
                                "terms": Counter(self.terms(body + " " + speaker)),
                                "tokens": self.tokens(body),
                            }
                        )
                i += 1
        self.block_cache[key] = blocks
        return blocks

    @staticmethod
    def _views(selected, join_adjacent=False):
        grouped = defaultdict(list)
        for block in selected:
            grouped[block["id"]].append(block)
        views = []
        for fragment_id, blocks in grouped.items():
            blocks.sort(key=lambda b: (b["start"], b["part"]))
            parts = []
            for i, block in enumerate(blocks):
                if i:
                    consecutive = join_adjacent and block["order"] == blocks[i - 1]["order"] + 1
                    parts.append(
                        "\n"
                        if consecutive
                        else "\n[... omitted intervening conversation blocks ...]\n"
                    )
                label = (
                    f"{block['speaker']}; record role: {block['role']}"
                    if block["speaker"]
                    else block["role"]
                )
                parts.append(f"[speaker: {label}]\n{block['content']}")
            content = "".join(parts)
            views.append(
                {
                    "id": fragment_id,
                    "content": content,
                    "blocks": [
                        {k: b[k] for k in ("role", "speaker", "start", "end", "part", "score")}
                        for b in blocks
                    ],
                }
            )
        return views

    @staticmethod
    def format_views(views, fragments):
        originals = {fragment["id"]: fragment for fragment in fragments}
        sections = ["\n### Original conversation evidence blocks\n"]
        for view in views:
            original = originals[view["id"]]
            date = (
                original.get("conversation_time")
                or original.get("time")
                or original.get("session_time")
                or "unknown"
            )
            sections.append(
                f"\nSOURCE [{view['id']}] conversation date: {date}\n{view['content']}\n"
            )
        return "".join(sections)

    def rank_blocks(self, question, blocks):
        """Common local question matching for intact fragment blocks and node units."""
        query = set(self.terms(question))
        proper = {
            t.casefold()
            for t in re.findall(r"\b[A-Z][A-Za-z0-9-]{2,}\b", question)
            if t.casefold() in query and t.casefold() not in self.STOP
        }
        df = Counter(term for block in blocks for term in query.intersection(block["terms"]))
        weights = {term: math.log(1 + len(blocks) / (1 + df[term])) for term in query}
        for block in blocks:
            matched = query.intersection(block["terms"])
            block["score"] = sum(weights[t] * min(block["terms"][t], 2) for t in matched) / (
                1 + block["tokens"] / 1200
            )
            block["score"] += 5 * len(proper.intersection(block["terms"]))
            # Verbose assistant advice must not crowd out the user's actual
            # facts. All categories use the same role-aware ranking rule.
            if matched and block["role"] == "user":
                block["score"] += self.policy["user_role_bonus"]
            if matched and re.search(r"\d", block["content"]):
                block["score"] += 0.2
        blocks.sort(key=lambda b: (-b["score"], b["id"], b["start"], b["part"]))
        return blocks

    def rank_bm25_blocks(self, question, blocks):
        """Okapi BM25 over the current reached-block corpus, without custom bonuses.

        Use the same word preprocessing and block/speaker text as the existing
        selector. Length is the number of those word terms, not BPE tokens.
        k1/b and positive Robertson IDF follow Lucene's documented defaults.
        Structured-node selection deliberately continues to use rank_blocks.
        """
        if not blocks:
            return blocks
        query = sorted(set(self.terms(question)))
        n = len(blocks)
        lengths = [sum(block["terms"].values()) for block in blocks]
        average_length = sum(lengths) / n
        df = Counter(term for block in blocks for term in query if block["terms"].get(term, 0))
        idf = {term: math.log1p((n - df[term] + 0.5) / (df[term] + 0.5)) for term in query}
        k1, b = 1.2, 0.75
        for block, length in zip(blocks, lengths):
            norm = k1 * (1 - b + b * length / average_length) if average_length else k1
            block["score"] = sum(
                idf[term] * frequency * (k1 + 1) / (frequency + norm)
                for term in query
                if (frequency := block["terms"].get(term, 0))
            )
        blocks.sort(key=lambda block: (-block["score"], block["id"], block["start"], block["part"]))
        return blocks

    @staticmethod
    def block_key(block):
        return block["id"], block["start"], block["part"]

    def related_replies(self, question, blocks):
        """Keep adjacent questions and replies together, including grounded follow-ups."""
        names = {term for block in blocks for term in self.terms(block["speaker"])}
        topic = set(self.terms(question)) - names
        ordered = sorted(blocks, key=lambda b: (b["id"], b["order"]))
        replies = {}
        for anchor, reply in zip(ordered, ordered[1:]):
            if (
                anchor["id"] != reply["id"]
                or anchor["turn_start"] == reply["turn_start"]
                or (anchor["speaker"] or anchor["role"]) == (reply["speaker"] or reply["role"])
                or reply["role"] not in ("user", "assistant")
            ):
                continue
            clauses = re.findall(r"[^.!?。！？\n]+[?？]", anchor["content"])
            if any(topic.intersection(self.terms(clause)) for clause in clauses):
                replies[self.block_key(anchor)] = (reply,)
        return replies

    def focus_blocks(self, question, fields, ranked, selected):
        """Promote one previously unseen match per missing detail within the existing pool."""
        if not fields:
            return []
        names = {term for block in ranked for term in self.terms(block["speaker"])}
        original = set(self.terms(question)) | names
        shown = {self.block_key(block) for block in selected}
        body_terms = [(block, set(self.terms(block["content"]))) for block in ranked]
        preferred = {}
        for field in fields:
            terms = set(self.terms(field)) - original
            if not terms:
                continue
            matches = (
                (len(terms & words), block)
                for block, words in body_terms
                if terms & words and self.block_key(block) not in shown
            )
            if best := max(matches, key=lambda pair: (pair[0], pair[1]["score"]), default=None):
                preferred[self.block_key(best[1])] = best[1]
        return list(preferred.values())

    def _select_blocks(self, blocks, replies=None):
        selected, counts, used = [], Counter(), 0
        groups, seen = [], set()
        replies = replies or {}
        oversized = 0
        for block in blocks:
            key = self.block_key(block)
            if key in seen:
                continue
            estimate = block["tokens"] + 24
            if estimate > self.policy["token_budget"]:
                oversized += 1
                continue
            if (
                len(selected) >= self.policy["max_blocks"]
                or counts[block["id"]] >= self.policy["blocks_per_fragment"]
                or (
                    self.policy["max_fragments"] > 0
                    and block["id"] not in counts
                    and len(counts) >= self.policy["max_fragments"]
                )
                or used + estimate > self.policy["token_budget"]
            ):
                continue
            group = [block]
            companions = [item for item in replies.get(key, ()) if self.block_key(item) not in seen]
            group_size = 1 + len(companions)
            companion_tokens = sum(item["tokens"] + 24 for item in companions)
            if (
                len(selected) + group_size <= self.policy["max_blocks"]
                and counts[block["id"]] + group_size <= self.policy["blocks_per_fragment"]
                and used + estimate + companion_tokens <= self.policy["token_budget"]
            ):
                group.extend(companions)
                estimate += companion_tokens
            groups.append(group)
            selected.extend(group)
            seen.update(self.block_key(item) for item in group)
            counts[block["id"]] += len(group)
            used += estimate
        views = self._views(selected, join_adjacent=self.context_aware)
        while views and sum(self.tokens(v["content"]) for v in views) > self.policy["token_budget"]:
            del selected[-len(groups.pop()) :]
            views = self._views(selected, join_adjacent=self.context_aware)
        return views, selected, oversized

    def select(self, question, fragments, *, missing_fields=()):
        fields = tuple(missing_fields) if self.context_aware else ()
        signature = (
            question,
            fields,
            tuple(
                (f["id"], hashlib.sha256(f.get("content", "").encode()).hexdigest())
                for f in fragments
            ),
        )
        if signature in self.view_cache:
            views, self.last_stats = self.view_cache[signature]
            return deepcopy(views)
        blocks = self.rank_blocks(
            question, [dict(block) for fragment in fragments for block in self.blocks(fragment)]
        )
        replies = self.related_replies(question, blocks) if self.context_aware else {}
        views, selected, oversized = self._select_blocks(blocks, replies)
        focus = self.focus_blocks(question, fields, blocks, selected)
        if focus:
            preferred = {self.block_key(block) for block in focus}
            views, selected, oversized = self._select_blocks(
                focus + [block for block in blocks if self.block_key(block) not in preferred],
                replies,
            )
        self.last_stats = {
            "available_fragments": len(fragments),
            "available_blocks": len(blocks),
            "selected_fragments": len(views),
            "selected_blocks": len(selected),
            "selected_tokens": sum(self.tokens(v["content"]) for v in views),
            "oversized_units_omitted": oversized,
            "policy": self.policy,
        }
        if self.context_aware:
            keys = {self.block_key(block) for block in selected}
            self.last_stats["adjacent_question_reply_pairs"] = sum(
                key in keys and len(items) == 1 and self.block_key(items[0]) in keys
                for key, items in replies.items()
            )
            self.last_stats["focused_blocks"] = sum(
                self.block_key(block) in keys for block in focus
            )
        self.view_cache[signature] = (deepcopy(views), dict(self.last_stats))
        return views
