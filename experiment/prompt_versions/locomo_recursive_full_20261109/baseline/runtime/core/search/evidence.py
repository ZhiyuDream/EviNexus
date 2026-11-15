"""Local, extractive selection of complete conversation evidence blocks."""

from collections import Counter, defaultdict
import hashlib
import math
import re
import threading

import tiktoken

from core.search.answer import AnswerGenerator

DEFAULT_EVIDENCE_POLICY = {'token_budget': 8000, 'max_fragments': 12,
                           'max_blocks': 64, 'blocks_per_fragment': 8, 'block_tokens': 1400,
                           'user_role_bonus': 3}


class SemanticEvidence:
    """Rank intact conversation units, retaining row/code boundaries and roles."""
    STOP = set(('please can could would should tell remind remember previous conversation chat '
                'checking looking look back going our us we me about regarding suggest suggestions '
                'something some give help know need want current currently').split())
    TURN = re.compile(r'(?im)^\[(user|assistant|system)\](?:\[([^\]\n]*)\])?')
    HEADING = re.compile(r'(?i)^(?:#{1,6}\s|chapter\s+\w+|::[^\n]+::)')

    def __init__(self, policy=None, fragment_ranker='weighted_terms'):
        if fragment_ranker not in ('weighted_terms', 'bm25'):
            raise ValueError(f'Unknown Fragment block ranker: {fragment_ranker}')
        self.fragment_ranker = fragment_ranker
        self.policy = {**DEFAULT_EVIDENCE_POLICY, **(policy or {})}
        if any(not isinstance(v, int) or v <= 0 for k, v in self.policy.items()
               if k not in ('user_role_bonus', 'max_fragments')):
            raise ValueError('Evidence policy limits must be positive integers')
        if not isinstance(self.policy['max_fragments'], int) or self.policy['max_fragments'] < 0:
            raise ValueError('max_fragments must be nonnegative; zero permits every retrieved source')
        if not isinstance(self.policy['user_role_bonus'], int) or self.policy['user_role_bonus'] < 0:
            raise ValueError('User role bonus must be a nonnegative integer')
        self.encoding = tiktoken.get_encoding('o200k_base')
        self.block_cache = {}
        self.view_cache = {}
        self.node_view_cache = {}
        self._thread_state = threading.local()
        self.last_stats = {}

    @property
    def last_stats(self):
        return getattr(self._thread_state, 'last_stats', {})

    @last_stats.setter
    def last_stats(self, value):
        self._thread_state.last_stats = value

    def tokens(self, text):
        return len(self.encoding.encode(text, disallowed_special=()))

    @classmethod
    def terms(cls, text):
        return [t for t in AnswerGenerator._query_terms(text) if t not in cls.STOP]

    def _bounded_units(self, text):
        """Split oversized units at complete lines/sentences, never characters."""
        if self.tokens(text) <= self.policy['block_tokens']:
            return [text]
        lines = text.splitlines(keepends=True)
        table = len(lines) > 2 and '|' in lines[0] and re.search(r'[-:]{3}', lines[1])
        fence = bool(lines and re.match(r'^\s*(```|~~~)', lines[0]))
        prefix = ''.join(lines[:2]) if table else lines[0] if fence else ''
        suffix = lines[-1] if fence and re.match(r'^\s*(```|~~~)', lines[-1]) else ''
        units = lines[2:] if table else lines[1:-1] if fence and suffix else lines[1:] if fence else lines
        if len(units) <= 1:
            # Keep the original whitespace so adjoining sentences remain exact
            # extractive quotes after packing them into a block.
            units = re.findall(r'.+?(?:[.!?。！？](?:\s+|$)|$)', text, re.S) or [text]
            prefix = suffix = ''
        chunks, pending = [], ''
        for unit in units:
            if pending and self.tokens(prefix + pending + unit + suffix) > self.policy['block_tokens']:
                chunks.append(prefix + pending + suffix)
                pending = ''
            pending += unit
        if pending:
            chunks.append(prefix + pending + suffix)
        return chunks

    def blocks(self, fragment):
        text = fragment.get('content', '')
        digest = hashlib.sha256(text.encode()).hexdigest()
        key = (fragment['id'], digest)
        if key in self.block_cache:
            return self.block_cache[key]
        markers = list(self.TURN.finditer(text))
        turns = []
        if not markers or markers[0].start() > 0:
            turns.append((0, markers[0].start() if markers else len(text), 'unspecified', ''))
        turns.extend((m.end(), markers[i + 1].start() if i + 1 < len(markers) else len(text), m.group(1).lower(), m.group(2) or '')
                     for i, m in enumerate(markers))
        blocks = []
        for start, end, role, speaker in turns:
            spans, cursor, current, in_fence = [], start, None, False
            for line in text[start:end].splitlines(keepends=True):
                if line.strip() and current is None:
                    current = cursor
                if re.match(r'^\s*(```|~~~)', line):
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
                        blocks.append({'id': fragment['id'], 'role': role, 'speaker': speaker, 'start': a, 'end': b,
                            'part': part, 'content': body.strip(), 'terms': Counter(self.terms(body + ' ' + speaker)),
                            'tokens': self.tokens(body)})
                i += 1
        self.block_cache[key] = blocks
        return blocks

    @staticmethod
    def _views(selected):
        grouped = defaultdict(list)
        for block in selected:
            grouped[block['id']].append(block)
        views = []
        for fragment_id, blocks in grouped.items():
            blocks.sort(key=lambda b: (b['start'], b['part']))
            content = '\n[... omitted intervening conversation blocks ...]\n'.join(
                (f"[speaker: {b['speaker']}; record role: {b['role']}]\n" if b['speaker']
                 else f"[speaker: {b['role']}]\n") + b['content'] for b in blocks)
            views.append({'id': fragment_id, 'content': content,
                'blocks': [{k: b[k] for k in ('role', 'speaker', 'start', 'end', 'part', 'score')} for b in blocks]})
        return views

    @staticmethod
    def format_views(views, fragments):
        originals = {fragment['id']: fragment for fragment in fragments}
        sections = ['\n### Original conversation evidence blocks\n']
        for view in views:
            original = originals[view['id']]
            date = original.get('conversation_time') or original.get('time') or original.get('session_time') or 'unknown'
            sections.append(f"\nSOURCE [{view['id']}] conversation date: {date}\n{view['content']}\n")
        return ''.join(sections)

    def rank_blocks(self, question, blocks):
        """Common local question matching for intact fragment blocks and node units."""
        query = set(self.terms(question))
        proper = {t.casefold() for t in re.findall(r'\b[A-Z][A-Za-z0-9-]{2,}\b', question)
                  if t.casefold() in query and t.casefold() not in self.STOP}
        df = Counter(term for block in blocks for term in query.intersection(block['terms']))
        weights = {term: math.log(1 + len(blocks) / (1 + df[term])) for term in query}
        for block in blocks:
            matched = query.intersection(block['terms'])
            block['score'] = (sum(weights[t] * min(block['terms'][t], 2) for t in matched)
                              / (1 + block['tokens'] / 1200))
            block['score'] += 5 * len(proper.intersection(block['terms']))
            # Verbose assistant advice must not crowd out the user's actual
            # facts. All categories use the same role-aware ranking rule.
            if matched and block['role'] == 'user':
                block['score'] += self.policy['user_role_bonus']
            if matched and re.search(r'\d', block['content']):
                block['score'] += 0.2
        blocks.sort(key=lambda b: (-b['score'], b['id'], b['start'], b['part']))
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
        lengths = [sum(block['terms'].values()) for block in blocks]
        average_length = sum(lengths) / n
        df = Counter(term for block in blocks for term in query if block['terms'].get(term, 0))
        idf = {term: math.log1p((n - df[term] + 0.5) / (df[term] + 0.5)) for term in query}
        k1, b = 1.2, 0.75
        for block, length in zip(blocks, lengths):
            norm = k1 * (1 - b + b * length / average_length) if average_length else k1
            block['score'] = sum(idf[term] * frequency * (k1 + 1) / (frequency + norm)
                for term in query if (frequency := block['terms'].get(term, 0)))
        blocks.sort(key=lambda block: (-block['score'], block['id'], block['start'], block['part']))
        return blocks

    def select_nodes(self, question, nodes, pinned_ids, token_budget, render_nodes):
        """Budget additional complete structured nodes, keeping initial evidence intact."""
        if token_budget <= 0:
            raise ValueError('The additional structured-evidence token budget must be positive')
        pinned_ids = set(pinned_ids)
        rendered = [(node, render_nodes([node])) for node in nodes if node['id'] not in pinned_ids]
        signature = (question, token_budget, tuple(sorted(pinned_ids)), tuple(
            (n['id'], hashlib.sha256(text.encode()).hexdigest()) for n, text in rendered))
        if signature in self.node_view_cache:
            selected_ids, trace = self.node_view_cache[signature]
            return [n for n in nodes if n['id'] in pinned_ids or n['id'] in selected_ids], AnswerGenerator.trace_copy(trace)
        units = [{'id': n['id'], 'content': text, 'terms': Counter(self.terms(text)),
            'tokens': self.tokens(text), 'role': 'unspecified', 'start': 0, 'part': 0} for n, text in rendered]
        ranked = self.rank_blocks(question, units)
        chosen, estimated = [], 0
        if self.tokens(render_nodes([n for n, _ in rendered])) <= token_budget:
            # Shared layer headers make the complete pool cheaper than the
            # sum of individually formatted nodes. If everything fits, keep it.
            chosen = [u['id'] for u in ranked]
        else:
            for unit in ranked:
                if estimated + unit['tokens'] <= token_budget:
                    chosen.append(unit['id']); estimated += unit['tokens']
        selected_ids = set(chosen)
        def selected_nodes():
            return [n for n in nodes if n['id'] in selected_ids]
        used = self.tokens(render_nodes(selected_nodes()))
        while used > token_budget and chosen:
            selected_ids.remove(chosen.pop())
            used = self.tokens(render_nodes(selected_nodes()))
        selected = [n for n in nodes if n['id'] in pinned_ids or n['id'] in selected_ids]
        trace = {'policy': 'whole_node_question_window', 'additional_token_budget': token_budget,
            'pinned_initial_ids': [n['id'] for n in nodes if n['id'] in pinned_ids],
            'candidate_expanded_ids': [n['id'] for n, _ in rendered],
            'selected_expanded_ids': [n['id'] for n in nodes if n['id'] in selected_ids],
            'omitted_expanded_ids': [n['id'] for n, _ in rendered if n['id'] not in selected_ids],
            'selected_expanded_tokens': used, 'selected_structured_tokens': self.tokens(render_nodes(selected)),
            'ranked_candidates': [{'id': u['id'], 'tokens': u['tokens'], 'score': u['score'],
                'selected': u['id'] in selected_ids} for u in ranked],
            'whole_text_and_metadata_preserved': True, 'extra_llm_calls': 0}
        self.node_view_cache[signature] = (selected_ids, AnswerGenerator.trace_copy(trace))
        return selected, trace

    def select(self, question, fragments):
        signature = (question, tuple((f['id'], hashlib.sha256(f.get('content', '').encode()).hexdigest()) for f in fragments))
        if signature in self.view_cache:
            views, self.last_stats = self.view_cache[signature]
            return AnswerGenerator.trace_copy(views)
        rank = self.rank_bm25_blocks if self.fragment_ranker == 'bm25' else self.rank_blocks
        blocks = rank(question, [dict(block) for fragment in fragments for block in self.blocks(fragment)])
        selected, counts, used = [], Counter(), 0
        oversized = 0
        for block in blocks:
            estimate = block['tokens'] + 24
            if estimate > self.policy['token_budget']:
                oversized += 1
                continue
            if (len(selected) >= self.policy['max_blocks']
                    or counts[block['id']] >= self.policy['blocks_per_fragment']
                    or (self.policy['max_fragments'] > 0 and block['id'] not in counts
                        and len(counts) >= self.policy['max_fragments'])
                    or used + estimate > self.policy['token_budget']):
                continue
            selected.append(block); counts[block['id']] += 1; used += estimate
        views = self._views(selected)
        while views and sum(self.tokens(v['content']) for v in views) > self.policy['token_budget']:
            selected.pop()
            views = self._views(selected)
        self.last_stats = {'available_fragments': len(fragments), 'available_blocks': len(blocks),
            'selected_fragments': len(views), 'selected_blocks': len(selected),
            'selected_tokens': sum(self.tokens(v['content']) for v in views),
            'oversized_units_omitted': oversized, 'policy': self.policy}
        if self.fragment_ranker == 'bm25':
            self.last_stats['ranking'] = {'name': 'bm25', 'k1': 1.2, 'b': 0.75,
                'idf': 'log(1+(N-df+0.5)/(df+0.5))', 'length_unit': 'preprocessed_word_terms',
                'corpus': 'all_blocks_in_retrieved_fragment_pool', 'extra_bonuses': False}
        self.view_cache[signature] = (AnswerGenerator.trace_copy(views), dict(self.last_stats))
        return views


