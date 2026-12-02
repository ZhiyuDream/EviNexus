"""Conversation ingestion and chronological Layer 0–2 construction."""

from .fragment.buffer_manager import BufferManager
from .fragment.fragment_processor import FragmentProcessor
from .infrastructure import LLMClient, EmbeddingManager, UnifiedCache
from .infrastructure.graph_writer import GraphWriter
from .layer1.processor import Layer1Processor
from .layer2.processor import Layer2Processor


def edge(prefix, source, target, kind, layer):
    return {
        "id": f"{prefix}_{source}_{target}",
        "source": source,
        "target": target,
        "type": kind,
        "layer": layer,
        "active": True,
    }


class MemoryBuilder:
    def __init__(self, config):
        self.config = config
        self.llm_client = LLMClient(config)
        self.embedding_manager = EmbeddingManager(config)
        self.buffer_manager = BufferManager(max_length=config.fragment_max_length)
        self.fragment_processor = FragmentProcessor(self.llm_client, config.llm_provider)

    def _check_api_failures(self):
        if self.config.strict_api_errors:
            failures = sum(
                1
                for client in (self.llm_client, self.embedding_manager)
                for detail in client.request_stats.failure_details()
                if not (
                    self.config.content_filter_fallback
                    and client is self.llm_client
                    and detail["code"] == "content_filter"
                )
            )
            if failures:
                raise RuntimeError(f"Memory build has {failures} exhausted API calls")

    def _iter_fragments(self, turns):
        """Emit contiguous fragments, preserving every original turn."""
        buffer = self.buffer_manager
        for turn in turns:
            timestamp = turn.get("metadata", {}).get("session_time") or turn.get("timestamp")
            if (
                self.config.llm_split_on_session_change
                and buffer.turns
                and timestamp
                and timestamp != buffer.current_timestamp
            ):
                yield from self._split_fragment_buffer(finish=True)
            fragment, needs_llm = buffer.add_turn(turn, timestamp=timestamp)
            if fragment:
                yield fragment
            if needs_llm:
                yield from self._split_fragment_buffer(finish=False)
        remaining = buffer.flush()
        if remaining:
            yield remaining

    def _split_fragment_buffer(self, *, finish):
        buffer = self.buffer_manager
        failures_before = len(self.llm_client.request_stats.failure_details())
        turns = buffer.get_turns_for_llm()
        boundary = self.fragment_processor.should_split(turns, allow_single_turn=finish)
        self._check_api_failures()
        if boundary is not None:
            fragment = buffer.extract_fragment(boundary)
            buffer.keep_remaining(boundary)
            yield fragment
        if finish:
            remaining = buffer.flush()
            if remaining:
                if any(
                    detail["code"] == "content_filter"
                    for detail in self.llm_client.request_stats.failure_details()[failures_before:]
                ):
                    remaining["splitting_content_filter"] = True
                yield remaining

    def build(self, messages, speakers, namespace, db):
        cache = UnifiedCache(self.config.cache_dir, namespace, self.embedding_manager)
        writer = GraphWriter(db, namespace, cache)
        entities = Layer1Processor(self.llm_client, cache, db, namespace, self.config)
        events = Layer2Processor(
            self.llm_client,
            cache,
            default_provider=self.config.llm_provider,
        )
        count = 0
        for count, fragment in enumerate(self._iter_fragments(messages), 1):
            fragment["id"] = f"fragment_{count}"
            fragment["speaker_names"] = speakers
            self._extract(fragment, namespace, cache, writer, entities, events)
        cache.save()
        return count

    def _extract(self, fragment, namespace, cache, writer, entities, events):
        prior_failures = len(self.llm_client.request_stats.failure_details())
        text = fragment["content"]
        vector, _, _ = cache.get_or_generate_embedding(text)
        # Both layer searches use the same fragment embedding.
        known = [
            r["node"]
            for r in cache.filter_and_search(
                vector, filters={"layer": 1, "type": "entity"}, top_k=10
            )
        ]
        related = [
            r["node"] for r in cache.filter_and_search(vector, filters={"layer": 2}, top_k=10)
        ]
        self._check_api_failures()
        layer1 = entities.process_fragment(fragment, namespace, existing_entities=known)
        self._check_api_failures()
        participants = {
            n["id"]: n
            for n in [
                *layer1.get("referenced_entities", known),
                *layer1.get("created_entities", []),
            ]
            if n.get("id")
        }
        layer2 = events.process_fragment(
            fragment, namespace, list(participants.values()), existing_layer2_nodes=related
        )
        self._check_api_failures()
        date = fragment.get("conversation_time") or fragment.get("time", "unknown")
        raw = {
            "id": fragment["id"],
            "type": "fragment",
            "layer": 0,
            "active": True,
            "content": text,
            "time": date,
            "conversation_time": date,
        }
        if fragment.get("splitting_content_filter"):
            raw["splitting_status"] = "content_filter_unresolved"
        if any(
            f["code"] == "content_filter"
            for f in self.llm_client.request_stats.failure_details()[prior_failures:]
        ):
            raw["extraction_status"] = "content_filter_partial"
        nodes = [raw, *layer1.get("created_nodes", []), *layer2.get("created_nodes", [])]
        edges = list(layer1.get("created_edges", []))
        edges.extend(
            edge("fragment_entity", fid, eid, "contains", 0)
            for fid, eid in layer1.get("fragment_entity_edges", [])
        )
        edges.extend(
            edge("fragment_layer2", fid, nid, kind, 0)
            for fid, nid, kind in layer2.get("fragment_edges", [])
        )
        edges.extend(
            edge("structural", nid, eid, kind, 2)
            for nid, eid, kind in layer2.get("structural_edges", [])
        )
        writer.write(nodes, edges, layer1.get("updated_entities", []))
