"""Build and query a namespaced conversation memory."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
import json
import re

import numpy as np

from .config import Config
from .memory import MemoryBuilder
from .infrastructure import EmbeddingManager, LLMClient, UnifiedCache
from .infrastructure.neo4j_client import Neo4jClient
from .layer3.builder import build_clusters
from .layer3.records import replay_graph, replay_vectors
from .search.qa_system import QASystem
from .search.scopes import CatalogScope


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class MemoryStore:
    """Each published name points to one complete graph, scope table and vector index."""

    def __init__(self, root, name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
            raise ValueError("Use 1–80 letters, digits, hyphens or underscores for the memory name")
        self.root = Path(root).resolve()
        self.manifest = self.root / "memories" / name / "current.json"

    def build(self, conversation):
        messages = conversation["messages"]
        if not messages or not all(
            isinstance(m.get("content"), str) and m["content"].strip() for m in messages
        ):
            raise ValueError(
                "Provide at least one nonempty message and preserve its speaker and session time"
            )
        config = Config.for_stage("build", self.root)
        metadata = conversation.get("metadata") or {}
        source = json.dumps(conversation, sort_keys=True, ensure_ascii=False).encode()
        signature = {
            "input_sha256": sha256(source).hexdigest(),
            "build_model": config.llm_config.model,
            "build_provider": config.llm_provider,
            "embedding_model": config.embedding_config.model,
            "database": [config.neo4j_uri, config.neo4j_database],
            "format_version": 1,
        }
        if self.manifest.exists():
            prior = json.loads(self.manifest.read_text())
            if prior["signature"] == signature:
                return prior
        # Keep a failed or concurrent build isolated until both graph and index are ready.
        namespace = "evinexus_" + uuid4().hex
        directory = Path(config.cache_dir) / namespace
        builder = MemoryBuilder(config)
        db = Neo4jClient(
            config.neo4j_uri, config.neo4j_username, config.neo4j_password, config.neo4j_database
        )
        try:
            if not db.connect():
                raise RuntimeError("Unable to connect to Neo4j")
            fragments = builder.build(
                messages,
                [metadata.get("speaker_a", "User"), metadata.get("speaker_b", "Assistant")],
                namespace,
                db,
            )
        finally:
            db.close()
        graph, digest = replay_graph(directory)
        events = replay_vectors(directory, graph)
        config.llm_config.max_tokens = 32768
        catalog = build_clusters(namespace, graph, digest, events, builder.llm_client)
        descriptions = [
            item["title"] + "\n" + item["scope"] for item in catalog["categories"].values()
        ]
        vectors = (
            builder.embedding_manager.batch_get_embeddings(descriptions) if descriptions else []
        )
        matrix = np.asarray(vectors, dtype=np.float32).reshape(len(descriptions), 1536)
        np.save(directory / "scopes.npy", matrix)
        write_json(directory / "scopes.json", catalog)
        result = {
            "signature": signature,
            "namespace": namespace,
            "speakers": {
                "user": metadata.get("speaker_a", "User"),
                "assistant": metadata.get("speaker_b", "Assistant"),
            },
            "fragments": fragments,
            "events_and_states": len(events),
            "clusters": len(descriptions),
            "usage": config.usage_ledger.snapshot(),
        }
        write_json(self.manifest, result)
        return result

    @contextmanager
    def reader(self):
        info = json.loads(self.manifest.read_text())
        config = Config.for_stage("answer", self.root)
        if info["signature"]["database"] != [config.neo4j_uri, config.neo4j_database]:
            raise ValueError("Use the same Neo4j database that holds the published memory")
        namespace = info["namespace"]
        directory = Path(config.cache_dir) / namespace
        catalog = json.loads((directory / "scopes.json").read_text())
        graph, digest = replay_graph(directory)
        if digest != catalog["graph_sha256"]:
            raise ValueError("The source graph and semantic scopes belong to different builds")
        matrix = np.load(directory / "scopes.npy", allow_pickle=False)
        scopes = CatalogScope(
            graph,
            catalog,
            dict(zip(catalog["categories"], matrix, strict=True)),
            replay_vectors(directory, graph),
        )
        cache = UnifiedCache(config.cache_dir, namespace, EmbeddingManager(config))
        db = Neo4jClient(
            config.neo4j_uri, config.neo4j_username, config.neo4j_password, config.neo4j_database
        )
        try:
            if not db.connect():
                raise RuntimeError("Unable to connect to Neo4j")
            yield QASystem(cache, LLMClient(config), db, scopes, namespace, info["speakers"])
        finally:
            db.close()
