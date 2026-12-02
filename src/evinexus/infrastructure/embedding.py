"""
Embedding管理模块

OpenAI embeddings with token-aware batching.
"""

import logging

logger = logging.getLogger(__name__)

import time
from typing import List
import numpy as np
import tiktoken
from openai import OpenAI
from evinexus.config import Config
from .request_retry import EmptyAPIResponse, RequestStats, request_with_retry


class EmbeddingManager:
    """Embedding管理器"""

    def __init__(self, config: Config):
        self.config = config
        self.embedding_config = config.embedding_config
        self.client = None
        self.request_stats = RequestStats()
        self._local_model = None
        self._init_client()

    def _init_client(self):
        """初始化客户端"""
        endpoint = self.embedding_config
        self.client = OpenAI(
            api_key=endpoint.api_key,
            base_url=endpoint.base_url,
            timeout=self.config.api_timeout,
            max_retries=0,
        )

    def _request_embeddings(self, texts, model, attempts):
        def request():
            params = {"model": model, "input": texts}
            dimensions = self.embedding_dim()
            if dimensions and self.embedding_config.provider == "openai":
                params["dimensions"] = dimensions
            if self.embedding_config.additional_params:
                params.update(self.embedding_config.additional_params)
            started = time.time()
            response = self.client.embeddings.create(**params)
            latency_seconds = time.time() - started
            if self.config.usage_ledger:
                usage = getattr(response, "usage", None)
                self.config.usage_ledger.record(
                    operation="embedding",
                    model=model,
                    input_tokens=getattr(usage, "prompt_tokens", 0),
                    output_tokens=0,
                    total_tokens=getattr(usage, "total_tokens", 0),
                    latency_seconds=latency_seconds,
                )
            rows = sorted(response.data, key=lambda row: row.index)
            vectors = [row.embedding for row in rows]
            expected_count = 1 if isinstance(texts, str) else len(texts)
            if len(vectors) != expected_count:
                raise EmptyAPIResponse("Embedding API returned incomplete batch")
            expected_dim = dimensions or 1536
            if any(len(vector) != expected_dim for vector in vectors):
                raise ValueError(f"Embedding dimension differs from {expected_dim}")
            return vectors

        return request_with_retry(
            request,
            attempts=attempts,
            base_delay=self.config.base_delay,
            stats=self.request_stats,
            name="Embedding",
        )

    def get_embedding(self, text: str, model: str = None, max_retries: int = None) -> List[float]:
        if not self.client and self.embedding_config.provider != "local":
            raise ValueError("Embedding客户端未初始化")
        return self._embed_texts(
            [text],
            model or self.embedding_config.model,
            self.config.max_retries if max_retries is None else max_retries,
        )[0]

    def batch_get_embeddings(
        self, texts: List[str], model: str = None, max_retries: int = None
    ) -> List[List[float]]:
        if not self.client and self.embedding_config.provider != "local":
            raise ValueError("Embedding客户端未初始化")
        return self._embed_texts(
            texts,
            model or self.embedding_config.model,
            self.config.max_retries if max_retries is None else max_retries,
        )

    def embedding_dim(self):
        return self.embedding_config.additional_params["dimensions"]

    def _embed_texts(self, texts, model, attempts):
        # The chat window is larger than the text-embedding input limit.
        # Preserve every token; pool multiple chunk vectors for one cache item.
        encoder = None
        if self.embedding_config.provider in ("openai", "azure_openai") and model.startswith(
            "text-embedding-"
        ):
            encoder = tiktoken.encoding_for_model(model)
        inputs, spans = [], []
        for text in texts:
            tokens = encoder.encode(text, disallowed_special=()) if encoder else []
            start = len(inputs)
            if len(tokens) > 8191:
                chunks = [tokens[i : i + 8191] for i in range(0, len(tokens), 8191)]
                inputs.extend(chunks)
                spans.append((start, len(inputs), [len(chunk) for chunk in chunks]))
            else:
                inputs.append(text)
                spans.append((start, len(inputs), None))
        # Retry only the failing batch, never resend batches already paid for.
        vectors = []
        for start in range(0, len(inputs), self.config.embedding_batch_size):
            vectors.extend(
                self._request_embeddings(
                    inputs[start : start + self.config.embedding_batch_size],
                    model,
                    attempts,
                )
            )
        pooled = []
        for start, end, weights in spans:
            if weights is None:
                pooled.append(vectors[start])
            else:
                vector = np.average(np.asarray(vectors[start:end]), axis=0, weights=weights)
                norm = np.linalg.norm(vector)
                if not norm:
                    raise ValueError("Long-text embedding has zero norm")
                pooled.append((vector / norm).tolist())
        return pooled
