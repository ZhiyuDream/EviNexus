"""
Embedding管理模块

支持多种Embedding提供商（OpenAI、DeepSeek、HuggingFace等）
"""

import os
import time
from typing import List, Union
import numpy as np
import tiktoken
from openai import OpenAI
from config import Config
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
        if not self.embedding_config:
            raise ValueError("Embedding配置未提供")
        
        if self.embedding_config.provider == 'local':
            # 本地sentence-transformers模型（如BGE-M3），惰性加载
            return
        
        provider = self.embedding_config.provider
        provider_config = self.embedding_config.config
        
        # 根据提供商初始化客户端
        if provider in ['openai', 'deepseek', 'azure_openai', 'together']:
            # 这些提供商使用OpenAI兼容的API
            base_url = self.embedding_config.get_base_url()
            if not base_url:
                if provider == 'openai':
                    base_url = 'https://api.openai.com/v1'
                elif provider == 'deepseek':
                    base_url = 'https://api.deepseek.com'
            
            self.client = OpenAI(
                api_key=self.embedding_config.get_api_key(),
                base_url=base_url,
                timeout=self.config.api_timeout or provider_config.timeout or 60.0,
                max_retries=0,
            )
        elif provider == 'ollama':
            # Ollama使用本地API
            base_url = self.embedding_config.get_base_url() or 'http://localhost:11434/v1'
            self.client = OpenAI(
                api_key='ollama',
                base_url=base_url,
                timeout=self.config.api_timeout or provider_config.timeout or 60.0,
                max_retries=0,
            )
        else:
            raise ValueError(f"不支持的Embedding提供商: {provider}")
    
    def _request_embeddings(self, texts, model, attempts):
        def request():
            params = {"model": model, "input": texts}
            dimensions = self.embedding_config.get_dimensions()
            if dimensions and self.embedding_config.provider == "openai":
                params["dimensions"] = dimensions
            if self.embedding_config.config.additional_params:
                params.update(self.embedding_config.config.additional_params)
            started = time.time()
            response = self.client.embeddings.create(**params)
            latency_seconds = time.time() - started
            if self.config.usage_ledger:
                usage = getattr(response, "usage", None)
                self.config.usage_ledger.record(
                    operation="embedding", model=model,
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
            request, attempts=attempts, base_delay=self.config.base_delay,
            stats=self.request_stats, name="Embedding",
        )

    def get_embedding(self, text: str, model: str = None, max_retries: int = None) -> List[float]:
        if not self.client and self.embedding_config.provider != 'local':
            raise ValueError("Embedding客户端未初始化")
        return self._embed_texts(
            [text], model or self.embedding_config.config.model,
            self.config.max_retries if max_retries is None else max_retries,
        )[0]

    def batch_get_embeddings(self, texts: List[str], model: str = None,
                             max_retries: int = None) -> List[List[float]]:
        if not self.client and self.embedding_config.provider != 'local':
            raise ValueError("Embedding客户端未初始化")
        return self._embed_texts(
            texts, model or self.embedding_config.config.model,
            self.config.max_retries if max_retries is None else max_retries,
        )

    def _get_local_model(self):
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer
            device = os.getenv('LOCAL_EMBEDDING_DEVICE', 'cuda:0')
            self._local_model = SentenceTransformer(
                self.embedding_config.config.model, device=device, local_files_only=True)
        return self._local_model

    def embedding_dim(self) -> int:
        """向量维度：本地模型实测；API模型按dimensions参数或默认1536。"""
        if self.embedding_config.provider == 'local':
            return self._get_local_model().get_sentence_embedding_dimension()
        return self.embedding_config.config.additional_params.get('dimensions') or 1536

    def _encode_local(self, texts, model):
        st = self._get_local_model()
        started = time.time()
        vectors = st.encode(list(texts), batch_size=32, show_progress_bar=False,
                            convert_to_numpy=True)
        if self.config.usage_ledger:
            token_count = int(sum(len(ids) for ids in st.tokenizer(list(texts))['input_ids']))
            self.config.usage_ledger.record(
                operation='embedding', model=model,
                input_tokens=token_count, output_tokens=0, total_tokens=token_count,
                latency_seconds=time.time() - started)
        return [vector.tolist() for vector in vectors]

    def _embed_texts(self, texts, model, attempts):
        # The chat window is larger than the text-embedding input limit.
        # Preserve every token; pool multiple chunk vectors for one cache item.
        encoder = None
        if self.embedding_config.provider in ("openai", "azure_openai") and model.startswith("text-embedding-"):
            encoder = tiktoken.encoding_for_model(model)
        inputs, spans = [], []
        for text in texts:
            tokens = encoder.encode(text, disallowed_special=()) if encoder else []
            start = len(inputs)
            if len(tokens) > 8191:
                chunks = [tokens[i:i + 8191] for i in range(0, len(tokens), 8191)]
                inputs.extend(chunks)
                spans.append((start, len(inputs), [len(chunk) for chunk in chunks]))
            else:
                inputs.append(text)
                spans.append((start, len(inputs), None))
        # Retry only the failing batch, never resend batches already paid for.
        vectors = []
        if self.embedding_config.provider == 'local':
            for start in range(0, len(inputs), self.config.embedding_batch_size):
                vectors.extend(self._encode_local(inputs[start:start + self.config.embedding_batch_size], model))
        else:
            for start in range(0, len(inputs), self.config.embedding_batch_size):
                vectors.extend(self._request_embeddings(
                    inputs[start:start + self.config.embedding_batch_size], model, attempts,
                ))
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

    def get_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        计算两个embedding的余弦相似度
        
        Args:
            embedding1: 第一个embedding
            embedding2: 第二个embedding
        
        Returns:
            float: 相似度分数 (0-1)
        """
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # 计算余弦相似度
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
        
        except Exception as e:
            print(f"❌ 相似度计算失败: {e}")
            return 0.0
    
    def test_connection(self) -> bool:
        """
        测试embedding连接是否正常
        
        Returns:
            bool: 连接是否正常
        """
        try:
            test_text = "这是一个测试文本"
            embedding = self.get_embedding(test_text)
            return len(embedding) > 0
        except Exception as e:
            print(f"❌ Embedding连接测试失败: {e}")
            return False
