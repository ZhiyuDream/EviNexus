"""
LLM调用模块

Chat completions with request accounting and retries.
"""

import logging

logger = logging.getLogger(__name__)

import time
from openai import OpenAI
from evinexus.config import Config
from .request_retry import EmptyAPIResponse, RequestStats, request_with_retry


class LLMClient:
    """统一的LLM调用客户端"""

    def __init__(self, config: Config):
        """
        初始化LLM客户端

        Args:
            config: 配置对象
        """
        self.config = config
        self.llm_config = config.llm_config
        self.clients = {}  # 存储不同提供商的客户端
        self.request_stats = RequestStats()
        self._init_client()

    def _init_client(self):
        """初始化客户端"""
        endpoint = self.llm_config
        self.clients[endpoint.provider] = OpenAI(
            api_key=endpoint.api_key,
            base_url=endpoint.base_url,
            timeout=self.config.api_timeout,
            max_retries=0,
        )

    def call_llm(
        self,
        prompt: str,
        model: str = None,
        provider: str = None,
        return_usage: bool = False,
        call_type: str = None,
    ):
        """
        调用LLM API

        Args:
            prompt: 输入提示
            model: 模型名称，如果为None则使用配置中的默认模型
            provider: 提供商，如果为None则使用配置中的提供商
            return_usage: 是否返回token使用信息
            call_type: 调用类型，用于成本统计

        Returns:
            str 或 tuple: 如果return_usage=False，返回模型回复内容；如果return_usage=True，返回(content, usage_dict)
        """
        provider = provider or self.llm_config.provider
        model = model or self.llm_config.model
        try:
            return request_with_retry(
                lambda: self._call_provider(prompt, model, provider, return_usage, call_type),
                attempts=self.config.max_retries,
                base_delay=self.config.base_delay,
                stats=self.request_stats,
                name="LLM",
                content_filter_retries=self.config.content_filter_retries,
            )
        except Exception:
            if self.config.strict_api_errors:
                raise
        logger.warning("❌ LLM API调用失败（详见请求统计）")
        if return_usage:
            return ("", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        return ""

    def _call_provider(
        self,
        prompt: str,
        model: str,
        provider: str,
        return_usage: bool = False,
        call_type: str = None,
    ):
        """调用指定提供商的API"""
        if provider not in self.clients:
            raise ValueError(f"提供商 {provider} 的客户端未初始化，请检查配置")

        client = self.clients[provider]
        provider_config = self.llm_config

        # 构建请求参数
        messages = [{"role": "user", "content": prompt}]
        params = {
            "model": model,
            "messages": messages,
        }
        params.update(
            temperature=provider_config.temperature,
            max_tokens=provider_config.max_tokens,
            **provider_config.additional_params,
        )

        started = time.time()
        response = client.chat.completions.create(**params)
        latency_seconds = time.time() - started

        message = response.choices[0].message if response.choices else None
        content = message.content if message else None
        finish_reason = response.choices[0].finish_reason if response.choices else None
        usage = {
            "prompt_tokens": response.usage.prompt_tokens
            if hasattr(response, "usage") and response.usage
            else 0,
            "completion_tokens": response.usage.completion_tokens
            if hasattr(response, "usage") and response.usage
            else 0,
            "total_tokens": response.usage.total_tokens
            if hasattr(response, "usage") and response.usage
            else 0,
        }
        # Record aggregate mode/model verification without retaining private reasoning text.
        details = getattr(getattr(response, "usage", None), "completion_tokens_details", None)
        reasoning_tokens = getattr(details, "reasoning_tokens", None)
        response_model = getattr(response, "model", None) or "unreported"
        usage.update(finish_reason=finish_reason, response_model=response_model)
        if self.config.usage_ledger:
            self.config.usage_ledger.record(
                operation=call_type or "llm",
                model=model,
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                latency_seconds=latency_seconds,
            )
        if finish_reason == "length":
            raise ValueError(f"{model} exhausted its output token limit during {call_type}")
        if not content or not content.strip():
            # An HTTP-successful reasoning-only response can still be billable.
            # Keep its usage before retrying, without logging private reasoning text.
            detail = (
                f"model={model}, finish_reason={finish_reason}, "
                f"completion_tokens={usage['completion_tokens']}, reasoning_tokens={reasoning_tokens}"
            )
            logger.warning(f"⚠️ Empty chat content: {detail}")
            raise EmptyAPIResponse(f"Chat API returned no content ({detail})")
        content = content.strip()
        if return_usage:
            return (content, usage)

        return content
