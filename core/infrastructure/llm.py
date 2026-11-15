"""
LLM调用模块

支持多种LLM提供商（OpenAI、DeepSeek、Anthropic、Ollama等）
"""

import os
import time
import threading
from typing import Optional, List
from openai import OpenAI
from config import Config
from .request_retry import EmptyAPIResponse, RequestStats, request_with_retry


def is_reasoning_model(model: str) -> bool:
    return model.startswith(("gpt-5-mini", "gpt-6-"))


def deepseek_request_options(model: str) -> dict:
    """Explicit, model-scoped toggle for compatible DeepSeek endpoints.

    Scope the override to the QA model so a shared client still sends ordinary
    requests to the separately pinned Judge model.
    """
    if model != os.getenv('DEEPSEEK_QA_MODEL'):
        return {}
    mode = os.getenv('DEEPSEEK_THINKING_MODE')
    if mode not in ('enabled', 'disabled'):
        raise ValueError('DEEPSEEK_THINKING_MODE must be enabled or disabled')
    maximum = int(os.getenv('DEEPSEEK_MAX_OUTPUT_TOKENS', '8192'))
    if maximum <= 0:
        raise ValueError('DEEPSEEK_MAX_OUTPUT_TOKENS must be positive')
    parameter = os.getenv('DEEPSEEK_THINKING_PARAMETER', 'thinking')
    if parameter == 'thinking':
        body = {'thinking': {'type': mode}}
    elif parameter == 'enable_thinking':
        body = {'enable_thinking': mode == 'enabled'}
    else:
        raise ValueError('Unsupported DEEPSEEK_THINKING_PARAMETER')
    options = {'max_tokens': maximum, 'extra_body': body}
    effort = os.getenv('DEEPSEEK_REASONING_EFFORT', '').strip()
    if effort:
        if mode != 'enabled' or effort not in ('low', 'high', 'max'):
            raise ValueError('DeepSeek reasoning effort requires thinking mode and low/high/max')
        options['reasoning_effort'] = effort
    return options


class LLMClient:
    """统一的LLM调用客户端"""
    
    def __init__(self, config: Config, token_tracker=None):
        """
        初始化LLM客户端
        
        Args:
            config: 配置对象
            token_tracker: Token统计收集器（可选），用于自动记录token使用情况
        """
        self.config = config
        self.llm_config = config.llm_config
        self.clients = {}  # 存储不同提供商的客户端
        self.token_tracker = token_tracker
        self.request_stats = RequestStats()
        self._response_metadata = {}
        self._response_metadata_lock = threading.Lock()
        self._init_client()
    
    def _init_client(self):
        """初始化客户端"""
        if not self.llm_config:
            raise ValueError("LLM配置未提供")
        
        provider = self.llm_config.provider
        provider_config = self.llm_config.config
        
        # 根据提供商初始化客户端
        if provider in ['openai', 'deepseek', 'anthropic', 'groq', 'together', 'azure_openai', 'xai', 'lmstudio', 'litellm']:
            # 这些提供商使用OpenAI兼容的API
            base_url = self.llm_config.get_base_url()
            if not base_url:
                # 根据提供商设置默认base_url
                if provider == 'openai':
                    base_url = 'https://api.openai.com/v1'
                elif provider == 'deepseek':
                    base_url = 'https://api.deepseek.com'
                elif provider == 'anthropic':
                    base_url = 'https://api.anthropic.com'
                elif provider == 'groq':
                    base_url = 'https://api.groq.com/openai/v1'
                elif provider == 'together':
                    base_url = 'https://api.together.xyz/v1'
                elif provider == 'xai':
                    base_url = 'https://api.x.ai/v1'
                elif provider == 'lmstudio':
                    base_url = 'http://localhost:1234/v1'
              
            self.clients[provider] = OpenAI(
                api_key=self.llm_config.get_api_key(),
                base_url=base_url,
                timeout=self.config.api_timeout or provider_config.timeout or 60.0,
                max_retries=0,
            )
        elif provider == 'ollama':
            # Ollama使用本地API
            base_url = self.llm_config.get_base_url() or 'http://localhost:11434/v1'
            self.clients[provider] = OpenAI(
                api_key='ollama',  # Ollama不需要真实的API key
                base_url=base_url,
                timeout=self.config.api_timeout or provider_config.timeout or 60.0,
                max_retries=0,
            )
        else:
            raise ValueError(f"不支持的LLM提供商: {provider}")
    
    def call_llm(self, prompt: str, model: str = None, provider: str = None,
                 return_usage: bool = False, call_type: str = None):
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
        model = model or self.llm_config.get_model()
        try:
            return request_with_retry(
                lambda: self._call_provider(prompt, model, provider, return_usage, call_type),
                attempts=self.config.max_retries, base_delay=self.config.base_delay,
                stats=self.request_stats, name="LLM",
                content_filter_retries=self.config.content_filter_retries,
            )
        except Exception:
            if self.config.strict_api_errors:
                raise
        print("❌ LLM API调用失败（详见请求统计）")
        if return_usage:
            return ("", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        return ""
    
    def _call_provider(self, prompt: str, model: str, provider: str,
                       return_usage: bool = False, call_type: str = None):
        """调用指定提供商的API"""
        if provider not in self.clients:
            raise ValueError(f"提供商 {provider} 的客户端未初始化，请检查配置")
        
        client = self.clients[provider]
        provider_config = self.llm_config.config
        
        # 构建请求参数
        messages = [{"role": "user", "content": prompt}]
        params = {
            "model": model,
            "messages": messages,
        }
        reasoning_model = is_reasoning_model(model)
        if reasoning_model:
            params["reasoning_effort"] = self.config.reasoning_effort or "medium"
            params["max_completion_tokens"] = provider_config.max_tokens or self.config.reasoning_max_tokens
            if params["reasoning_effort"] == "none":
                params["temperature"] = provider_config.temperature or 0.1
        else:
            params.update(temperature=provider_config.temperature or 0.1,
                          max_tokens=provider_config.max_tokens or 2000)
        
        # 添加额外参数（如Azure的api_version）
        if provider_config.additional_params:
            params.update(provider_config.additional_params)
        if reasoning_model:
            params.pop("max_tokens", None)
            if params.get("reasoning_effort") != "none":
                for key in ("temperature", "top_p", "top_logprobs", "logprobs"):
                    params.pop(key, None)
        deepseek_options = deepseek_request_options(model)
        if deepseek_options:
            params['max_tokens'] = deepseek_options['max_tokens']
            params['extra_body'] = {**params.get('extra_body', {}),
                                    **deepseek_options['extra_body']}
            params.pop('max_completion_tokens', None)
            params.pop('reasoning_effort', None)
            if 'reasoning_effort' in deepseek_options:
                params['reasoning_effort'] = deepseek_options['reasoning_effort']
            if os.getenv('DEEPSEEK_THINKING_MODE') == 'enabled':
                for key in ('temperature', 'top_p', 'presence_penalty', 'frequency_penalty'):
                    params.pop(key, None)
        
        started = time.time()
        response = client.chat.completions.create(**params)
        latency_seconds = time.time() - started

        message = response.choices[0].message if response.choices else None
        content = message.content if message else None
        finish_reason = response.choices[0].finish_reason if response.choices else None
        usage = {
            "prompt_tokens": response.usage.prompt_tokens if hasattr(response, 'usage') and response.usage else 0,
            "completion_tokens": response.usage.completion_tokens if hasattr(response, 'usage') and response.usage else 0,
            "total_tokens": response.usage.total_tokens if hasattr(response, 'usage') and response.usage else 0
        }
        # Record aggregate mode/model verification without retaining private reasoning text.
        details = getattr(getattr(response, 'usage', None), 'completion_tokens_details', None)
        reasoning_tokens = getattr(details, 'reasoning_tokens', None)
        response_model = getattr(response, 'model', None) or 'unreported'
        requested_mode = (os.getenv('DEEPSEEK_THINKING_MODE', 'unspecified')
                          if model == os.getenv('DEEPSEEK_QA_MODEL') else 'unspecified')
        with self._response_metadata_lock:
            entry = self._response_metadata.setdefault(model, {'calls': 0,
                'with_reasoning_content': 0, 'reasoning_tokens': 0,
                'reasoning_tokens_reported_calls': 0, 'response_models': {},
                'requested_thinking_modes': {}})
            entry['calls'] += 1
            entry['with_reasoning_content'] += bool(getattr(message, 'reasoning_content', None))
            entry['reasoning_tokens'] += reasoning_tokens or 0
            entry['reasoning_tokens_reported_calls'] += reasoning_tokens is not None
            entry['response_models'][response_model] = entry['response_models'].get(response_model, 0) + 1
            entry['requested_thinking_modes'][requested_mode] = entry['requested_thinking_modes'].get(requested_mode, 0) + 1
            entry['empty_content_responses'] = entry.get('empty_content_responses', 0) + int(not content or not content.strip())
            entry['length_finish_responses'] = entry.get('length_finish_responses', 0) + int(finish_reason == 'length')
            reasons = entry.setdefault('finish_reasons', {})
            reason_key = finish_reason or 'unreported'
            reasons[reason_key] = reasons.get(reason_key, 0) + 1
        if self.config.usage_ledger:
            self.config.usage_ledger.record(
                operation=call_type or "llm", model=model,
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                latency_seconds=latency_seconds,
            )
        if not content or not content.strip():
            # An HTTP-successful reasoning-only response can still be billable.
            # Keep its usage before retrying, without logging private reasoning text.
            detail = (f'model={model}, finish_reason={finish_reason}, '
                      f'completion_tokens={usage["completion_tokens"]}, reasoning_tokens={reasoning_tokens}')
            print(f'⚠️ Empty chat content: {detail}', flush=True)
            raise EmptyAPIResponse(f'Chat API returned no content ({detail})')
        content = content.strip()
        if return_usage:
            return (content, usage)
        
        return content

    def response_metadata_snapshot(self):
        with self._response_metadata_lock:
            return {model: {key: dict(value) if isinstance(value, dict) else value
                           for key, value in entry.items()}
                for model, entry in self._response_metadata.items()}

    def restore_response_metadata(self, snapshot):
        """Restore aggregate response verification when reusing scored answers."""
        with self._response_metadata_lock:
            for model, previous in snapshot.items():
                current = self._response_metadata.setdefault(model, {})
                for key, value in previous.items():
                    if isinstance(value, dict):
                        nested = current.setdefault(key, {})
                        for name, count in value.items():
                            nested[name] = nested.get(name, 0) + count
                    else:
                        current[key] = current.get(key, 0) + value
    
    def batch_call_llm(self, prompts: List[str], model: str = None, provider: str = None) -> List[str]:
        """
        批量调用LLM API
        
        Args:
            prompts: 提示列表
            model: 模型名称
            provider: 提供商
        
        Returns:
            List[str]: 回复列表
        """
        results = []
        for prompt in prompts:
            result = self.call_llm(prompt, model, provider)
            results.append(result)
            # 添加小延迟避免API限制
            time.sleep(0.01)
        
        return results
    
    def test_connection(self, provider: str = None) -> bool:
        """
        测试连接是否正常
        
        Args:
            provider: 提供商，如果为None则使用配置中的提供商
        
        Returns:
            bool: 连接是否正常
        """
        try:
            test_prompt = "请回复'连接测试成功'"
            response = self.call_llm(test_prompt, provider=provider)
            return "成功" in response or "success" in response.lower()
        except Exception as e:
            print(f"❌ 连接测试失败: {e}")
            return False
