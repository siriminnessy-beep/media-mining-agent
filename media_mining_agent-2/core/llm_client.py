"""DeepSeek 统一调用封装：兼容 OpenAI SDK，支持 JSON 强制解析、重试与离线 Mock。"""

import json
import os
import re
import time
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_a, **_kw):
        return False

from core.schemas import TokenUsage

load_dotenv()


class DeepSeekClient:
    def __init__(self, run_mode: Optional[str] = None) -> None:
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        self.fast_model = os.getenv("DEEPSEEK_FAST_MODEL", "deepseek-chat").strip()
        self.strong_model = os.getenv("DEEPSEEK_STRONG_MODEL", "deepseek-chat").strip()
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        requested = (run_mode or os.getenv("RUN_MODE", "auto")).lower().strip()

        has_real_key = bool(self.api_key) and "your-deepseek" not in self.api_key
        if requested == "live" and not has_real_key:
            raise ValueError(
                "已指定 live 模式，但未检测到有效的 DEEPSEEK_API_KEY。请在 .env 中填入密钥。"
            )
        self.is_mock = requested == "mock" or (requested == "auto" and not has_real_key)
        self.usage = TokenUsage()
        self._client = None

        if not self.is_mock:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def _extract_json(self, text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            raise

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        tier: str = "fast",
        retries: int = 2,
    ) -> Dict[str, Any]:
        if self.is_mock:
            raise RuntimeError("Mock mode should be handled by caller fallback.")

        model = self.fast_model if tier == "fast" else self.strong_model
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # deepseek-reasoner 不支持 temperature / response_format json_object
        if "reasoner" not in model:
            kwargs["temperature"] = self.temperature
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                usage = getattr(resp, "usage", None)
                if usage:
                    self.usage.add(
                        getattr(usage, "prompt_tokens", 0) or 0,
                        getattr(usage, "completion_tokens", 0) or 0,
                        model,
                    )
                content = resp.choices[0].message.content or "{}"
                return self._extract_json(content)
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"DeepSeek JSON 调用失败: {last_err}")

    def chat_text(self, system_prompt: str, user_prompt: str, tier: str = "strong") -> str:
        if self.is_mock:
            raise RuntimeError("Mock mode should be handled by caller fallback.")
        model = self.fast_model if tier == "fast" else self.strong_model
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if "reasoner" not in model:
            kwargs["temperature"] = self.temperature
        resp = self._client.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        if usage:
            self.usage.add(
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
                model,
            )
        return (resp.choices[0].message.content or "").strip()
