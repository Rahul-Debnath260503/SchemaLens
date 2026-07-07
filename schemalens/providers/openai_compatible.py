from __future__ import annotations

from typing import List

from schemalens.models import ChatMessage
from schemalens.providers.base import ChatProvider
from schemalens.providers.http import post_json_with_retries
from schemalens.errors import ProviderError


class OpenAICompatibleProvider(ChatProvider):
    def __init__(
        self,
        *,
        name: str,
        model: str,
        api_key: str,
        endpoint: str,
        timeout: int,
        include_temperature: bool,
        max_tokens: int = 1600,
    ) -> None:
        self.name = name
        self.model = model
        self.api_key = api_key
        self.endpoint = endpoint
        self.timeout = timeout
        self.include_temperature = include_temperature
        self.max_tokens = max_tokens

    async def generate(
        self,
        system_prompt: str,
        history: List[ChatMessage],
        user_prompt: str,
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(
            {"role": item.role, "content": item.content} for item in history
        )
        messages.append({"role": "user", "content": user_prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": self.max_tokens,
        }
        if self.include_temperature:
            payload["temperature"] = 0.1
        response = await post_json_with_retries(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            payload=payload,
            timeout=self.timeout,
            provider_name=self.name,
        )
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"{self.name} returned an unexpected chat completion response"
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(f"{self.name} returned an empty answer")
        return content.strip()
