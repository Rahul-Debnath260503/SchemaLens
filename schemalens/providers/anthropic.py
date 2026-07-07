from __future__ import annotations

from typing import List

from schemalens.errors import ProviderError
from schemalens.models import ChatMessage
from schemalens.providers.base import ChatProvider
from schemalens.providers.http import post_json_with_retries


class AnthropicProvider(ChatProvider):
    name = "anthropic"

    def __init__(self, model: str, api_key: str, timeout: int) -> None:
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    async def generate(
        self,
        system_prompt: str,
        history: List[ChatMessage],
        user_prompt: str,
    ) -> str:
        messages = [
            {"role": message.role, "content": message.content} for message in history
        ]
        messages.append({"role": "user", "content": user_prompt})
        response = await post_json_with_retries(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            payload={
                "model": self.model,
                "max_tokens": 1600,
                "temperature": 0.1,
                "system": system_prompt,
                "messages": messages,
            },
            timeout=self.timeout,
            provider_name=self.name,
        )
        try:
            content = "".join(
                str(block.get("text", ""))
                for block in response["content"]
                if isinstance(block, dict) and block.get("type") == "text"
            )
        except (KeyError, TypeError) as exc:
            raise ProviderError("Anthropic returned an unexpected response") from exc
        if not content.strip():
            raise ProviderError("Anthropic returned an empty answer")
        return content.strip()

