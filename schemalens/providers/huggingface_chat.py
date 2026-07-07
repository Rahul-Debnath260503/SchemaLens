from __future__ import annotations

from typing import List

from huggingface_hub import AsyncInferenceClient

from schemalens.errors import ProviderError
from schemalens.models import ChatMessage
from schemalens.providers.base import ChatProvider


class HuggingFaceChatProvider(ChatProvider):
    name = "huggingface"

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: int,
        *,
        max_tokens: int = 900,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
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
        client = AsyncInferenceClient(
            provider="auto",
            token=self.api_key,
            timeout=self.timeout,
        )
        try:
            response = await client.chat_completion(
                messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=0.1,
            )
            content = response.choices[0].message.content
        except Exception as exc:
            raise ProviderError(
                f"Hugging Face chat request failed: {exc}"
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("Hugging Face returned an empty chat answer")
        return content.strip()
