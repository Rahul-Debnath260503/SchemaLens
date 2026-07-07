from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from schemalens.models import ChatMessage


class ChatProvider(ABC):
    name: str
    model: str

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        history: List[ChatMessage],
        user_prompt: str,
    ) -> str:
        raise NotImplementedError

