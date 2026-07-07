from __future__ import annotations

import asyncio
from typing import Any, List, Optional
from urllib.parse import quote

from schemalens.errors import ProviderError
from schemalens.models import ChatMessage
from schemalens.providers.base import ChatProvider
from schemalens.providers.http import post_json_with_retries


class GeminiProvider(ChatProvider):
    name = "gemini"

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: int,
        *,
        backend: str = "developer",
        vertex_project: str = "",
        vertex_location: str = "us-central1",
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.backend = backend
        self.vertex_project = vertex_project
        self.vertex_location = vertex_location
        self._credentials: Optional[Any] = None

    def _vertex_access_token(self) -> str:
        try:
            import google.auth
            from google.auth.transport.requests import Request

            if self._credentials is None:
                self._credentials, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            if not self._credentials.valid:
                self._credentials.refresh(Request())
            token = self._credentials.token
        except Exception as exc:
            raise ProviderError(
                "Vertex AI authentication failed. Check GOOGLE_APPLICATION_CREDENTIALS "
                "or Application Default Credentials."
            ) from exc
        if not token:
            raise ProviderError("Vertex AI authentication returned no access token")
        return str(token)

    async def _endpoint_and_headers(self) -> tuple[str, dict[str, str]]:
        if self.backend != "vertex":
            endpoint = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                + quote(self.model, safe="")
                + ":generateContent"
            )
            return endpoint, {
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            }

        project = quote(self.vertex_project, safe="")
        location = quote(self.vertex_location, safe="")
        model = quote(self.model, safe="")
        host = (
            "aiplatform.googleapis.com"
            if self.vertex_location == "global"
            else f"{self.vertex_location}-aiplatform.googleapis.com"
        )
        endpoint = (
            f"https://{host}/v1/projects/{project}/locations/{location}/"
            f"publishers/google/models/{model}:generateContent"
        )
        token = await asyncio.to_thread(self._vertex_access_token)
        return endpoint, {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "x-goog-user-project": self.vertex_project,
        }

    async def generate(
        self,
        system_prompt: str,
        history: List[ChatMessage],
        user_prompt: str,
    ) -> str:
        contents = [
            {
                "role": "model" if message.role == "assistant" else "user",
                "parts": [{"text": message.content}],
            }
            for message in history
        ]
        contents.append({"role": "user", "parts": [{"text": user_prompt}]})
        endpoint, headers = await self._endpoint_and_headers()
        response = await post_json_with_retries(
            endpoint,
            headers=headers,
            payload={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 1600,
                },
            },
            timeout=self.timeout,
            provider_name=self.name,
        )
        try:
            parts = response["candidates"][0]["content"]["parts"]
            content = "".join(
                str(part.get("text", "")) for part in parts if isinstance(part, dict)
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Gemini returned an unexpected response") from exc
        if not content.strip():
            raise ProviderError("Gemini returned an empty answer")
        return content.strip()
