import asyncio

from schemalens.models import ChatMessage
from schemalens.providers.gemini import GeminiProvider
from schemalens.providers.openai_compatible import OpenAICompatibleProvider


def test_openai_compatible_provider_builds_grounded_message_sequence(monkeypatch) -> None:
    captured = {}

    async def fake_post(url, *, headers, payload, timeout, provider_name):
        captured.update({"url": url, "headers": headers, "payload": payload})
        return {"choices": [{"message": {"content": "Grounded answer"}}]}

    monkeypatch.setattr(
        "schemalens.providers.openai_compatible.post_json_with_retries", fake_post
    )
    provider = OpenAICompatibleProvider(
        name="groq",
        model="test-model",
        api_key="secret",
        endpoint="https://example.test/chat",
        timeout=30,
        include_temperature=True,
    )

    answer = asyncio.run(
        provider.generate(
            "System evidence rules",
            [ChatMessage(role="user", content="Earlier question")],
            "Evidence and current question",
        )
    )

    assert answer == "Grounded answer"
    assert captured["payload"]["messages"][0]["role"] == "system"
    assert captured["payload"]["messages"][-1]["content"].startswith("Evidence")
    assert captured["headers"]["Authorization"] == "Bearer secret"


def test_gemini_provider_maps_assistant_history_to_model_role(monkeypatch) -> None:
    captured = {}

    async def fake_post(url, *, headers, payload, timeout, provider_name):
        captured["payload"] = payload
        return {"candidates": [{"content": {"parts": [{"text": "Answer"}]}}]}

    monkeypatch.setattr("schemalens.providers.gemini.post_json_with_retries", fake_post)
    provider = GeminiProvider("gemini-test", "secret", 30)

    answer = asyncio.run(
        provider.generate(
            "System",
            [ChatMessage(role="assistant", content="Prior answer")],
            "Current evidence",
        )
    )

    assert answer == "Answer"
    assert captured["payload"]["contents"][0]["role"] == "model"
    assert captured["payload"]["systemInstruction"]["parts"][0]["text"] == "System"


def test_gemini_vertex_uses_adc_bearer_token_and_regional_endpoint(monkeypatch) -> None:
    captured = {}

    async def fake_post(url, *, headers, payload, timeout, provider_name):
        captured.update({"url": url, "headers": headers, "payload": payload})
        return {"candidates": [{"content": {"parts": [{"text": "Vertex answer"}]}}]}

    monkeypatch.setattr("schemalens.providers.gemini.post_json_with_retries", fake_post)
    provider = GeminiProvider(
        "gemini-2.5-pro",
        "unused-api-key",
        30,
        backend="vertex",
        vertex_project="insurance-project",
        vertex_location="us-central1",
    )
    monkeypatch.setattr(provider, "_vertex_access_token", lambda: "adc-token")

    answer = asyncio.run(provider.generate("System", [], "Current evidence"))

    assert answer == "Vertex answer"
    assert captured["url"] == (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/"
        "insurance-project/locations/us-central1/publishers/google/models/"
        "gemini-2.5-pro:generateContent"
    )
    assert captured["headers"]["Authorization"] == "Bearer adc-token"
    assert "x-goog-api-key" not in captured["headers"]
