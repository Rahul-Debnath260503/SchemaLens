from schemalens.config import SchemaLensSettings
from schemalens.providers.anthropic import AnthropicProvider
from schemalens.providers.base import ChatProvider
from schemalens.providers.gemini import GeminiProvider
from schemalens.providers.openai_compatible import OpenAICompatibleProvider


def create_chat_provider(settings: SchemaLensSettings) -> ChatProvider:
    if settings.model_provider == "groq":
        return OpenAICompatibleProvider(
            name="groq",
            model=settings.model_name,
            api_key=settings.groq_api_key,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            timeout=settings.request_timeout,
            include_temperature=True,
        )
    if settings.model_provider == "openai":
        return OpenAICompatibleProvider(
            name="openai",
            model=settings.model_name,
            api_key=settings.openai_api_key,
            endpoint="https://api.openai.com/v1/chat/completions",
            timeout=settings.request_timeout,
            include_temperature=False,
        )
    if settings.model_provider == "gemini":
        return GeminiProvider(
            settings.model_name,
            settings.gemini_api_key,
            settings.request_timeout,
            backend=settings.gemini_backend,
            vertex_project=settings.gemini_vertex_project,
            vertex_location=settings.gemini_vertex_location,
        )
    return AnthropicProvider(
        settings.model_name,
        settings.anthropic_api_key,
        settings.request_timeout,
    )
