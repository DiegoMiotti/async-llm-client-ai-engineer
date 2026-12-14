"""Gestor y fábrica de clientes LLM asíncronos según variables de entorno."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, ClassVar

from dotenv import load_dotenv

from clients import AnthropicClient, BaseLLMClient, OpenAIClient
from schemas import ChatMessage, ModelConfig


class _ClassOrInstanceMethod:
    """Descriptor que permite invocar un método tanto en la clase como en una instancia."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self._func = func

    def __get__(self, instance: Any, owner: type[Any]) -> Callable[..., Any]:
        target = owner if instance is None else instance
        return self._func.__get__(target, type(target))


class AsyncLLMManager:
    """Fábrica y gestor de proveedores LLM basado en `LLM_PROVIDER`."""

    _PROVIDERS: ClassVar[dict[str, type[BaseLLMClient]]] = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
    }

    def __init__(self, provider: str | None = None, **kwargs: Any) -> None:
        self.client: BaseLLMClient = self.create_client(provider=provider, **kwargs)

    @classmethod
    def available_providers(cls) -> tuple[str, ...]:
        """Devuelve los identificadores de proveedores soportados."""
        return tuple(cls._PROVIDERS.keys())

    @classmethod
    def create_client(
        cls,
        provider: str | None = None,
        **kwargs: Any,
    ) -> BaseLLMClient:
        """Instancia el cliente correspondiente leyendo `LLM_PROVIDER` desde `.env`."""
        load_dotenv()

        raw_provider = provider if provider is not None else os.getenv("LLM_PROVIDER", "")
        normalized_provider = raw_provider.strip().lower()

        if not normalized_provider:
            valid = ", ".join(f"'{name}'" for name in cls._PROVIDERS)
            raise ValueError(
                "No se definió 'LLM_PROVIDER'. "
                f"Configúralo en tu archivo .env con uno de los valores válidos: {valid}."
            )

        client_cls = cls._PROVIDERS.get(normalized_provider)
        if client_cls is None:
            valid = ", ".join(f"'{name}'" for name in cls._PROVIDERS)
            raise ValueError(
                f"Proveedor LLM no soportado: '{raw_provider}'. "
                f"Opciones válidas: {valid}."
            )

        return client_cls(**kwargs)

    @_ClassOrInstanceMethod
    def get_client(
        target: Any,
        provider: str | None = None,
        **kwargs: Any,
    ) -> BaseLLMClient:
        """Obtiene el cliente activo o crea uno nuevo según el proveedor indicado."""
        if isinstance(target, AsyncLLMManager):
            if provider is None and not kwargs:
                return target.client
            return target.create_client(provider=provider, **kwargs)
        return target.create_client(provider=provider, **kwargs)

    async def generate(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> str:
        """Delega la generación completa al cliente activo."""
        return await self.client.generate(messages, config)

    async def stream(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Delega el streaming asíncrono de tokens al cliente activo."""
        async for token in self.client.stream(messages, config):
            yield token
