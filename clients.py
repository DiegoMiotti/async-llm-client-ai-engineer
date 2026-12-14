"""Clientes asíncronos unificados para proveedores de LLM (OpenAI y Anthropic)."""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

import anthropic
import openai
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

try:
    import httpx2 as httpx_client_lib
except ImportError:  # pragma: no cover - respaldo si se usa httpx estándar
    import httpx as httpx_client_lib  # type: ignore[import-not-found, no-redef]

from schemas import ChatMessage, ModelConfig

_HTTP_ERRORS: tuple[type[BaseException], ...] = (
    httpx_client_lib.HTTPError,
    OSError,
)


def _classify_provider_error(
    exc: BaseException,
    *,
    provider: str,
    env_var: str,
    rate_limit_types: tuple[type[BaseException], ...],
    timeout_types: tuple[type[BaseException], ...],
    connection_types: tuple[type[BaseException], ...],
    auth_types: tuple[type[BaseException], ...],
    permission_types: tuple[type[BaseException], ...],
    server_types: tuple[type[BaseException], ...],
    status_types: tuple[type[BaseException], ...],
    base_sdk_types: tuple[type[BaseException], ...],
) -> tuple[bool, str]:
    """Clasifica una excepción de red o SDK y devuelve `(es_reintentable, mensaje_controlado)`."""
    if isinstance(exc, auth_types):
        return (
            False,
            (
                f"[Error de autenticación - {provider}] API Key inválida o no configurada. "
                f"Verifica {env_var} en .env."
            ),
        )

    if isinstance(exc, permission_types):
        return (
            False,
            f"[Error de permisos - {provider}] Acceso denegado para este recurso o modelo: {exc}",
        )

    if isinstance(exc, rate_limit_types):
        error_text = str(exc).lower()
        is_hard_quota = "insufficient_quota" in error_text
        return (
            not is_hard_quota,
            (
                f"[Error de límite de tasa - {provider}] "
                f"Se alcanzó el límite de peticiones o cuota (429): {exc}"
            ),
        )

    if isinstance(exc, timeout_types):
        return (
            True,
            (
                f"[Error de red/timeout - {provider}] "
                f"Tiempo de espera agotado al contactar a {provider}: {exc}"
            ),
        )

    if isinstance(exc, connection_types):
        return (
            True,
            f"[Error de red - {provider}] Fallo de conexión con la API de {provider}: {exc}",
        )

    if isinstance(exc, server_types):
        return (
            True,
            f"[Error del servidor - {provider}] Servicio temporalmente no disponible: {exc}",
        )

    if isinstance(exc, (*status_types, *base_sdk_types)):
        return False, f"[Error de API - {provider}] {exc}"

    return False, f"[Error inesperado - {provider}] {exc}"


class BaseLLMClient(ABC):
    """Interfaz base abstracta y asíncrona para clientes de LLM."""

    provider_name: str = "LLM"
    api_key_env_var: str = ""

    def __init__(
        self,
        model: str,
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
    ) -> None:
        self.model = model
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)

    def _prepare_request(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> tuple[list[ChatMessage], ModelConfig]:
        """Valida y normaliza mensajes y configuración usando los esquemas Pydantic."""
        if isinstance(messages, str):
            validated_messages = [ChatMessage(role="user", content=messages)]
        else:
            validated_messages = [
                msg if isinstance(msg, ChatMessage) else ChatMessage.model_validate(msg)
                for msg in messages
            ]

        if not validated_messages:
            raise ValueError("Se requiere al menos un mensaje para invocar al modelo.")

        if config is None:
            validated_config = ModelConfig()
        elif isinstance(config, ModelConfig):
            validated_config = config
        else:
            validated_config = ModelConfig.model_validate(config)

        return validated_messages, validated_config

    def _missing_credentials_message(self) -> str:
        """Devuelve un mensaje estructurado cuando falta la credencial del proveedor."""
        return (
            f"[Error de autenticación - {self.provider_name}] "
            f"API Key inválida o no configurada. Verifica {self.api_key_env_var} en .env."
        )

    async def _run_with_retries(
        self,
        operation: Callable[[], Awaitable[str]],
        classifier: Callable[[BaseException], tuple[bool, str]],
    ) -> str:
        """Ejecuta una llamada asíncrona con backoff exponencial no bloqueante."""
        for attempt in range(self.max_retries + 1):
            try:
                return await operation()
            except Exception as exc:  # noqa: BLE001
                retryable, message = classifier(exc)
                if retryable and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_base_delay * (2**attempt))
                    continue
                return message
        return f"[Error inesperado - {self.provider_name}] No se pudo completar la solicitud."

    async def _stream_with_retries(
        self,
        stream_factory: Callable[[], AsyncIterator[str]],
        classifier: Callable[[BaseException], tuple[bool, str]],
    ) -> AsyncIterator[str]:
        """Itera un stream asíncrono con reintentos solo antes del primer token emitido."""
        for attempt in range(self.max_retries + 1):
            yielded_any = False
            try:
                async for token in stream_factory():
                    if token:
                        yielded_any = True
                        yield token
                return
            except Exception as exc:  # noqa: BLE001
                retryable, message = classifier(exc)
                if retryable and not yielded_any and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_base_delay * (2**attempt))
                    continue
                yield f"\n{message}" if yielded_any else message
                return

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> str:
        """Genera una respuesta completa de forma asíncrona."""

    @abstractmethod
    async def stream(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Emite fragmentos de texto a medida que llegan del proveedor."""
        if False:  # pragma: no cover - indica a Python/type checkers que es AsyncIterator
            yield ""


class OpenAIClient(BaseLLMClient):
    """Cliente asíncrono para la API de OpenAI usando `AsyncOpenAI`."""

    provider_name = "OpenAI"
    api_key_env_var = "OPENAI_API_KEY"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
        timeout: float = 30.0,
    ) -> None:
        resolved_model = model or os.getenv("OPENAI_MODEL") or "gpt-6-luna"
        super().__init__(
            model=resolved_model,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
        )
        resolved_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        try:
            self.client: AsyncOpenAI | None = AsyncOpenAI(
                api_key=resolved_key,
                max_retries=0,
                timeout=timeout,
            )
        except openai.OpenAIError:
            self.client = None

    def _classify_error(self, exc: BaseException) -> tuple[bool, str]:
        return _classify_provider_error(
            exc,
            provider=self.provider_name,
            env_var=self.api_key_env_var,
            rate_limit_types=(openai.RateLimitError,),
            timeout_types=(openai.APITimeoutError, TimeoutError),
            connection_types=(openai.APIConnectionError, *_HTTP_ERRORS),
            auth_types=(openai.AuthenticationError,),
            permission_types=(openai.PermissionDeniedError,),
            server_types=(openai.InternalServerError,),
            status_types=(openai.APIStatusError,),
            base_sdk_types=(openai.OpenAIError,),
        )

    def _build_payload(
        self,
        validated_messages: list[ChatMessage],
        validated_config: ModelConfig,
    ) -> tuple[str, list[ChatCompletionMessageParam], ModelConfig]:
        target_model = validated_config.model or self.model
        payload_messages: list[ChatCompletionMessageParam] = []
        for msg in validated_messages:
            if msg.role == "system":
                payload_messages.append({"role": "system", "content": msg.content})
            elif msg.role == "user":
                payload_messages.append({"role": "user", "content": msg.content})
            else:
                payload_messages.append({"role": "assistant", "content": msg.content})
        return target_model, payload_messages, validated_config

    async def generate(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> str:
        validated_messages, validated_config = self._prepare_request(messages, config)
        if self.client is None:
            return self._missing_credentials_message()

        target_model, payload_messages, cfg = self._build_payload(
            validated_messages, validated_config
        )
        client = self.client

        async def _call() -> str:
            response = await client.chat.completions.create(
                model=target_model,
                messages=payload_messages,
                temperature=cfg.temperature,
                max_completion_tokens=cfg.max_tokens,
                stream=False,
            )
            if not response.choices:
                return ""
            return response.choices[0].message.content or ""

        return await self._run_with_retries(_call, self._classify_error)

    async def stream(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        validated_messages, validated_config = self._prepare_request(messages, config)
        if self.client is None:
            yield self._missing_credentials_message()
            return

        target_model, payload_messages, cfg = self._build_payload(
            validated_messages, validated_config
        )
        client = self.client

        async def _iter_tokens() -> AsyncIterator[str]:
            stream_resp = await client.chat.completions.create(
                model=target_model,
                messages=payload_messages,
                temperature=cfg.temperature,
                max_completion_tokens=cfg.max_tokens,
                stream=True,
            )
            try:
                async for chunk in stream_resp:
                    if not chunk.choices:
                        continue
                    delta_content = chunk.choices[0].delta.content
                    if delta_content:
                        yield delta_content
            finally:
                close_fn = getattr(stream_resp, "close", None)
                if callable(close_fn):
                    close_result = close_fn()
                    if asyncio.iscoroutine(close_result):
                        await close_result

        async for token in self._stream_with_retries(_iter_tokens, self._classify_error):
            yield token


class AnthropicClient(BaseLLMClient):
    """Cliente asíncrono para la API de Anthropic usando `AsyncAnthropic`."""

    provider_name = "Anthropic"
    api_key_env_var = "ANTHROPIC_API_KEY"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
        timeout: float = 30.0,
    ) -> None:
        resolved_model = model or os.getenv("ANTHROPIC_MODEL") or "claude-haiku-5-5"
        super().__init__(
            model=resolved_model,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
        )
        resolved_key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY")
        try:
            self.client: AsyncAnthropic | None = AsyncAnthropic(
                api_key=resolved_key,
                max_retries=0,
                timeout=timeout,
            )
        except (anthropic.AnthropicError, TypeError, RuntimeError):
            self.client = None

    def _has_missing_credentials(self) -> bool:
        if self.client is None:
            return True
        if isinstance(self.client, AsyncAnthropic):
            return (
                getattr(self.client, "api_key", None) is None
                and getattr(self.client, "auth_token", None) is None
            )
        return False

    def _classify_error(self, exc: BaseException) -> tuple[bool, str]:
        return _classify_provider_error(
            exc,
            provider=self.provider_name,
            env_var=self.api_key_env_var,
            rate_limit_types=(anthropic.RateLimitError,),
            timeout_types=(anthropic.APITimeoutError, TimeoutError),
            connection_types=(anthropic.APIConnectionError, *_HTTP_ERRORS),
            auth_types=(anthropic.AuthenticationError,),
            permission_types=(anthropic.PermissionDeniedError,),
            server_types=(anthropic.InternalServerError,),
            status_types=(anthropic.APIStatusError,),
            base_sdk_types=(anthropic.AnthropicError,),
        )

    def _build_payload(
        self,
        validated_messages: list[ChatMessage],
        validated_config: ModelConfig,
    ) -> tuple[str, list[MessageParam], str | None, int]:
        """Adapta mensajes `system` y omite `temperature` por compatibilidad con Anthropic."""
        system_parts = [msg.content for msg in validated_messages if msg.role == "system"]
        chat_messages: list[MessageParam] = []
        for msg in validated_messages:
            if msg.role == "user":
                chat_messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                chat_messages.append({"role": "assistant", "content": msg.content})
        if not chat_messages:
            raise ValueError(
                "Se requiere al menos un mensaje con rol 'user' o 'assistant' para Anthropic."
            )

        target_model = validated_config.model or self.model
        system_prompt = "\n\n".join(system_parts) if system_parts else None
        return (
            target_model,
            chat_messages,
            system_prompt,
            validated_config.max_tokens,
        )

    async def generate(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> str:
        validated_messages, validated_config = self._prepare_request(messages, config)
        target_model, chat_messages, system_prompt, max_tokens = self._build_payload(
            validated_messages, validated_config
        )
        if self._has_missing_credentials():
            return self._missing_credentials_message()

        client = self.client
        assert client is not None

        async def _call() -> str:
            # Modelos actuales de Anthropic (p. ej. claude-haiku-5-5) rechazan `temperature` (HTTP 400);
            # ModelConfig sigue validando `temperature` en [0.0, 2.0] para la interfaz común.
            if system_prompt is not None:
                response = await client.messages.create(
                    model=target_model,
                    max_tokens=max_tokens,
                    messages=chat_messages,
                    system=system_prompt,
                )
            else:
                response = await client.messages.create(
                    model=target_model,
                    max_tokens=max_tokens,
                    messages=chat_messages,
                )
            parts = [
                text
                for block in response.content
                if isinstance((text := getattr(block, "text", None)), str)
            ]
            return "".join(parts)

        return await self._run_with_retries(_call, self._classify_error)

    async def stream(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]] | str,
        config: ModelConfig | dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        validated_messages, validated_config = self._prepare_request(messages, config)
        target_model, chat_messages, system_prompt, max_tokens = self._build_payload(
            validated_messages, validated_config
        )
        if self._has_missing_credentials():
            yield self._missing_credentials_message()
            return

        client = self.client
        assert client is not None

        async def _iter_tokens() -> AsyncIterator[str]:
            stream_ctx = (
                client.messages.stream(
                    model=target_model,
                    max_tokens=max_tokens,
                    messages=chat_messages,
                    system=system_prompt,
                )
                if system_prompt is not None
                else client.messages.stream(
                    model=target_model,
                    max_tokens=max_tokens,
                    messages=chat_messages,
                )
            )
            async with stream_ctx as stream_resp:
                async for text in stream_resp.text_stream:
                    if text:
                        yield text

        async for token in self._stream_with_retries(_iter_tokens, self._classify_error):
            yield token
