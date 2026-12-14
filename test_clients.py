"""Pruebas unitarias asíncronas para esquemas, clientes, manager y manejo de errores."""

from __future__ import annotations

import ast
import os
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Self
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import httpx2
import openai
from pydantic import ValidationError

from clients import AnthropicClient, BaseLLMClient, OpenAIClient
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

PROJECT_ROOT = Path(__file__).resolve().parent


def _make_httpx_request(url: str = "https://api.example.com/v1/test") -> httpx2.Request:
    return httpx2.Request("POST", url)


def _make_httpx_response(
    status_code: int,
    url: str = "https://api.example.com/v1/test",
) -> httpx2.Response:
    return httpx2.Response(status_code=status_code, request=_make_httpx_request(url))


async def _async_iter_from(items: Sequence[object]):
    for item in items:
        yield item


async def _failing_async_iter(items: Sequence[object], exc: BaseException):
    for item in items:
        yield item
    raise exc


class _AnthropicStreamContext:
    """Context manager asíncrono simulado para `client.messages.stream(...)`."""

    def __init__(self, tokens: list[str], error: BaseException | None = None) -> None:
        self._tokens = tokens
        self._error = error

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False

    @property
    def text_stream(self):
        if self._error is not None:
            return _failing_async_iter(self._tokens, self._error)
        return _async_iter_from(self._tokens)


class TestSchemas(unittest.TestCase):
    """Validación de los modelos Pydantic `ChatMessage` y `ModelConfig`."""

    def test_chat_message_valid_roles(self) -> None:
        for role in ("system", "user", "assistant"):
            msg = ChatMessage(role=role, content="Contenido válido")  # type: ignore[arg-type]
            self.assertEqual(msg.role, role)
            self.assertEqual(msg.content, "Contenido válido")

    def test_chat_message_rejects_invalid_role_and_blank_content(self) -> None:
        with self.assertRaises(ValidationError):
            ChatMessage(role="tool", content="Hola")  # type: ignore[arg-type]

        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="")

        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="   \n\t  ")

        with self.assertRaises(ValidationError):
            ChatMessage(role="user", content="Hola", extra_field=123)  # type: ignore[call-arg]

    def test_model_config_bounds_and_alias(self) -> None:
        cfg_default = ModelConfig()
        self.assertEqual(cfg_default.temperature, 0.7)
        self.assertEqual(cfg_default.temperatura, 0.7)
        self.assertEqual(cfg_default.max_tokens, 512)

        cfg_alias = ModelConfig(temperatura=1.8, max_tokens=100)  # type: ignore[call-arg]
        self.assertEqual(cfg_alias.temperature, 1.8)
        self.assertEqual(cfg_alias.temperatura, 1.8)

        cfg_min = ModelConfig(temperature=0.0, max_tokens=1)
        self.assertEqual(cfg_min.temperature, 0.0)
        cfg_max = ModelConfig(temperature=2.0, max_tokens=4096)
        self.assertEqual(cfg_max.temperature, 2.0)

        for invalid_kwargs in (
            {"temperature": -0.1},
            {"temperature": 2.1},
            {"max_tokens": 0},
            {"max_tokens": -5},
        ):
            with self.assertRaises(ValidationError):
                ModelConfig(**invalid_kwargs)  # type: ignore[arg-type]


class TestBaseAndManager(unittest.IsolatedAsyncioTestCase):
    """Pruebas de la clase abstracta `BaseLLMClient` y la fábrica `AsyncLLMManager`."""

    def test_base_client_cannot_be_instantiated(self) -> None:
        with self.assertRaises(TypeError):
            BaseLLMClient(model="demo")  # type: ignore[abstract]

    def test_manager_selects_openai_and_anthropic(self) -> None:
        with (
            patch("manager.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"},
                clear=True,
            ),
        ):
            client = AsyncLLMManager.get_client()
            self.assertIsInstance(client, OpenAIClient)

            manager = AsyncLLMManager()
            self.assertIsInstance(manager.get_client(), OpenAIClient)

        with (
            patch("manager.load_dotenv"),
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "  AnThRoPiC  ", "ANTHROPIC_API_KEY": "sk-ant-test"},
                clear=True,
            ),
        ):
            client = AsyncLLMManager.get_client()
            self.assertIsInstance(client, AnthropicClient)

            manager = AsyncLLMManager()
            self.assertIsInstance(manager.get_client(), AnthropicClient)

    def test_manager_raises_on_missing_or_invalid_provider(self) -> None:
        with (
            patch("manager.load_dotenv"),
            patch.dict(os.environ, {}, clear=True),
            self.assertRaises(ValueError) as ctx_missing,
        ):
            AsyncLLMManager.get_client()
        self.assertIn("LLM_PROVIDER", str(ctx_missing.exception))

        with (
            patch("manager.load_dotenv"),
            patch.dict(os.environ, {"LLM_PROVIDER": "cohere"}, clear=True),
            self.assertRaises(ValueError) as ctx_invalid,
        ):
            AsyncLLMManager.get_client()
        self.assertIn("cohere", str(ctx_invalid.exception))


class TestOpenAIClient(unittest.IsolatedAsyncioTestCase):
    """Pruebas asíncronas para `OpenAIClient` (normal, streaming, reintentos y errores)."""

    def _build_client_with_mock_sdk(
        self,
        *,
        max_retries: int = 2,
    ) -> tuple[OpenAIClient, AsyncMock]:
        create_mock = AsyncMock()
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create = create_mock
        with patch("clients.AsyncOpenAI", return_value=mock_sdk):
            client = OpenAIClient(
                api_key="sk-test",
                model="gpt-6-luna",
                max_retries=max_retries,
                retry_base_delay=0.0,
            )
        return client, create_mock

    async def test_generate_success(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk()
        create_mock.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="La entropía mide el desorden."))]
        )

        result = await client.generate(
            [ChatMessage(role="user", content="¿Qué es la entropía?")],
            ModelConfig(temperature=0.3, max_tokens=200),
        )
        self.assertEqual(result, "La entropía mide el desorden.")
        create_mock.assert_awaited_once_with(
            model="gpt-6-luna",
            messages=[{"role": "user", "content": "¿Qué es la entropía?"}],
            temperature=0.3,
            max_completion_tokens=200,
            stream=False,
        )

    async def test_stream_success(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk()
        chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="La "))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="entropía."))]),
        ]
        create_mock.return_value = _async_iter_from(chunks)

        collected: list[str] = []
        async for token in client.stream("¿Qué es la entropía?"):
            collected.append(token)

        self.assertEqual("".join(collected), "La entropía.")

    async def test_rate_limit_retries_and_recovers(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk(max_retries=2)
        rate_err = openai.RateLimitError(
            "Too many requests",
            response=_make_httpx_response(429),
            body=None,
        )
        ok_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recuperado tras reintento"))]
        )
        create_mock.side_effect = [rate_err, ok_response]

        with patch("clients.asyncio.sleep", new_callable=AsyncMock) as sleep_mock:
            result = await client.generate("Hola")

        self.assertEqual(result, "Recuperado tras reintento")
        self.assertEqual(create_mock.await_count, 2)
        sleep_mock.assert_awaited_once_with(0.0)

    async def test_rate_limit_exhausted_returns_controlled_error(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk(max_retries=1)
        rate_err = openai.RateLimitError(
            "Rate limit exceeded",
            response=_make_httpx_response(429),
            body=None,
        )
        create_mock.side_effect = [rate_err, rate_err]

        with patch("clients.asyncio.sleep", new_callable=AsyncMock):
            result = await client.generate("Hola")

        self.assertIn("límite de tasa", result)
        self.assertIn("OpenAI", result)
        self.assertEqual(create_mock.await_count, 2)

    async def test_insufficient_quota_does_not_retry(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk(max_retries=2)
        quota_err = openai.RateLimitError(
            "Error code: 429 - {'error': {'code': 'insufficient_quota'}}",
            response=_make_httpx_response(429),
            body=None,
        )
        create_mock.side_effect = quota_err

        result = await client.generate("Hola")
        self.assertIn("límite de tasa", result)
        self.assertEqual(create_mock.await_count, 1)

    async def test_authentication_error_no_retry_and_stream_error(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk(max_retries=2)
        auth_err = openai.AuthenticationError(
            "Invalid API key",
            response=_make_httpx_response(401),
            body=None,
        )
        create_mock.side_effect = auth_err

        res_gen = await client.generate("Hola")
        self.assertIn("autenticación", res_gen)
        self.assertEqual(create_mock.await_count, 1)

        tokens = [tok async for tok in client.stream("Hola")]
        self.assertEqual(len(tokens), 1)
        self.assertIn("autenticación", tokens[0])

    async def test_connection_and_timeout_errors_controlled(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk(max_retries=1)
        conn_err = openai.APIConnectionError(request=_make_httpx_request())
        create_mock.side_effect = [conn_err, conn_err]

        with patch("clients.asyncio.sleep", new_callable=AsyncMock):
            res_conn = await client.generate("Hola")
        self.assertIn("Error de red", res_conn)

        timeout_err = openai.APITimeoutError(request=_make_httpx_request())
        create_mock.side_effect = [timeout_err, timeout_err]
        with patch("clients.asyncio.sleep", new_callable=AsyncMock):
            tokens = [tok async for tok in client.stream("Hola")]
        self.assertIn("timeout", tokens[0].lower())

    async def test_stream_partial_failure_does_not_duplicate_tokens(self) -> None:
        client, create_mock = self._build_client_with_mock_sdk(max_retries=2)
        conn_err = openai.APIConnectionError(request=_make_httpx_request())
        first_chunk = SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Parte 1"))]
        )
        create_mock.return_value = _failing_async_iter([first_chunk], conn_err)

        tokens = [tok async for tok in client.stream("Hola")]
        joined = "".join(tokens)
        self.assertEqual(joined.count("Parte 1"), 1)
        self.assertIn("Error de red", joined)
        self.assertEqual(create_mock.await_count, 1)

    async def test_missing_api_key_handled_cleanly(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            client = OpenAIClient()
            res = await client.generate("Hola")
            stream_res = [t async for t in client.stream("Hola")]
        self.assertIn("OPENAI_API_KEY", res)
        self.assertIn("OPENAI_API_KEY", stream_res[0])


class TestAnthropicClient(unittest.IsolatedAsyncioTestCase):
    """Pruebas asíncronas para `AnthropicClient` (normal, streaming, system y errores)."""

    def _build_client_with_mock_sdk(
        self,
        *,
        max_retries: int = 2,
    ) -> tuple[AnthropicClient, AsyncMock, MagicMock]:
        create_mock = AsyncMock()
        stream_mock = MagicMock()
        mock_sdk = MagicMock()
        mock_sdk.messages.create = create_mock
        mock_sdk.messages.stream = stream_mock
        with patch("clients.AsyncAnthropic", return_value=mock_sdk):
            client = AnthropicClient(
                api_key="sk-ant-test",
                model="claude-haiku-5-5",
                max_retries=max_retries,
                retry_base_delay=0.0,
            )
        return client, create_mock, stream_mock

    async def test_generate_extracts_system_and_omits_temperature(self) -> None:
        client, create_mock, _ = self._build_client_with_mock_sdk()
        create_mock.return_value = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Respuesta de Claude.")]
        )

        messages = [
            ChatMessage(role="system", content="Instrucción 1"),
            ChatMessage(role="system", content="Instrucción 2"),
            ChatMessage(role="user", content="¿Qué es la entropía?"),
        ]
        result = await client.generate(messages, ModelConfig(temperature=1.7, max_tokens=150))

        self.assertEqual(result, "Respuesta de Claude.")
        create_mock.assert_awaited_once_with(
            model="claude-haiku-5-5",
            max_tokens=150,
            messages=[{"role": "user", "content": "¿Qué es la entropía?"}],
            system="Instrucción 1\n\nInstrucción 2",
        )

    async def test_generate_requires_non_system_message(self) -> None:
        client, _, _ = self._build_client_with_mock_sdk()
        with self.assertRaises(ValueError):
            await client.generate([ChatMessage(role="system", content="Solo sistema")])

    async def test_stream_success(self) -> None:
        client, _, stream_mock = self._build_client_with_mock_sdk()
        stream_mock.return_value = _AnthropicStreamContext(["Entropía ", "termodinámica."])

        tokens = [tok async for tok in client.stream("¿Qué es la entropía?")]
        self.assertEqual("".join(tokens), "Entropía termodinámica.")

    async def test_rate_limit_retry_and_error_handling(self) -> None:
        client, create_mock, stream_mock = self._build_client_with_mock_sdk(max_retries=1)
        rate_err = anthropic.RateLimitError(
            "Rate limited",
            response=_make_httpx_response(429),
            body=None,
        )
        create_mock.side_effect = [
            rate_err,
            SimpleNamespace(content=[SimpleNamespace(type="text", text="OK tras retry")]),
        ]

        with patch("clients.asyncio.sleep", new_callable=AsyncMock):
            res = await client.generate("Hola")
        self.assertEqual(res, "OK tras retry")

        auth_err = anthropic.AuthenticationError(
            "Bad key",
            response=_make_httpx_response(401),
            body=None,
        )
        stream_mock.return_value = _AnthropicStreamContext([], error=auth_err)
        tokens = [tok async for tok in client.stream("Hola")]
        self.assertIn("autenticación", tokens[0])
        self.assertIn("Anthropic", tokens[0])

    async def test_missing_api_key_handled_cleanly(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            client = AnthropicClient()
            res = await client.generate("Hola")
            stream_res = [t async for t in client.stream("Hola")]
        self.assertIn("ANTHROPIC_API_KEY", res)
        self.assertIn("ANTHROPIC_API_KEY", stream_res[0])


class TestNonBlockingCompliance(unittest.TestCase):
    """Verifica mediante AST que no haya llamadas síncronas bloqueantes en el proyecto."""

    def test_no_blocking_sleep_or_sync_sdk_clients(self) -> None:
        for filename in ("clients.py", "manager.py", "main.py"):
            source = (PROJECT_ROOT / filename).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=filename)

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "time"
                        and node.func.attr == "sleep"
                    ):
                        self.fail(f"Se encontró llamada bloqueante time.sleep en {filename}")
                    if isinstance(node.func, ast.Name) and node.func.id in {
                        "OpenAI",
                        "Anthropic",
                    }:
                        self.fail(f"Se encontró cliente síncrono {node.func.id} en {filename}")


if __name__ == "__main__":
    unittest.main()
