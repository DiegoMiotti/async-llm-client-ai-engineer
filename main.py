"""Script de validación para el cliente LLM unificado y asíncrono."""

from __future__ import annotations

import asyncio
import sys
import time

from dotenv import load_dotenv

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


async def main() -> None:
    """Ejecuta una consulta de prueba en modo normal y en modo streaming."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv()

    try:
        client = AsyncLLMManager.get_client()
    except ValueError as exc:
        print(f"[Error de configuración] {exc}")
        print(
            "Copia .env.example a .env y define LLM_PROVIDER ('openai' o 'anthropic') "
            "junto con la API key correspondiente."
        )
        return

    messages = [
        ChatMessage(
            role="system",
            content="Eres un asistente técnico claro, preciso y conciso.",
        ),
        ChatMessage(
            role="user",
            content="¿Qué es la entropía?",
        ),
    ]
    config = ModelConfig(temperature=0.3, max_tokens=300)

    print(f"Proveedor activo: {client.provider_name} | Modelo: {client.model}")

    print("\n=== Modo Normal (generate) ===")
    start_normal = time.perf_counter()
    response = await client.generate(messages, config)
    elapsed_normal = time.perf_counter() - start_normal
    print(response)
    print(f"\n[Tiempo total modo normal: {elapsed_normal:.2f}s]")

    print("\n=== Modo Streaming (stream) ===")
    start_stream = time.perf_counter()
    async for token in client.stream(messages, config):
        print(token, end="", flush=True)
    elapsed_stream = time.perf_counter() - start_stream
    print(f"\n\n[Tiempo total modo streaming: {elapsed_stream:.2f}s]")


if __name__ == "__main__":
    asyncio.run(main())
