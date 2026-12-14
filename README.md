# Cliente de LLM Robusto y Asíncrono (Unified Async LLM Client)

Implementación en **Python 3.12** de una capa unificada y no bloqueante para interactuar con modelos de **OpenAI** y **Anthropic**, con validación estricta mediante **Pydantic**, soporte para generación completa y **streaming** token a token, intercambio dinámico de proveedor vía `.env` y manejo resiliente de errores de red y límites de tasa (*rate limit*).

## Estructura del proyecto

- `schemas.py`: Modelos Pydantic (`ChatMessage` y `ModelConfig`) para validar roles, contenido no vacío, temperatura (`0.0` a `2.0`, con alias `temperatura`) y `max_tokens` (`> 0`).
- `clients.py`: Clase abstracta `BaseLLMClient` y sus implementaciones asíncronas `OpenAIClient` (`AsyncOpenAI`) y `AnthropicClient` (`AsyncAnthropic`), con `generate()`, `stream()` y reintentos no bloqueantes con backoff exponencial.
- `manager.py`: Fábrica `AsyncLLMManager` que lee `LLM_PROVIDER` desde `.env` (`openai` o `anthropic`) e instancia el cliente correspondiente bajo la interfaz común `BaseLLMClient`.
- `main.py`: Script de validación que carga `.env` y consulta *"¿Qué es la entropía?"* tanto en modo normal (`generate`) como en modo streaming (`stream`).
- `test_clients.py`: Suite de pruebas unitarias (`unittest.IsolatedAsyncioTestCase`) que valida esquemas, selección de proveedor, compatibilidad entre SDKs, streaming, reintentos, errores controlados y ausencia de llamadas bloqueantes.
- `.env.example`: Plantilla con las variables de entorno requeridas.
- `requirements.txt`: Dependencias principales del proyecto.

---

## Requisitos e instalación

Se requiere **Python 3.12**.

### Windows (PowerShell)

```powershell
# 1. Crear el entorno virtual con Python 3.12
py -3.12 -m venv .venv

# 2. Activar el entorno virtual (opcional si usás la ruta directa a .\.venv\Scripts\python.exe)
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS (Bash/Zsh)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Variables de entorno

Copia `.env.example` a `.env` y completa tus credenciales:

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS (Bash/Zsh):**

```bash
cp .env.example .env
```

Variables soportadas en `.env`:

| Variable | Obligatoria | Descripción | Valor de ejemplo |
| :--- | :--- | :--- | :--- |
| `LLM_PROVIDER` | Sí | Proveedor activo (`openai` o `anthropic`). | `openai` |
| `OPENAI_API_KEY` | Si `LLM_PROVIDER=openai` | API key de OpenAI. | `sk-proj-...` |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic` | API key de Anthropic. | `sk-ant-...` |
| `OPENAI_MODEL` | No | Modelo por defecto para `OpenAIClient`. | `gpt-6-luna` |
| `ANTHROPIC_MODEL` | No | Modelo por defecto para `AnthropicClient`. | `claude-haiku-5-5` |

Para cambiar de proveedor sin tocar el código, modifica `LLM_PROVIDER=anthropic` (u `openai`) en `.env`.

---

## Cómo ejecutar

### Script de validación (`main.py`)

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe main.py
```

**Linux / macOS (Bash/Zsh):**

```bash
.venv/bin/python main.py
```

El script:
1. Carga el archivo `.env` mediante `python-dotenv`.
2. Obtiene el cliente activo desde `AsyncLLMManager.get_client()`.
3. Envía la pregunta `"¿Qué es la entropía?"` usando `ChatMessage` y `ModelConfig`.
4. Imprime la respuesta completa usando `await client.generate(...)` y luego la respuesta token a token usando `async for token in client.stream(...)`.

### Pruebas unitarias (`test_clients.py`)

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_clients.py
```

**Linux / macOS (Bash/Zsh):**

```bash
.venv/bin/python -m unittest -v test_clients.py
```

---

## Decisiones de diseño

- **Asincronía real sin bloqueo del Event Loop**: Se utilizan exclusivamente `AsyncOpenAI`, `AsyncAnthropic` y `await asyncio.sleep(...)` para backoff entre reintentos (nunca `time.sleep` ni clientes síncronos).
- **Interfaz homogénea entre proveedores**: `AnthropicClient` extrae automáticamente los mensajes con `role="system"` al parámetro superior `system` de la API de Messages y omite `temperature` para mantener compatibilidad con modelos recientes como `claude-haiku-5-5` (mientras `ModelConfig` continúa validando `temperature` entre `0.0` y `2.0`), preservando la misma interfaz `BaseLLMClient` que `OpenAIClient`.
- **Resiliencia ante errores y streaming seguro**: Los errores de autenticación (`401`), permisos (`403`), límite de tasa (`429`), timeout y red se capturan y devuelven mensajes controlados sin interrumpir el loop principal. En `stream()`, solo se reintenta si todavía no se emitió ningún token para evitar duplicar texto parcial.
