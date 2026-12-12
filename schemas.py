"""Esquemas de validación Pydantic para mensajes y configuración del cliente LLM."""

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

RoleType = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Mensaje estructurado de conversación para un modelo de lenguaje."""

    model_config = ConfigDict(extra="forbid")

    role: RoleType = Field(
        ...,
        description="Rol del mensaje: 'system', 'user' o 'assistant'.",
    )
    content: str = Field(
        ...,
        min_length=1,
        description="Contenido textual del mensaje.",
    )

    @field_validator("content")
    @classmethod
    def validate_non_blank_content(cls, value: str) -> str:
        """Rechaza mensajes cuyo contenido contenga únicamente espacios en blanco."""
        if not value.strip():
            raise ValueError(
                "El contenido del mensaje no puede estar vacío ni contener solo espacios."
            )
        return value


class ModelConfig(BaseModel):
    """Configuración de generación validada para los clientes de LLM."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        validation_alias=AliasChoices("temperature", "temperatura"),
        description="Temperatura de muestreo entre 0.0 y 2.0.",
    )
    max_tokens: int = Field(
        default=512,
        gt=0,
        description="Máximo de tokens de salida (mayor que 0).",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        description="Modelo opcional para sobrescribir el modelo por defecto del cliente.",
    )

    @property
    def temperatura(self) -> float:
        """Alias de lectura en español para `temperature`."""
        return self.temperature
