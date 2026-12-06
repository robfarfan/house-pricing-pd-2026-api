"""Esquemas del endpoint de ejemplo /saludar."""

from pydantic import BaseModel, ConfigDict, Field


class SolicitudSaludo(BaseModel):
    """Cuerpo de la petición a /saludar.

    Attributes:
        name: Nombre de la persona a saludar. Se quitan los espacios de
            los extremos y no puede quedar vacío.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, examples=["Roberto"])


class RespuestaSaludo(BaseModel):
    """Respuesta de /saludar.

    Attributes:
        message: Saludo con el nombre recibido.
        timestamp: Fecha y hora local del servidor, con formato
            ``AAAA-MM-DD HH:MM:SS``.
    """

    message: str = Field(examples=["Hola Roberto, un saludo"])
    timestamp: str = Field(examples=["2026-11-30 14:05:32"])
