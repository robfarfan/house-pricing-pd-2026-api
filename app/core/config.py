"""Configuración de la API de House Pricing.

Los valores por defecto apuntan a los archivos del propio repositorio.
Cada uno se puede cambiar con una variable de entorno o en un archivo
``.env`` en la raíz (ver ``.env.example``).
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]


class Configuracion(BaseSettings):
    """Parámetros de la API, leídos del entorno o de ``.env``.

    Attributes:
        nombre_api: Título que muestra la documentación de OpenAPI.
        version_api: Versión de la API.
        ruta_modelo: Ruta del pipeline de inferencia (``.joblib``).
        ruta_configuracion: Ruta de ``pipeline_config.yaml``.
        ruta_log: Ruta del archivo de log.
        nivel_log: Nivel mínimo de los mensajes de log.
        maximo_filas_lote: Filas máximas por solicitud en
            ``/predict_multiple_rows``.
    """

    model_config = SettingsConfigDict(
        env_file=RAIZ_PROYECTO / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nombre_api: str = "House Pricing API"
    version_api: str = "0.1.0"
    ruta_modelo: Path = (
        RAIZ_PROYECTO / "models" / "pipeline_inferencia.joblib"
    )
    ruta_configuracion: Path = (
        RAIZ_PROYECTO / "config" / "pipeline_config.yaml"
    )
    ruta_log: Path = RAIZ_PROYECTO / "logs" / "api.log"
    nivel_log: str = "INFO"
    maximo_filas_lote: int = Field(default=1000, ge=1)


@lru_cache(maxsize=1)
def obtener_configuracion() -> Configuracion:
    """Devuelve la configuración, creada una sola vez.

    Returns:
        La instancia compartida de ``Configuracion``.
    """
    return Configuracion()
