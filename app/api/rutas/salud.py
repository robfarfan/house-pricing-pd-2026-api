"""Endpoint de salud: indica si la API está arriba."""

from fastapi import APIRouter

from app.core.config import obtener_configuracion

router = APIRouter(tags=["salud"])


@router.get("/salud")
def salud() -> dict[str, str | bool]:
    """Devuelve el estado de la API y si encuentra el archivo del modelo.

    Returns:
        Estado, versión de la API y existencia del modelo.
    """
    configuracion = obtener_configuracion()
    return {
        "estado": "ok",
        "version": configuracion.version_api,
        "modelo_disponible": configuracion.ruta_modelo.is_file(),
    }
