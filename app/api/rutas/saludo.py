"""Endpoint de ejemplo: saluda por nombre e indica la fecha y hora."""

from datetime import datetime

from fastapi import APIRouter
from loguru import logger

from app.esquemas.saludo import RespuestaSaludo, SolicitudSaludo

FORMATO_FECHA_HORA = "%Y-%m-%d %H:%M:%S"

router = APIRouter(tags=["ejemplo"])


@router.post("/saludar")
def saludar(solicitud: SolicitudSaludo) -> RespuestaSaludo:
    """Devuelve un saludo con el nombre recibido y la fecha y hora.

    Args:
        solicitud: Cuerpo de la petición con la clave ``name``.

    Returns:
        El saludo y la fecha y hora local del servidor.
    """
    logger.info("Saludo solicitado para {}", solicitud.name)
    return RespuestaSaludo(
        message=f"Hola {solicitud.name}, un saludo",
        timestamp=datetime.now().strftime(FORMATO_FECHA_HORA),
    )
