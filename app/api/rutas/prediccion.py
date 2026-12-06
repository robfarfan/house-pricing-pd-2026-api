"""Endpoint de predicción individual del precio de una casa."""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger

from app.esquemas.prediccion import RegistroCasa, RespuestaPrediccion
from app.servicios.prediccion import (
    ErrorPrediccion,
    ModeloNoDisponible,
    ServicioPrediccion,
    obtener_servicio_prediccion,
)

FORMATO_FECHA_HORA = "%Y-%m-%d %H:%M:%S"

router = APIRouter(tags=["prediccion"])


def servicio_disponible() -> ServicioPrediccion:
    """Entrega el servicio de predicción para inyectarlo en las rutas.

    Returns:
        El servicio con el pipeline ya cargado.

    Raises:
        HTTPException: 503 si el modelo no se pudo cargar.
    """
    try:
        return obtener_servicio_prediccion()
    except ModeloNoDisponible as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo no está disponible",
        ) from error


@router.post(
    "/predict_one_row",
    responses={
        422: {"description": "La entrada no es un registro válido"},
        500: {"description": "El modelo falló al predecir"},
        503: {"description": "El modelo no está disponible"},
    },
)
def predict_one_row(
    registro: RegistroCasa,
    servicio: Annotated[ServicioPrediccion, Depends(servicio_disponible)],
) -> RespuestaPrediccion:
    """Predice el precio de venta (USD) de una casa.

    Recibe las 79 columnas crudas de Kaggle; el pipeline selecciona las
    30 que usa el modelo e imputa los valores en ``null``.

    Args:
        registro: Registro crudo de la casa.
        servicio: Servicio de predicción con el pipeline cargado.

    Returns:
        El precio predicho, si es coherente y la fecha y hora en que se
        recibió la solicitud.

    Raises:
        HTTPException: 500 si el pipeline falla al predecir.
    """
    fecha_hora = datetime.now().strftime(FORMATO_FECHA_HORA)
    logger.info("Predicción solicitada para Id={}", registro.Id)

    try:
        precio, coherente = servicio.predecir(registro.a_columnas_kaggle())
    except ErrorPrediccion as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="El modelo falló al predecir",
        ) from error

    logger.info(
        "Predicción para Id={}: {:.2f} (coherente: {})",
        registro.Id,
        precio,
        coherente,
    )
    return RespuestaPrediccion(
        id=registro.Id,
        prediction=round(precio, 2),
        is_coherent=coherente,
        timestamp=fecha_hora,
    )
