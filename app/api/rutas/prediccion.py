"""Endpoints de predicción del precio de casas: individual y por lote."""

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, status
from loguru import logger
from pydantic import ValidationError

from app.core.config import obtener_configuracion
from app.esquemas.prediccion import (
    REGISTRO_EJEMPLO,
    REGISTRO_EJEMPLO_2,
    ErrorCampo,
    PrediccionFila,
    RegistroCasa,
    RespuestaPrediccion,
    RespuestaPrediccionMultiple,
)
from app.servicios.prediccion import (
    ErrorPrediccion,
    ModeloNoDisponible,
    ServicioPrediccion,
    obtener_servicio_prediccion,
)

FORMATO_FECHA_HORA = "%Y-%m-%d %H:%M:%S"
MAXIMO_FILAS_LOTE = obtener_configuracion().maximo_filas_lote
CAMPO_FILA = "(fila)"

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
        El precio predicho, si es coherente, la fecha y hora en que se
        recibió la solicitud y un ``uuid`` nuevo que identifica la
        predicción.

    Raises:
        HTTPException: 500 si el pipeline falla al predecir.
    """
    fecha_hora = datetime.now().strftime(FORMATO_FECHA_HORA)
    identificador = uuid4()
    logger.info(
        "Predicción solicitada para Id={} (uuid={})",
        registro.Id,
        identificador,
    )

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
        uuid=identificador,
        prediction=round(precio, 2),
        is_coherent=coherente,
        timestamp=fecha_hora,
    )


def validar_fila(fila: Any) -> RegistroCasa | list[ErrorCampo]:
    """Valida una fila del lote contra ``RegistroCasa``.

    Args:
        fila: Un elemento de la lista recibida, tal como llegó.

    Returns:
        El registro validado, o la lista de errores si no es válido.
    """
    try:
        return RegistroCasa.model_validate(fila)
    except ValidationError as error:
        return [
            ErrorCampo(
                field=".".join(str(parte) for parte in detalle["loc"])
                or CAMPO_FILA,
                message=detalle["msg"],
            )
            for detalle in error.errors()
        ]


@router.post(
    "/predict_multiple_rows",
    responses={
        422: {
            "description": (
                "El body no es una lista de 1 a "
                f"{MAXIMO_FILAS_LOTE} filas, o ninguna fila es válida"
            )
        },
        500: {"description": "El modelo falló al predecir"},
        503: {"description": "El modelo no está disponible"},
    },
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "schema": {
                        "items": {"$ref": "#/components/schemas/RegistroCasa"}
                    },
                    "example": [REGISTRO_EJEMPLO, REGISTRO_EJEMPLO_2],
                }
            }
        }
    },
)
def predict_multiple_rows(
    filas: Annotated[
        list[Any], Body(min_length=1, max_length=MAXIMO_FILAS_LOTE)
    ],
    servicio: Annotated[ServicioPrediccion, Depends(servicio_disponible)],
) -> RespuestaPrediccionMultiple:
    """Predice el precio de venta (USD) de varias casas.

    El body es una lista de registros crudos de Kaggle, cada uno como
    en ``/predict_one_row``. Cada fila se valida por separado: las
    válidas se predicen y las inválidas se devuelven con sus errores.
    Cada fila da el mismo precio que en ``/predict_one_row``.

    Args:
        filas: Lista de 1 a ``MAXIMO_FILAS_LOTE`` registros.
        servicio: Servicio de predicción con el pipeline cargado.

    Returns:
        Una entrada por fila, en el orden de la entrada, con su UUID,
        y un resumen con la fecha y hora en que se recibió la
        solicitud.

    Raises:
        HTTPException: 422 si ninguna fila es válida y 500 si el
            pipeline falla al predecir.
    """
    fecha_hora = datetime.now().strftime(FORMATO_FECHA_HORA)
    uuids: list[UUID] = [uuid4() for _ in filas]
    validaciones = [validar_fila(fila) for fila in filas]
    validas = [
        (indice, validacion)
        for indice, validacion in enumerate(validaciones)
        if isinstance(validacion, RegistroCasa)
    ]
    logger.info(
        "Lote recibido: {} filas, {} válidas", len(filas), len(validas)
    )
    for indice, validacion in enumerate(validaciones):
        if not isinstance(validacion, RegistroCasa):
            logger.warning(
                "Fila {} inválida (uuid={}): {}",
                indice,
                uuids[indice],
                [error.field for error in validacion],
            )

    if not validas:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "message": "Ninguna fila es válida",
                "errors": [
                    {"index": indice, **error.model_dump()}
                    for indice, errores in enumerate(validaciones)
                    for error in errores
                ],
            },
        )

    try:
        resultados = servicio.predecir_lote(
            [registro.a_columnas_kaggle() for _, registro in validas]
        )
    except ErrorPrediccion as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="El modelo falló al predecir",
        ) from error

    por_indice = {
        indice: resultado
        for (indice, _), resultado in zip(validas, resultados, strict=True)
    }
    predicciones = []
    for indice, validacion in enumerate(validaciones):
        if indice in por_indice:
            precio, coherente = por_indice[indice]
            fila = PrediccionFila(
                index=indice,
                uuid=uuids[indice],
                prediction=round(precio, 2),
                is_coherent=coherente,
            )
        else:
            fila = PrediccionFila(
                index=indice,
                uuid=uuids[indice],
                prediction=None,
                is_coherent=None,
                errors=validacion,
            )
        predicciones.append(fila)

    n_coherentes = sum(coherente for _, coherente in resultados)
    logger.info(
        "Lote predicho: {} válidas, {} coherentes",
        len(validas),
        n_coherentes,
    )
    return RespuestaPrediccionMultiple(
        timestamp=fecha_hora,
        n_rows=len(filas),
        n_valid=len(validas),
        n_invalid=len(filas) - len(validas),
        n_coherent=n_coherentes,
        predictions=predicciones,
    )
