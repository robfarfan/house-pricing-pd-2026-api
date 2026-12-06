"""Punto de entrada de la API de House Pricing.

Ejecución local, desde la raíz del repositorio::

    uvicorn app.main:app --reload
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from app.api.rutas import prediccion, salud, saludo
from app.core.config import obtener_configuracion
from app.core.logging import configurar_logging
from app.servicios.prediccion import (
    ModeloNoDisponible,
    obtener_servicio_prediccion,
)

configuracion = obtener_configuracion()
configurar_logging(configuracion)


@asynccontextmanager
async def ciclo_de_vida(_: FastAPI) -> AsyncIterator[None]:
    """Carga el modelo al iniciar la API.

    Si la carga falla, la API arranca igual: ``/salud`` sigue
    respondiendo y las predicciones devuelven 503 hasta que el modelo
    se pueda cargar.

    Args:
        _: La aplicación de FastAPI (no se usa).

    Yields:
        El control a FastAPI mientras la API está en marcha.
    """
    try:
        obtener_servicio_prediccion()
    except ModeloNoDisponible:
        logger.error("La API inicia sin modelo; las predicciones darán 503")
    yield


app = FastAPI(
    title=configuracion.nombre_api,
    version=configuracion.version_api,
    description="Predicciones en línea del precio de venta de casas (USD).",
    lifespan=ciclo_de_vida,
)
app.include_router(salud.router)
app.include_router(saludo.router)
app.include_router(prediccion.router)

logger.info("API iniciada, modelo esperado en {}", configuracion.ruta_modelo)
