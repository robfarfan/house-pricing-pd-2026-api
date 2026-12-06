"""Carga del pipeline de inferencia y predicción del precio de casas.

Adapta la lógica de ``scripts/inferencia.py`` del proyecto de ML
(validación de tipos y control de coherencia) sin importar ese paquete.
El pipeline se carga una sola vez por proceso y se reutiliza en cada
petición.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import joblib
from loguru import logger
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
import yaml

from app.core.config import obtener_configuracion


class ModeloNoDisponible(RuntimeError):
    """El pipeline o su configuración no se pudieron cargar."""


class ErrorPrediccion(RuntimeError):
    """El pipeline falló o no devolvió una predicción válida."""


@dataclass(frozen=True)
class ServicioPrediccion:
    """Pipeline de inferencia con los datos que necesita para predecir.

    Attributes:
        pipeline: ``TransformedTargetRegressor`` que recibe el registro
            crudo y devuelve el precio en USD.
        features: Las ``MODEL_FEATURES`` que usa el modelo.
        features_numericas: Las features que el pipeline trata como
            numéricas.
        precio_minimo: Límite inferior de ``SALEPRICE_RANGE``.
        precio_maximo: Límite superior de ``SALEPRICE_RANGE``.
    """

    pipeline: TransformedTargetRegressor
    features: list[str]
    features_numericas: list[str]
    precio_minimo: float
    precio_maximo: float

    def preparar_registro(self, registro: dict[str, Any]) -> pd.DataFrame:
        """Convierte un registro en un DataFrame de una fila para el pipeline.

        Las features numéricas pasan a número y las categóricas al tipo
        texto de pandas, el mismo que tenían al entrenar. Esto importa
        con una sola fila: una categórica en ``null`` llegaría como
        ``object`` y los imputadores de feature-engine no la tratarían
        como texto.

        Args:
            registro: Las 79 columnas de Kaggle, ``{columna: valor}``.

        Returns:
            DataFrame de una fila con los tipos que espera el pipeline.
        """
        datos = pd.DataFrame([registro])
        for columna in self.features:
            if columna in self.features_numericas:
                datos[columna] = pd.to_numeric(datos[columna])
            else:
                datos[columna] = datos[columna].astype("str")
        return datos

    def es_coherente(self, precio: float) -> bool:
        """Indica si un precio es finito y está en el rango de train.

        Args:
            precio: Precio predicho, en USD.

        Returns:
            ``True`` si el precio es coherente.
        """
        return math.isfinite(precio) and (
            self.precio_minimo <= precio <= self.precio_maximo
        )

    def predecir(self, registro: dict[str, Any]) -> tuple[float, bool]:
        """Predice el precio de venta de una casa.

        Args:
            registro: Las 79 columnas de Kaggle, ``{columna: valor}``.
                Puede tener valores ``None``; el pipeline los imputa.

        Returns:
            El precio predicho en USD y si es coherente.

        Raises:
            ErrorPrediccion: Si el pipeline falla o no devuelve
                exactamente una predicción.
        """
        datos = self.preparar_registro(registro)
        faltantes = [c for c in self.features if datos[c].isna().any()]
        if faltantes:
            logger.warning(
                "Features en null, el pipeline las imputará: {}", faltantes
            )

        try:
            valores = self.pipeline.predict(datos)
        except Exception as error:
            logger.exception("El pipeline falló al predecir")
            raise ErrorPrediccion("El pipeline falló al predecir") from error

        if len(valores) != 1:
            mensaje = f"Se esperaba 1 predicción y hubo {len(valores)}"
            logger.error(mensaje)
            raise ErrorPrediccion(mensaje)

        precio = float(valores[0])
        coherente = self.es_coherente(precio)
        if not coherente:
            logger.error(
                "Predicción no coherente: {} (rango aceptado: {}-{})",
                precio,
                self.precio_minimo,
                self.precio_maximo,
            )
        return precio, coherente


def _leer_configuracion_pipeline(ruta: Path) -> dict[str, Any]:
    """Lee ``MODEL_FEATURES`` y ``SALEPRICE_RANGE`` del YAML.

    Args:
        ruta: Ruta de ``pipeline_config.yaml``.

    Returns:
        El contenido del YAML.

    Raises:
        KeyError: Si falta alguna de las dos claves.
    """
    with open(ruta, encoding="utf-8") as archivo:
        configuracion = yaml.safe_load(archivo)
    for clave in ("MODEL_FEATURES", "SALEPRICE_RANGE"):
        if clave not in configuracion:
            raise KeyError(f"Falta la clave {clave} en {ruta}")
    return configuracion


def _obtener_features_numericas(
    pipeline: TransformedTargetRegressor,
) -> list[str]:
    """Obtiene las features que imputan los imputadores numéricos.

    Args:
        pipeline: Pipeline de inferencia ya entrenado.

    Returns:
        Nombres de las features numéricas.
    """
    pasos = pipeline.regressor_.named_steps["features"].named_steps
    return list(pasos["imputar_aleatorio"].variables_) + list(
        pasos["imputar_mediana"].variables_
    )


@lru_cache(maxsize=1)
def obtener_servicio_prediccion() -> ServicioPrediccion:
    """Carga el pipeline y su configuración, una sola vez por proceso.

    Si la carga falla, no queda en caché y se reintenta en la siguiente
    llamada.

    Returns:
        El servicio de predicción compartido.

    Raises:
        ModeloNoDisponible: Si no se puede leer el pipeline o su
            configuración.
    """
    configuracion = obtener_configuracion()
    try:
        pipeline = joblib.load(configuracion.ruta_modelo)
        config_pipeline = _leer_configuracion_pipeline(
            configuracion.ruta_configuracion
        )
        rango = config_pipeline["SALEPRICE_RANGE"]
        servicio = ServicioPrediccion(
            pipeline=pipeline,
            features=list(config_pipeline["MODEL_FEATURES"]),
            features_numericas=_obtener_features_numericas(pipeline),
            precio_minimo=float(rango["min"]),
            precio_maximo=float(rango["max"]),
        )
    except Exception as error:
        logger.exception("No se pudo cargar el modelo")
        raise ModeloNoDisponible("No se pudo cargar el modelo") from error

    logger.info("Modelo cargado desde {}", configuracion.ruta_modelo)
    return servicio
