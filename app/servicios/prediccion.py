"""Carga del pipeline de inferencia y predicción del precio de casas.

Adapta la lógica de ``scripts/inferencia.py`` del proyecto de ML
(validación de tipos y control de coherencia) sin importar ese paquete.
El pipeline se carga una sola vez por proceso y se reutiliza en cada
petición.

**Predicción híbrida.** El pipeline imputa algunas columnas con
``RandomSampleImputer(seed="general")``, cuyo valor depende de cuántas
filas se predicen juntas. Para que una casa dé el mismo precio sola o
dentro de un lote, las filas con nulos en esas columnas se predicen una
por una, y el resto en una sola llamada al pipeline.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import joblib
from loguru import logger
import numpy as np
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
        features_imputacion_aleatoria: Las features que el pipeline
            imputa con un valor aleatorio que depende del lote.
        precio_minimo: Límite inferior de ``SALEPRICE_RANGE``.
        precio_maximo: Límite superior de ``SALEPRICE_RANGE``.
    """

    pipeline: TransformedTargetRegressor
    features: list[str]
    features_numericas: list[str]
    features_imputacion_aleatoria: list[str]
    precio_minimo: float
    precio_maximo: float

    def preparar_registros(
        self, registros: list[dict[str, Any]]
    ) -> pd.DataFrame:
        """Convierte los registros en un DataFrame para el pipeline.

        Las features numéricas pasan a número y las categóricas al tipo
        texto de pandas, el mismo que tenían al entrenar. Esto importa
        con pocas filas: una categórica en ``null`` llegaría como
        ``object`` y los imputadores de feature-engine no la tratarían
        como texto.

        Args:
            registros: Casas con las 79 columnas de Kaggle,
                ``{columna: valor}``.

        Returns:
            DataFrame con una fila por registro y los tipos que espera
            el pipeline.
        """
        datos = pd.DataFrame(registros)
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

    def _predecir_pipeline(self, datos: pd.DataFrame) -> np.ndarray:
        """Llama al pipeline y verifica que haya una predicción por fila.

        Args:
            datos: Filas ya preparadas con ``preparar_registros``.

        Returns:
            Los precios predichos, en el orden de ``datos``.

        Raises:
            ErrorPrediccion: Si el pipeline falla o devuelve otra
                cantidad de predicciones.
        """
        try:
            valores = np.asarray(self.pipeline.predict(datos), dtype=float)
        except Exception as error:
            logger.exception("El pipeline falló al predecir")
            raise ErrorPrediccion("El pipeline falló al predecir") from error

        if len(valores) != len(datos):
            mensaje = (
                f"Se esperaban {len(datos)} predicciones y hubo "
                f"{len(valores)}"
            )
            logger.error(mensaje)
            raise ErrorPrediccion(mensaje)
        return valores

    def predecir_lote(
        self, registros: list[dict[str, Any]]
    ) -> list[tuple[float, bool]]:
        """Predice el precio de venta de varias casas.

        Las filas con nulos en ``features_imputacion_aleatoria`` se
        predicen una por una, para que den lo mismo que solas; el resto
        va en una sola llamada al pipeline.

        Args:
            registros: Casas con las 79 columnas de Kaggle,
                ``{columna: valor}``. Pueden tener valores ``None``; el
                pipeline los imputa.

        Returns:
            Por cada registro, en el mismo orden, el precio predicho en
            USD y si es coherente.

        Raises:
            ErrorPrediccion: Si el pipeline falla o no devuelve una
                predicción por fila.
        """
        datos = self.preparar_registros(registros)
        con_nulos = datos[self.features].isna().any(axis=1)
        if con_nulos.any():
            logger.warning(
                "{} de {} filas tienen features en null; el pipeline "
                "las imputará",
                int(con_nulos.sum()),
                len(datos),
            )

        individuales = (
            datos[self.features_imputacion_aleatoria].isna().any(axis=1)
        )
        precios = np.empty(len(datos), dtype=float)
        en_lote = np.flatnonzero(~individuales.to_numpy())
        if len(en_lote):
            precios[en_lote] = self._predecir_pipeline(datos.iloc[en_lote])
        for posicion in np.flatnonzero(individuales.to_numpy()):
            precios[posicion] = self._predecir_pipeline(
                datos.iloc[[posicion]]
            )[0]
        logger.info(
            "Predicción de {} filas: {} en lote y {} una por una",
            len(datos),
            len(en_lote),
            len(datos) - len(en_lote),
        )

        resultados = []
        for posicion, precio in enumerate(precios.tolist()):
            coherente = self.es_coherente(precio)
            if not coherente:
                logger.error(
                    "Predicción no coherente en la fila {}: {} "
                    "(rango aceptado: {}-{})",
                    posicion,
                    precio,
                    self.precio_minimo,
                    self.precio_maximo,
                )
            resultados.append((precio, coherente))
        return resultados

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
        return self.predecir_lote([registro])[0]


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


def _variables_imputadas(
    pipeline: TransformedTargetRegressor, *pasos: str
) -> list[str]:
    """Obtiene las variables que imputan los pasos indicados.

    Args:
        pipeline: Pipeline de inferencia ya entrenado.
        *pasos: Nombres de los pasos de imputación del sub-pipeline
            ``features``.

    Returns:
        Las variables de esos pasos, en orden.
    """
    pasos_features = pipeline.regressor_.named_steps["features"].named_steps
    return [
        variable
        for paso in pasos
        for variable in pasos_features[paso].variables_
    ]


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
            features_numericas=_variables_imputadas(
                pipeline, "imputar_aleatorio", "imputar_mediana"
            ),
            features_imputacion_aleatoria=_variables_imputadas(
                pipeline, "imputar_aleatorio"
            ),
            precio_minimo=float(rango["min"]),
            precio_maximo=float(rango["max"]),
        )
    except Exception as error:
        logger.exception("No se pudo cargar el modelo")
        raise ModeloNoDisponible("No se pudo cargar el modelo") from error

    logger.info("Modelo cargado desde {}", configuracion.ruta_modelo)
    return servicio
