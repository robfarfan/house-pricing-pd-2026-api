"""Pruebas del endpoint de predicción individual /predict_one_row."""

from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.rutas import prediccion as rutas_prediccion
from app.api.rutas.prediccion import FORMATO_FECHA_HORA
from app.esquemas.prediccion import REGISTRO_EJEMPLO
from app.main import app
from app.servicios.prediccion import (
    ErrorPrediccion,
    ModeloNoDisponible,
    obtener_servicio_prediccion,
)

RUTA = "/predict_one_row"

# Predicción del proyecto de ML para Id 1461 (primera fila de test.csv).
PRECIO_ESPERADO_1461 = 120198.62


@pytest.fixture
def cliente() -> Iterator[TestClient]:
    """Cliente con el ciclo de vida de la app (carga el modelo).

    Yields:
        El cliente de pruebas.
    """
    with TestClient(app) as cliente_prueba:
        yield cliente_prueba
    app.dependency_overrides.clear()


def _registro(**cambios: Any) -> dict[str, Any]:
    """Copia el registro de ejemplo con algunos valores cambiados.

    Args:
        **cambios: Columnas a reemplazar.

    Returns:
        El registro modificado.
    """
    return {**REGISTRO_EJEMPLO, **cambios}


def test_predice_registro_de_ejemplo(cliente: TestClient) -> None:
    """Predice lo mismo que el proyecto de ML para Id 1461."""
    respuesta = cliente.post(RUTA, json=REGISTRO_EJEMPLO)

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert set(cuerpo) == {"id", "prediction", "is_coherent", "timestamp"}
    assert cuerpo["id"] == 1461
    assert cuerpo["prediction"] == pytest.approx(PRECIO_ESPERADO_1461)
    assert cuerpo["is_coherent"] is True
    datetime.strptime(cuerpo["timestamp"], FORMATO_FECHA_HORA)


def test_id_es_opcional(cliente: TestClient) -> None:
    """Sin ``Id`` predice igual y devuelve ``id`` en null."""
    registro = _registro()
    del registro["Id"]

    respuesta = cliente.post(RUTA, json=registro)

    assert respuesta.status_code == 200
    assert respuesta.json()["id"] is None


def test_acepta_features_en_null(cliente: TestClient) -> None:
    """Imputa features numéricas y categóricas que llegan en null."""
    registro = _registro(
        LotFrontage=None,
        GarageYrBlt=None,
        GrLivArea=None,
        Neighborhood=None,
        BsmtQual=None,
        GarageType=None,
        FireplaceQu=None,
    )

    respuesta = cliente.post(RUTA, json=registro)

    assert respuesta.status_code == 200
    assert respuesta.json()["is_coherent"] is True


def test_acepta_numeros_como_texto(cliente: TestClient) -> None:
    """Un número enviado como texto da la misma predicción."""
    registro = _registro(GrLivArea="896", OverallQual="5")

    respuesta = cliente.post(RUTA, json=registro)

    assert respuesta.status_code == 200
    assert respuesta.json()["prediction"] == pytest.approx(
        PRECIO_ESPERADO_1461
    )


def test_acepta_categoria_desconocida(cliente: TestClient) -> None:
    """Una categoría que no estaba en train no impide predecir."""
    respuesta = cliente.post(RUTA, json=_registro(Neighborhood="Nuevo"))

    assert respuesta.status_code == 200


def test_rechaza_registro_sin_una_columna(cliente: TestClient) -> None:
    """Si falta una de las 79 claves responde 422."""
    registro = _registro()
    del registro["GrLivArea"]

    respuesta = cliente.post(RUTA, json=registro)

    assert respuesta.status_code == 422
    assert "GrLivArea" in respuesta.text


def test_rechaza_columna_desconocida(cliente: TestClient) -> None:
    """Una clave que no es de Kaggle responde 422."""
    respuesta = cliente.post(RUTA, json=_registro(GrLivAre=896))

    assert respuesta.status_code == 422


def test_rechaza_texto_en_columna_numerica(cliente: TestClient) -> None:
    """Un texto no numérico en una columna numérica responde 422."""
    respuesta = cliente.post(RUTA, json=_registro(GrLivArea="grande"))

    assert respuesta.status_code == 422


def test_error_del_pipeline_responde_500(cliente: TestClient) -> None:
    """Si el pipeline falla responde 500 sin exponer el detalle."""

    class ServicioQueFalla:
        def predecir(self, registro: dict[str, Any]) -> tuple[float, bool]:
            raise ErrorPrediccion("detalle interno")

    app.dependency_overrides[rutas_prediccion.servicio_disponible] = (
        ServicioQueFalla
    )

    respuesta = cliente.post(RUTA, json=REGISTRO_EJEMPLO)

    assert respuesta.status_code == 500
    assert "detalle interno" not in respuesta.text


def test_modelo_no_disponible_responde_503(
    cliente: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si el modelo no se pudo cargar responde 503."""

    def sin_modelo() -> None:
        raise ModeloNoDisponible("sin modelo")

    monkeypatch.setattr(
        rutas_prediccion, "obtener_servicio_prediccion", sin_modelo
    )

    respuesta = cliente.post(RUTA, json=REGISTRO_EJEMPLO)

    assert respuesta.status_code == 503


@pytest.mark.parametrize(
    ("precio", "esperado"),
    [
        (34900.0, True),
        (755000.0, True),
        (34899.0, False),
        (755001.0, False),
        (float("nan"), False),
        (float("inf"), False),
    ],
)
def test_coherencia_usa_saleprice_range(precio: float, esperado: bool) -> None:
    """Es coherente solo si es finito y está en SALEPRICE_RANGE."""
    servicio = obtener_servicio_prediccion()

    assert servicio.es_coherente(precio) is esperado
