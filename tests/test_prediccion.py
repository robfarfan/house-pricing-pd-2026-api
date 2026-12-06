"""Pruebas de los endpoints de predicción (individual y por lote)."""

from collections.abc import Iterator
from datetime import datetime
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.rutas import prediccion as rutas_prediccion
from app.api.rutas.prediccion import FORMATO_FECHA_HORA
from app.esquemas.prediccion import REGISTRO_EJEMPLO, REGISTRO_EJEMPLO_2
from app.main import app
from app.servicios.prediccion import (
    ErrorPrediccion,
    ModeloNoDisponible,
    obtener_servicio_prediccion,
)

RUTA = "/predict_one_row"
RUTA_LOTE = "/predict_multiple_rows"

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
    assert set(cuerpo) == {
        "id", "uuid", "prediction", "is_coherent", "timestamp"
    }
    assert cuerpo["id"] == 1461
    assert UUID(cuerpo["uuid"]).version == 4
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
    assert UUID(respuesta.json()["uuid"]).version == 4


def test_cada_prediccion_tiene_un_uuid_distinto(cliente: TestClient) -> None:
    """Dos solicitudes iguales reciben ``uuid`` distintos."""
    uuids = {
        cliente.post(RUTA, json=REGISTRO_EJEMPLO).json()["uuid"]
        for _ in range(2)
    }

    assert len(uuids) == 2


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


# --- /predict_multiple_rows ---


def _prediccion_individual(cliente: TestClient, registro: dict) -> float:
    """Predice un registro con /predict_one_row.

    Args:
        cliente: Cliente de pruebas.
        registro: Registro crudo.

    Returns:
        El precio predicho.
    """
    respuesta = cliente.post(RUTA, json=registro)
    assert respuesta.status_code == 200
    return respuesta.json()["prediction"]


def test_lote_predice_todas_las_filas(cliente: TestClient) -> None:
    """Dos filas válidas: 200, resumen, orden y UUID distintos."""
    respuesta = cliente.post(
        RUTA_LOTE, json=[REGISTRO_EJEMPLO, REGISTRO_EJEMPLO_2]
    )

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    datetime.strptime(cuerpo["timestamp"], FORMATO_FECHA_HORA)
    assert (cuerpo["n_rows"], cuerpo["n_valid"], cuerpo["n_invalid"]) == (
        2,
        2,
        0,
    )
    assert cuerpo["n_coherent"] == 2
    filas = cuerpo["predictions"]
    assert [fila["index"] for fila in filas] == [0, 1]
    assert all(fila["errors"] == [] for fila in filas)
    assert filas[0]["prediction"] == pytest.approx(PRECIO_ESPERADO_1461)
    uuids = {UUID(fila["uuid"]) for fila in filas}
    assert len(uuids) == 2
    assert "id" not in filas[0]


def test_lote_coincide_con_prediccion_individual(
    cliente: TestClient,
) -> None:
    """Cada fila da lo mismo que en /predict_one_row, aun con nulos."""
    registros = [
        REGISTRO_EJEMPLO,
        _registro(LotFrontage=None),
        {**REGISTRO_EJEMPLO_2, "GarageYrBlt": None},
        REGISTRO_EJEMPLO_2,
        _registro(LotFrontage=None, GarageYrBlt=None, BsmtQual=None),
    ]

    respuesta = cliente.post(RUTA_LOTE, json=registros)

    assert respuesta.status_code == 200
    en_lote = [f["prediction"] for f in respuesta.json()["predictions"]]
    individuales = [_prediccion_individual(cliente, r) for r in registros]
    assert en_lote == individuales


def test_lote_predice_las_validas_y_marca_las_invalidas(
    cliente: TestClient,
) -> None:
    """Las filas inválidas vuelven con sus errores y sin predicción."""
    sin_columna = _registro()
    del sin_columna["GrLivArea"]
    filas = [
        REGISTRO_EJEMPLO,
        _registro(GrLivArea="grande"),
        5,
        sin_columna,
        _registro(Precio=100),
    ]

    respuesta = cliente.post(RUTA_LOTE, json=filas)

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert (cuerpo["n_rows"], cuerpo["n_valid"], cuerpo["n_invalid"]) == (
        5,
        1,
        4,
    )
    valida, *invalidas = cuerpo["predictions"]
    assert valida["prediction"] == pytest.approx(PRECIO_ESPERADO_1461)
    for fila in invalidas:
        assert fila["prediction"] is None
        assert fila["is_coherent"] is None
        UUID(fila["uuid"])
    campos = [[e["field"] for e in fila["errors"]] for fila in invalidas]
    assert campos == [["GrLivArea"], ["(fila)"], ["GrLivArea"], ["Precio"]]


def test_lote_sin_filas_validas_responde_422(cliente: TestClient) -> None:
    """Si ninguna fila es válida responde 422 con los errores."""
    respuesta = cliente.post(
        RUTA_LOTE, json=[_registro(GrLivArea="grande"), 5]
    )

    assert respuesta.status_code == 422
    errores = respuesta.json()["detail"]["errors"]
    assert [e["index"] for e in errores] == [0, 1]


@pytest.mark.parametrize(
    "cuerpo",
    [[], [{}] * 1001, REGISTRO_EJEMPLO, "texto"],
    ids=["vacia", "mas_de_1000", "objeto", "texto"],
)
def test_lote_rechaza_body_que_no_es_lista_valida(
    cliente: TestClient, cuerpo: Any
) -> None:
    """Responde 422 si el body no es una lista de 1 a 1,000 filas."""
    respuesta = cliente.post(RUTA_LOTE, json=cuerpo)

    assert respuesta.status_code == 422


def test_lote_error_del_pipeline_responde_500(cliente: TestClient) -> None:
    """Si el pipeline falla responde 500 sin exponer el detalle."""

    class ServicioQueFalla:
        def predecir_lote(
            self, registros: list[dict[str, Any]]
        ) -> list[tuple[float, bool]]:
            raise ErrorPrediccion("detalle interno")

    app.dependency_overrides[rutas_prediccion.servicio_disponible] = (
        ServicioQueFalla
    )

    respuesta = cliente.post(RUTA_LOTE, json=[REGISTRO_EJEMPLO])

    assert respuesta.status_code == 500
    assert "detalle interno" not in respuesta.text


def test_lote_modelo_no_disponible_responde_503(
    cliente: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si el modelo no se pudo cargar responde 503."""

    def sin_modelo() -> None:
        raise ModeloNoDisponible("sin modelo")

    monkeypatch.setattr(
        rutas_prediccion, "obtener_servicio_prediccion", sin_modelo
    )

    respuesta = cliente.post(RUTA_LOTE, json=[REGISTRO_EJEMPLO])

    assert respuesta.status_code == 503


def test_lote_hibrido_predice_aparte_las_filas_con_nulos() -> None:
    """Las filas con nulos de imputación aleatoria van una por una."""
    servicio = obtener_servicio_prediccion()
    columna = servicio.features_imputacion_aleatoria[0]
    registro = {
        clave: valor
        for clave, valor in _registro(**{columna: None}).items()
        if clave != "Id"
    }
    sola = servicio.predecir(registro)

    en_lote = servicio.predecir_lote([registro] * 3)

    assert en_lote == [sola] * 3
