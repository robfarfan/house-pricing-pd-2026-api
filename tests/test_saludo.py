"""Pruebas del endpoint de ejemplo /saludar."""

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.api.rutas.saludo import FORMATO_FECHA_HORA
from app.main import app

cliente = TestClient(app)


def test_saludar_devuelve_mensaje_y_fecha_hora() -> None:
    """Responde 200 con el saludo y una fecha y hora válidas."""
    respuesta = cliente.post("/saludar", json={"name": "Roberto"})

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["message"] == "Hola Roberto, un saludo"
    datetime.strptime(cuerpo["timestamp"], FORMATO_FECHA_HORA)


def test_saludar_quita_espacios_del_nombre() -> None:
    """Los espacios de los extremos del nombre no salen en el saludo."""
    respuesta = cliente.post("/saludar", json={"name": "  Ana  "})

    assert respuesta.status_code == 200
    assert respuesta.json()["message"] == "Hola Ana, un saludo"


@pytest.mark.parametrize(
    "cuerpo",
    [{}, {"name": ""}, {"name": "   "}, {"nombre": "Roberto"}],
)
def test_saludar_rechaza_nombre_invalido(cuerpo: dict[str, str]) -> None:
    """Sin ``name`` o con ``name`` vacío responde 422."""
    respuesta = cliente.post("/saludar", json=cuerpo)

    assert respuesta.status_code == 422
