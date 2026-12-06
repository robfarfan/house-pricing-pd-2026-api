"""Pruebas del endpoint de salud."""

from fastapi.testclient import TestClient

from app.main import app

cliente = TestClient(app)


def test_salud_responde_ok() -> None:
    """El endpoint /salud responde 200 y encuentra el modelo."""
    respuesta = cliente.get("/salud")

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["estado"] == "ok"
    assert cuerpo["modelo_disponible"] is True
