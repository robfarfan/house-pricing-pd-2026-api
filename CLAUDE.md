# house_pricing_api

API con FastAPI que sirve predicciones en línea del precio de venta de casas (USD). Pertenece al curso Product Development (Universidad Galileo).

**Al iniciar una sesión, lee primero `CONTINUAR_SESION.md`.** Tiene el estado actual, las decisiones del usuario y los pendientes. Este archivo solo tiene el contexto que no cambia.

## Relación con el proyecto de ML

- El modelo se entrena en el repo hermano `../House_Pricing` (GitHub: `robfarfan/house-pricing-pd-2026-b`), que tiene su propio `CONTINUAR_SESION.md`.
- Esta API es un **repo independiente**. No importa el paquete `house_pricing` ni depende de su MLflow.
- Usa una copia de `models/pipeline_inferencia.joblib`, versionada aquí. Es un `TransformedTargetRegressor` que recibe el registro crudo de Kaggle y devuelve el precio en USD.
- `config/pipeline_config.yaml` es una copia con `MODEL_FEATURES` (30 features) y `SALEPRICE_RANGE`. Si cambian en el proyecto de ML, se vuelven a copiar los dos archivos.
- La lógica de referencia para validar la entrada y la coherencia de las predicciones está en `../House_Pricing/scripts/inferencia.py` (`predecir_registros`, `ErrorEntradaInvalida`, `ErrorPrediccion`).

## Entorno

- Conda `env_house_pricing_api`, con Python 3.11 y OpenBLAS:
  `C:\Users\rfarfan\AppData\Local\anaconda3\envs\env_house_pricing_api\python.exe`
- `scikit-learn`, `feature-engine`, `pandas`, `numpy` y `pyarrow` deben tener **exactamente** las versiones de `requirements.txt` (las del entrenamiento). Si no, el joblib no carga o predice distinto. Sin `pyarrow` falla con `No module named 'pyarrow'`.
- `feature-engine` se instala con pip, porque la 1.9.4 no está en conda-forge.

## Comandos (desde la raíz)

```bash
uvicorn app.main:app --reload                 # API en http://127.0.0.1:8000/docs
pytest                                        # pruebas
pycodestyle --max-line-length=79 app tests    # estilo
```

## Estructura

- `app/main.py`: crea la app y registra los routers.
- `app/core/config.py`: `Configuracion` con pydantic-settings; usa `obtener_configuracion()`, nunca rutas fijas.
- `app/core/logging.py`: loguru.
- `app/api/rutas/`: un router por grupo de endpoints.
- `app/esquemas/`: modelos Pydantic.
- `app/servicios/`: carga del modelo y predicción.
- `tests/`: pytest con `TestClient`.

## Reglas de trabajo del usuario

- **Preguntar, no asumir.** Las decisiones de diseño (endpoints, esquemas, códigos HTTP) se consultan con opciones y una recomendación.
- **Código:**
  - PEP 8 a 79 columnas.
  - Type hints y docstrings estilo Google (Args, Returns, Raises).
  - Logging con loguru y pruebas con pytest.
  - Nombres en español, como en el resto del proyecto.
- **Dependencias:** cada librería nueva se instala en `env_house_pricing_api` y se agrega a `requirements.txt` con `==versión`, en orden alfabético. Después se verifica que `libblas` siga en OpenBLAS.
- **Git:**
  - Commit y push solo cuando el usuario lo pida; muéstrale el mensaje.
  - Los commits no llevan línea de atribución (`Co-Authored-By` u otra).
  - Agrega rutas explícitas, no `git add -A`.
  - Nunca guardes tokens en la URL del remoto ni en `.git/config`.
  - El remoto será público en GitHub. No hay `gh`: los PR se crean con un enlace prellenado.
- **Traspaso:** al cerrar cada avance, actualiza `CONTINUAR_SESION.md`. Evalúa también si lo aprendido es genérico y conviene proponerlo para la skill `papd-product-development` (fase `06-api-fastapi.md`).
