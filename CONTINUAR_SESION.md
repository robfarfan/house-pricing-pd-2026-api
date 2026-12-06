# Continuar sesión: house_pricing_api

Este documento es la fuente de verdad del estado del repositorio. Léelo al inicio de cada sesión. El contexto que no cambia (relación con el proyecto de ML, comandos y reglas) está en `CLAUDE.md`.

## Estado (2026-11-30)

✅ Estructura inicial creada: FastAPI con el endpoint `/salud`, configuración, logging, pruebas y README.
✅ Endpoint de ejemplo `POST /saludar`: recibe `{"name": ...}` (obligatorio, no vacío, sin espacios en los extremos; si no, 422) y devuelve `{"message": "Hola <name>, un saludo", "timestamp": "AAAA-MM-DD HH:MM:SS"}` con la hora local del servidor. Claves en inglés por decisión del usuario.
✅ Endpoint `POST /predict_one_row` (predicción individual), con 16 pruebas. Validado: en las 1,459 filas de `test.csv`, enviadas una por una, da lo mismo que el pipeline con una fila a la vez (diferencia ≤ 0.005 USD, por el redondeo a 2 decimales).
✅ El README documenta `/predict_one_row`. El usuario recibió el JSON de ejemplo (Id 1461, predicción 120,198.62) y una tabla de variaciones para probar en Postman.
✅ Skill `papd-product-development` actualizada con esta fase: `fases/06-api-fastapi.md` completa, nota de `RandomSampleImputer` en la fase 2 y dos entradas nuevas en `problemas-conocidos.md`.
⏳ Pendiente: predicción por lote (si el usuario la quiere).

## Decisiones del usuario

- **Repositorio:** independiente del proyecto de ML, en la carpeta hermana `house_pricing_api` (junto a `House_Pricing`). El remoto en GitHub será **público**.
- **Modelo:** copia de `models/pipeline_inferencia.joblib` del proyecto de ML. No se carga desde MLflow. Se versiona en este repo para que la API funcione al clonarla.
- **Entorno:** conda `env_house_pricing_api`, con Python 3.11 y OpenBLAS.
- **`/predict_one_row`:**
  - Entrada: el registro crudo con las 79 columnas de Kaggle. Todas las claves son obligatorias, el valor puede ser `null`, una clave desconocida da 422 e `Id` es opcional.
  - Categóricas en texto libre, sin catálogo cerrado.
  - Salida: `{id, prediction, is_coherent, timestamp}`, con claves en inglés. `is_coherent` usa `SALEPRICE_RANGE`, y la predicción no coherente se devuelve igual.
  - Errores: 422 entrada inválida, 500 falla del pipeline (mensaje genérico), 503 modelo no cargado.
  - La hora es la local del servidor, con formato `AAAA-MM-DD HH:MM:SS`, tomada al recibir la solicitud.

## Entorno

- Python: `C:\Users\rfarfan\AppData\Local\anaconda3\envs\env_house_pricing_api\python.exe`.
- Mismas versiones que el entorno de entrenamiento: `scikit-learn==1.9.1`, `feature-engine==1.9.4`, `pandas==3.1.0`, `numpy==2.4.6` y `pyarrow==26.0.1`.
  - `feature-engine` 1.9.4 no está en conda-forge; se instala con pip.
  - **`pyarrow` es obligatorio:** el joblib guarda tipos de texto de pandas 3 respaldados por pyarrow, y sin esa librería falla con `ModuleNotFoundError: No module named 'pyarrow'`.
- Validado: el joblib carga en este entorno y las 1,459 predicciones de `test.csv` son idénticas a las del proyecto de ML.
- feature-engine emite un `Pandas4Warning` por `drop(inplace=True)`. Es solo un aviso de deprecación y no afecta las predicciones.
- **`conda` en la terminal PowerShell de VS Code:** no se reconocía, porque la política de ejecución de `CurrentUser` estaba en `Undefined` y conda no estaba inicializado.
  - Se le dieron al usuario `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y `conda.exe init powershell`. El modo automático bloquea que Claude ejecute `conda init`.
  - No se ha confirmado si el usuario ya los ejecutó.
  - Mientras tanto se puede usar `& "<python del entorno>" -m uvicorn app.main:app --reload`.
- **Probar la API:** en PowerShell 5.1 usa `Invoke-RestMethod` o `curl.exe`, no `curl`, que es un alias de `Invoke-WebRequest`.

## Estructura

- `app/main.py`: app de FastAPI.
- `app/core/config.py`: `Configuracion` (pydantic-settings, variables de entorno o `.env`).
- `app/core/logging.py`: loguru, a consola y a `logs/api.log`.
- `app/api/rutas/`: un router por grupo de endpoints (`salud.py`, `saludo.py`, `prediccion.py`).
- `app/esquemas/`: modelos Pydantic (`saludo.py` y `prediccion.py`, que tiene `RegistroCasa` con las 79 columnas, alias para `1stFlrSF`, `2ndFlrSF` y `3SsnPorch`, y `REGISTRO_EJEMPLO`).
- `app/servicios/prediccion.py`: `ServicioPrediccion`. `obtener_servicio_prediccion()` lo carga una sola vez, con `lru_cache` y precarga en el `lifespan` de `main.py`.
- `config/pipeline_config.yaml`: copia de `MODEL_FEATURES` y `SALEPRICE_RANGE`.
- `tests/`: pytest con `TestClient`.

## Hallazgos

- **Nulos en `LotFrontage` y `GarageYrBlt`:** el `RandomSampleImputer` del modelo (`seed='general'`) los imputa con un valor que depende del tamaño del lote. Por eso, una casa con esos nulos predicha sola puede diferir de la misma casa predicha en lote (en `test.csv`, 240 filas, hasta unos 20,000 USD). Con la misma fila sola, el resultado es estable. Es un tema del proyecto de ML: considerar `seed='observation'` o un imputador determinista.
- La API tolera categorías desconocidas, tanto nominales como ordinales (`ExterQual="Zz"` predice sin error).
- Las pruebas que necesitan el modelo usan `with TestClient(app)`, para que corra el `lifespan`.

## Pendientes

1. Decidir con el usuario si hace falta un endpoint de predicción por lote.
2. ~~Remoto en GitHub~~ ✅ (2026-12-05).
   - El repo público es `https://github.com/robfarfan/house-pricing-pd-2026-api`, sin token en la URL.
   - `main` sigue a `origin/main`, con el primer commit `52f8bc3`.
   - GitHub había creado un "Initial commit" con un README de una línea. El usuario pidió reemplazarlo, y se hizo con `--force-with-lease`.
   - Desde aquí, el trabajo nuevo va en ramas y los PR se crean con un enlace prellenado.
3. (Proyecto de ML) Revisar el imputador aleatorio; ver Hallazgos.

## Convenciones

- PEP 8 a 79 columnas (`pycodestyle --max-line-length=79 app tests`), type hints y docstrings estilo Google.
- Commits sin línea de atribución; commit y push solo cuando el usuario lo pida.
- Cada librería nueva se instala en `env_house_pricing_api` y se agrega a `requirements.txt` con `==versión`, en orden alfabético.
