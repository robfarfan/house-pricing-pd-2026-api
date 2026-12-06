# House Pricing API

API con [FastAPI](https://fastapi.tiangolo.com/) para obtener en línea predicciones del precio de venta de casas, en USD. El modelo es el pipeline de inferencia entrenado en el proyecto [house-pricing-pd-2026-b](https://github.com/robfarfan/house-pricing-pd-2026-b), con datos de la competencia de Kaggle *House Prices: Advanced Regression Techniques*.

El pipeline recibe los datos de la casa tal como vienen, sin transformar: selecciona las features, las imputa, las codifica y las escala, y devuelve el precio ya en dólares. La API solo valida la entrada y llama al modelo.

> **Estado:** predicción individual (`/predict_one_row`) y por lote (`/predict_multiple_rows`) disponibles.

## Estructura

```
house_pricing_api/
├── app/
│   ├── main.py              <- crea la app de FastAPI y registra los routers
│   ├── core/
│   │   ├── config.py        <- rutas y parámetros (variables de entorno o .env)
│   │   └── logging.py       <- logs a consola y a logs/api.log
│   ├── api/rutas/           <- endpoints, un archivo por grupo (salud.py, ...)
│   ├── esquemas/            <- modelos Pydantic de entrada y salida
│   └── servicios/           <- carga del modelo y lógica de predicción
├── config/
│   └── pipeline_config.yaml <- features del modelo y rango válido del precio
├── models/
│   └── pipeline_inferencia.joblib  <- modelo entrenado (copia del proyecto de ML)
├── logs/                    <- logs de la API (no se versionan)
├── tests/                   <- pruebas con pytest y TestClient
├── .env.example             <- plantilla de variables de entorno
├── environment.yml          <- entorno conda
├── requirements.txt         <- dependencias con versión fija
└── pyproject.toml           <- configuración de pytest y ruff
```

## Requisitos

- [Miniconda o Anaconda](https://docs.conda.io/en/latest/miniconda.html)
- Git

Las versiones de `scikit-learn`, `feature-engine`, `pandas`, `numpy` y `pyarrow` deben coincidir con las que se usaron al entrenar el modelo. Si no coinciden, el archivo `.joblib` puede no cargar o predecir mal. Por eso están fijas en `requirements.txt`.

## Instalación

1. Clona el repositorio y entra a la carpeta:

   ```bash
   git clone <URL-del-repositorio>
   cd house_pricing_api
   ```

2. Crea y activa el entorno:

   ```bash
   conda env create -f environment.yml
   conda activate env_house_pricing_api
   ```

3. (Opcional) Copia `.env.example` como `.env` si necesitas cambiar alguna ruta o el nivel de log.

## Ejecución

Desde la raíz del repositorio:

```bash
uvicorn app.main:app --reload
```

- API: http://127.0.0.1:8000
- Documentación interactiva (Swagger): http://127.0.0.1:8000/docs
- Documentación alternativa (ReDoc): http://127.0.0.1:8000/redoc

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/salud` | Indica si la API está arriba y si encuentra el archivo del modelo |
| POST | `/saludar` | Ejemplo: devuelve un saludo con el nombre recibido y la fecha y hora |
| POST | `/predict_one_row` | Predice el precio de venta (USD) de una casa |
| POST | `/predict_multiple_rows` | Predice el precio de venta (USD) de varias casas (hasta 1,000) |

### `GET /salud`

```bash
curl http://127.0.0.1:8000/salud
```

```json
{"estado": "ok", "version": "0.1.0", "modelo_disponible": true}
```

### `POST /predict_one_row`

Recibe **una casa** como un registro crudo de Kaggle: las 79 columnas de `test.csv`, con los mismos nombres. El pipeline selecciona las 30 que usa el modelo.

- Las 79 claves son obligatorias; el valor puede ser `null` y el pipeline lo imputa.
- `Id` es opcional y se devuelve en la respuesta.
- Las columnas numéricas aceptan números o texto numérico (`"896"`).
- Las categóricas aceptan cualquier texto; el pipeline tolera categorías que no vio al entrenar.

El ejemplo completo de entrada está en `/docs` (es la primera fila de `test.csv`, Id 1461). Respuesta:

```json
{
  "id": 1461,
  "uuid": "3f2b9c1e-8d4a-4c55-9b1e-2a7d6f0c8e41",
  "prediction": 120198.62,
  "is_coherent": true,
  "timestamp": "2026-11-30 14:05:32"
}
```

- `id`: el `Id` que se envió, o `null` si no se envió.
- `uuid`: identificador único (UUID4) que la API genera para cada predicción, igual que en `/predict_multiple_rows`. Sirve para rastrearla en `logs/api.log`. La web app lo muestra como "Identificador de la predicción".
- `prediction`: precio predicho en USD, redondeado a 2 decimales.
- `is_coherent`: `true` si la predicción es finita y está dentro del rango de precios de train (34,900 a 755,000 USD). Si no lo es, igual se devuelve, con `false`.
- `timestamp`: fecha y hora local del servidor en que se recibió la solicitud.

| Código | Cuándo |
|---|---|
| 200 | Predicción hecha |
| 422 | Falta una columna, sobra una clave desconocida o hay texto en una columna numérica |
| 500 | El modelo falló al predecir (el detalle queda en `logs/api.log`) |
| 503 | El modelo no se pudo cargar |

> **Nota sobre nulos en `LotFrontage` y `GarageYrBlt`:** el modelo los imputa con un valor aleatorio que depende de cuántas filas se predicen juntas. La API lo compensa: las casas con esos nulos se predicen una por una, también dentro de `/predict_multiple_rows`. Así, una casa da el mismo precio en los dos endpoints, aunque puede diferir del que da el modelo cuando predice todo `test.csv` en un solo lote.

### `POST /predict_multiple_rows`

El body es directamente una **lista** de registros, cada uno como en `/predict_one_row`. Acepta de 1 a 1,000 filas; el máximo se cambia con `MAXIMO_FILAS_LOTE`.

```json
[
  {"Id": 1461, "MSSubClass": 20, "MSZoning": "RH", "...": "..."},
  {"Id": 1462, "MSSubClass": 20, "MSZoning": "RL", "...": "..."}
]
```

Cada fila se valida por separado. Las válidas se predicen y las inválidas vuelven con sus errores, sin predicción. La respuesta trae una entrada por fila, en el orden de la entrada:

```json
{
  "timestamp": "2026-12-05 10:15:02",
  "n_rows": 2,
  "n_valid": 1,
  "n_invalid": 1,
  "n_coherent": 1,
  "predictions": [
    {"index": 0, "uuid": "d9194513-e510-4bf6-87dd-4b9e8b8dc2e7",
     "prediction": 120198.62, "is_coherent": true, "errors": []},
    {"index": 1, "uuid": "bba9181d-ddae-4dc1-9ea4-be12d7824ee7",
     "prediction": null, "is_coherent": null,
     "errors": [{"field": "GrLivArea",
                 "message": "Input should be a valid number, unable to parse string as a number"}]}
  ]
}
```

- `index`: posición de la fila en la lista de entrada, desde 0.
- `uuid`: identificador único que la API genera para cada fila. Sirve para rastrearla en `logs/api.log`. El `Id` de entrada se acepta, pero no se devuelve.
- `errors[].field`: la columna con el problema, o `(fila)` si el elemento no es un objeto JSON.
- `prediction`, `is_coherent` y `timestamp`: igual que en `/predict_one_row`.

| Código | Cuándo |
|---|---|
| 200 | Al menos una fila se predijo |
| 422 | El body no es una lista, está vacía, pasa de 1,000 filas o ninguna fila es válida |
| 500 | El modelo falló al predecir |
| 503 | El modelo no se pudo cargar |

Con 1,000 filas tarda unos 5 segundos, sobre todo por las casas que se predicen una por una.

### Probar con Postman

1. Levanta la API (`uvicorn app.main:app --reload`).
2. Crea una petición `POST` a `http://127.0.0.1:8000/predict_one_row` o a `http://127.0.0.1:8000/predict_multiple_rows`.
3. En **Body**, elige `raw` y luego `JSON`, y pega el registro de ejemplo de `/docs` (en el lote, una lista de registros).

Casos útiles para el lote:

| Lote | Respuesta esperada |
|---|---|
| Dos casas válidas (Id 1461 y 1462) | `200`, `n_valid: 2`, predicciones 120,198.62 y 148,805.80 |
| Una válida, una con `"GrLivArea": "grande"` y una con `LotFrontage` y `GarageYrBlt` en `null` | `200`, `n_valid: 2`, `n_invalid: 1`; la fila inválida trae su error en `GrLivArea` |
| Una sin la clave `GrLivArea` y otra con una clave extra (`"Precio": 100`) | `422`, `"Ninguna fila es válida"`, con los errores por `index` |

## Pruebas

```bash
pytest
pycodestyle --max-line-length=79 app tests
```

## Actualizar el modelo

El modelo se entrena en el proyecto de ML. Para publicar una versión nueva:

1. En el proyecto de ML, ejecuta el notebook de entrenamiento, que regenera `models/pipeline_inferencia.joblib`.
2. Copia ese archivo a `models/` de este repositorio. Si cambiaron las features o el rango del precio, copia también `pipeline_config.yaml` a `config/`.
3. Corre `pytest` y haz commit del modelo nuevo.

## Licencia

MIT
