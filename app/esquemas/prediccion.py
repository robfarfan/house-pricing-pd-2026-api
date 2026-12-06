"""Esquemas de los endpoints de predicción.

``/predict_one_row`` recibe un registro y ``/predict_multiple_rows``
una lista de registros. Cada registro viene crudo, como en Kaggle
(*House Prices*): las 79 columnas de ``test.csv``, con los mismos
nombres. Las claves son
obligatorias, pero el valor puede ser ``null``: el pipeline imputa los
faltantes y él mismo selecciona las 30 columnas que usa el modelo.

Los nombres de los atributos siguen a Kaggle, no a PEP 8, para que el
JSON coincida con los datos originales. Las tres columnas que empiezan
con un dígito (``1stFlrSF``, ``2ndFlrSF`` y ``3SsnPorch``) no son
nombres válidos en Python y se reciben mediante un alias.
"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

REGISTRO_EJEMPLO: dict[str, Any] = {
    "Id": 1461, "MSSubClass": 20, "MSZoning": "RH", "LotFrontage": 80.0,
    "LotArea": 11622, "Street": "Pave", "Alley": None, "LotShape": "Reg",
    "LandContour": "Lvl", "Utilities": "AllPub", "LotConfig": "Inside",
    "LandSlope": "Gtl", "Neighborhood": "NAmes", "Condition1": "Feedr",
    "Condition2": "Norm", "BldgType": "1Fam", "HouseStyle": "1Story",
    "OverallQual": 5, "OverallCond": 6, "YearBuilt": 1961,
    "YearRemodAdd": 1961, "RoofStyle": "Gable", "RoofMatl": "CompShg",
    "Exterior1st": "VinylSd", "Exterior2nd": "VinylSd",
    "MasVnrType": None, "MasVnrArea": 0.0, "ExterQual": "TA",
    "ExterCond": "TA", "Foundation": "CBlock", "BsmtQual": "TA",
    "BsmtCond": "TA", "BsmtExposure": "No", "BsmtFinType1": "Rec",
    "BsmtFinSF1": 468.0, "BsmtFinType2": "LwQ", "BsmtFinSF2": 144.0,
    "BsmtUnfSF": 270.0, "TotalBsmtSF": 882.0, "Heating": "GasA",
    "HeatingQC": "TA", "CentralAir": "Y", "Electrical": "SBrkr",
    "1stFlrSF": 896, "2ndFlrSF": 0, "LowQualFinSF": 0, "GrLivArea": 896,
    "BsmtFullBath": 0, "BsmtHalfBath": 0, "FullBath": 1, "HalfBath": 0,
    "BedroomAbvGr": 2, "KitchenAbvGr": 1, "KitchenQual": "TA",
    "TotRmsAbvGrd": 5, "Functional": "Typ", "Fireplaces": 0,
    "FireplaceQu": None, "GarageType": "Attchd", "GarageYrBlt": 1961,
    "GarageFinish": "Unf", "GarageCars": 1, "GarageArea": 730.0,
    "GarageQual": "TA", "GarageCond": "TA", "PavedDrive": "Y",
    "WoodDeckSF": 140, "OpenPorchSF": 0, "EnclosedPorch": 0,
    "3SsnPorch": 0, "ScreenPorch": 120, "PoolArea": 0, "PoolQC": None,
    "Fence": "MnPrv", "MiscFeature": None, "MiscVal": 0, "MoSold": 6,
    "YrSold": 2010, "SaleType": "WD", "SaleCondition": "Normal",
}
"""Primera fila de ``test.csv`` (Id 1461), usada como ejemplo."""

REGISTRO_EJEMPLO_2: dict[str, Any] = {
    "Id": 1462, "MSSubClass": 20, "MSZoning": "RL", "LotFrontage": 81.0,
    "LotArea": 14267, "Street": "Pave", "Alley": None, "LotShape": "IR1",
    "LandContour": "Lvl", "Utilities": "AllPub", "LotConfig": "Corner",
    "LandSlope": "Gtl", "Neighborhood": "NAmes", "Condition1": "Norm",
    "Condition2": "Norm", "BldgType": "1Fam", "HouseStyle": "1Story",
    "OverallQual": 6, "OverallCond": 6, "YearBuilt": 1958,
    "YearRemodAdd": 1958, "RoofStyle": "Hip", "RoofMatl": "CompShg",
    "Exterior1st": "Wd Sdng", "Exterior2nd": "Wd Sdng",
    "MasVnrType": "BrkFace", "MasVnrArea": 108.0, "ExterQual": "TA",
    "ExterCond": "TA", "Foundation": "CBlock", "BsmtQual": "TA",
    "BsmtCond": "TA", "BsmtExposure": "No", "BsmtFinType1": "ALQ",
    "BsmtFinSF1": 923.0, "BsmtFinType2": "Unf", "BsmtFinSF2": 0.0,
    "BsmtUnfSF": 406.0, "TotalBsmtSF": 1329.0, "Heating": "GasA",
    "HeatingQC": "TA", "CentralAir": "Y", "Electrical": "SBrkr",
    "1stFlrSF": 1329, "2ndFlrSF": 0, "LowQualFinSF": 0, "GrLivArea": 1329,
    "BsmtFullBath": 0, "BsmtHalfBath": 0, "FullBath": 1, "HalfBath": 1,
    "BedroomAbvGr": 3, "KitchenAbvGr": 1, "KitchenQual": "Gd",
    "TotRmsAbvGrd": 6, "Functional": "Typ", "Fireplaces": 0,
    "FireplaceQu": None, "GarageType": "Attchd", "GarageYrBlt": 1958,
    "GarageFinish": "Unf", "GarageCars": 1, "GarageArea": 312.0,
    "GarageQual": "TA", "GarageCond": "TA", "PavedDrive": "Y",
    "WoodDeckSF": 393, "OpenPorchSF": 36, "EnclosedPorch": 0,
    "3SsnPorch": 0, "ScreenPorch": 0, "PoolArea": 0, "PoolQC": None,
    "Fence": None, "MiscFeature": "Gar2", "MiscVal": 12500, "MoSold": 6,
    "YrSold": 2010, "SaleType": "WD", "SaleCondition": "Normal",
}
"""Segunda fila de ``test.csv`` (Id 1462), usada como ejemplo."""


class RegistroCasa(BaseModel):
    """Registro crudo de una casa, con las 79 columnas de Kaggle.

    Todas las claves son obligatorias y el valor puede ser ``null``.
    Las numéricas aceptan números o textos numéricos (``"1500"``); un
    texto no numérico da 422. Las categóricas aceptan cualquier texto,
    porque el pipeline tolera categorías que no vio al entrenar. Una
    clave que no sea de Kaggle da 422, para detectar errores de
    escritura. ``Id`` es opcional y solo sirve para identificar la casa
    en la respuesta y en el log.

    El significado de cada columna está en ``data_description.txt`` de
    la competencia de Kaggle.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={"examples": [REGISTRO_EJEMPLO]},
    )

    Id: int | None = None
    MSSubClass: int | None
    MSZoning: str | None
    LotFrontage: float | None
    LotArea: float | None
    Street: str | None
    Alley: str | None
    LotShape: str | None
    LandContour: str | None
    Utilities: str | None
    LotConfig: str | None
    LandSlope: str | None
    Neighborhood: str | None
    Condition1: str | None
    Condition2: str | None
    BldgType: str | None
    HouseStyle: str | None
    OverallQual: int | None
    OverallCond: int | None
    YearBuilt: int | None
    YearRemodAdd: int | None
    RoofStyle: str | None
    RoofMatl: str | None
    Exterior1st: str | None
    Exterior2nd: str | None
    MasVnrType: str | None
    MasVnrArea: float | None
    ExterQual: str | None
    ExterCond: str | None
    Foundation: str | None
    BsmtQual: str | None
    BsmtCond: str | None
    BsmtExposure: str | None
    BsmtFinType1: str | None
    BsmtFinSF1: float | None
    BsmtFinType2: str | None
    BsmtFinSF2: float | None
    BsmtUnfSF: float | None
    TotalBsmtSF: float | None
    Heating: str | None
    HeatingQC: str | None
    CentralAir: str | None
    Electrical: str | None
    FirstFlrSF: float | None = Field(alias="1stFlrSF")
    SecondFlrSF: float | None = Field(alias="2ndFlrSF")
    LowQualFinSF: float | None
    GrLivArea: float | None
    BsmtFullBath: int | None
    BsmtHalfBath: int | None
    FullBath: int | None
    HalfBath: int | None
    BedroomAbvGr: int | None
    KitchenAbvGr: int | None
    KitchenQual: str | None
    TotRmsAbvGrd: int | None
    Functional: str | None
    Fireplaces: int | None
    FireplaceQu: str | None
    GarageType: str | None
    GarageYrBlt: int | None
    GarageFinish: str | None
    GarageCars: int | None
    GarageArea: float | None
    GarageQual: str | None
    GarageCond: str | None
    PavedDrive: str | None
    WoodDeckSF: float | None
    OpenPorchSF: float | None
    EnclosedPorch: float | None
    ThreeSsnPorch: float | None = Field(alias="3SsnPorch")
    ScreenPorch: float | None
    PoolArea: float | None
    PoolQC: str | None
    Fence: str | None
    MiscFeature: str | None
    MiscVal: float | None
    MoSold: int | None
    YrSold: int | None
    SaleType: str | None
    SaleCondition: str | None

    def a_columnas_kaggle(self) -> dict[str, Any]:
        """Devuelve el registro con los nombres de Kaggle, sin ``Id``.

        Returns:
            Diccionario ``{columna: valor}`` con las 79 columnas, en el
            orden de ``test.csv``.
        """
        return self.model_dump(by_alias=True, exclude={"Id"})


class RespuestaPrediccion(BaseModel):
    """Respuesta de /predict_one_row.

    Attributes:
        id: ``Id`` recibido en la entrada, o ``null`` si no se envió.
        uuid: Identificador único que la API genera para esta
            predicción (UUID4), igual que en ``/predict_multiple_rows``.
        prediction: Precio de venta predicho, en USD.
        is_coherent: ``True`` si la predicción es finita y está dentro
            del rango de precios de train (``SALEPRICE_RANGE``).
        timestamp: Fecha y hora local en que se recibió la solicitud,
            con formato ``AAAA-MM-DD HH:MM:SS``.
    """

    id: int | None = Field(examples=[1461])
    uuid: UUID
    prediction: float = Field(examples=[120198.62])
    is_coherent: bool = Field(examples=[True])
    timestamp: str = Field(examples=["2026-11-30 14:05:32"])


class ErrorCampo(BaseModel):
    """Un error de validación de una fila.

    Attributes:
        field: Columna con el problema, o ``(fila)`` si el problema es
            la fila completa (por ejemplo, no es un objeto JSON).
        message: Descripción del problema, en el texto de Pydantic.
    """

    field: str = Field(examples=["GrLivArea"])
    message: str = Field(examples=["Input should be a valid number"])


class PrediccionFila(BaseModel):
    """Resultado de una fila en /predict_multiple_rows.

    Attributes:
        index: Posición de la fila en la lista de entrada, desde 0.
        uuid: Identificador único que la API genera para esta fila.
        prediction: Precio predicho en USD, o ``null`` si la fila es
            inválida.
        is_coherent: Si la predicción es finita y está dentro de
            ``SALEPRICE_RANGE``, o ``null`` si la fila es inválida.
        errors: Errores de validación; vacía si la fila es válida.
    """

    index: int = Field(examples=[0])
    uuid: UUID
    prediction: float | None = Field(examples=[120198.62])
    is_coherent: bool | None = Field(examples=[True])
    errors: list[ErrorCampo] = Field(default_factory=list)


class RespuestaPrediccionMultiple(BaseModel):
    """Respuesta de /predict_multiple_rows.

    Attributes:
        timestamp: Fecha y hora local en que se recibió la solicitud,
            con formato ``AAAA-MM-DD HH:MM:SS``.
        n_rows: Filas recibidas.
        n_valid: Filas válidas, que se predijeron.
        n_invalid: Filas inválidas, que no se predijeron.
        n_coherent: Predicciones coherentes.
        predictions: Una entrada por fila, en el orden de la entrada.
    """

    timestamp: str = Field(examples=["2026-12-05 10:15:02"])
    n_rows: int
    n_valid: int
    n_invalid: int
    n_coherent: int
    predictions: list[PrediccionFila]
