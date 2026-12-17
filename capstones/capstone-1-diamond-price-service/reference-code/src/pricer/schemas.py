"""Request and response models: the service's contract with its callers."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Cut = Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]
Color = Literal["D", "E", "F", "G", "H", "I", "J"]
Clarity = Literal["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]


class Diamond(BaseModel):
    model_config = ConfigDict(extra="forbid",
                              json_schema_extra={"example": {
                                  "carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "VS2",
                                  "depth": 61.8, "table": 56.0, "x": 5.7, "y": 5.73, "z": 3.53}})

    carat: float = Field(gt=0, le=6, description="Weight in carats")
    cut: Cut
    color: Color
    clarity: Clarity
    depth: float = Field(ge=40, le=80, description="Total depth percentage")
    table: float = Field(ge=40, le=100, description="Width of top relative to widest point, %")
    x: float = Field(gt=0, le=15, description="Length in mm")
    y: float = Field(gt=0, le=60, description="Width in mm")
    z: float = Field(gt=0, le=35, description="Depth in mm")


class Prediction(BaseModel):
    price: float = Field(description="Predicted price in US dollars")
    model_version: str


class BatchRequest(BaseModel):
    diamonds: list[Diamond] = Field(min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    prices: list[float]
    model_version: str
