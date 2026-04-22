from pydantic import BaseModel, Field

SPECIES_MAP = {0: "setosa", 1: "versicolor", 2: "virginica"}

class IrisInput(BaseModel):
    sepal_length: float = Field(...,gt=0, le=10, example=5.1)
    sepal_width: float = Field(...,gt=0, le=6, example=3.5)
    petal_length: float = Field(..., gt=0, le=8, example=1.4)
    petal_width: float = Field(..., gt=0, le=4, example=0.2)

class IrisOutput(BaseModel):
    prediction: int
    species: str
    probabilities: dict
    version: str