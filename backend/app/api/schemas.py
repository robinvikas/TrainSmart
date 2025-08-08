from pydantic import BaseModel
from typing import List

class Point(BaseModel):
    x: float
    y: float
    t: float

class PredictionResponse(BaseModel):
    predicted_points: List[Point]
    metadata: dict
