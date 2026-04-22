from pydantic import BaseModel, Field, field_validator

class HousingInput(BaseModel):
    MedInc: float = Field(..., gt=0, example=3.87)
    HouseAge: float = Field(..., ge=0, le=100, example=25.0)
    AveRooms: float = Field(..., gt=0, le=50, example=5.2)
    AveBedrms: float = Field(..., gt=0, le=20, example=1.1)
    Population: float = Field(..., gt=0, example=1200.0)
    AveOccup: float = Field(..., gt=0, le=20, example=3.0)
    Latitude: float = Field(..., ge=32.0, le=42.0, example=37.88)
    Longitude: float = Field(..., ge=-125.0, le=-114.0, example=-122.23)

    @field_validator("AveBedrms")
    @classmethod
    def bedrooms_less_than_rooms(cls, v, info):
        if "AveRooms" in info.data and v > info.data["AveRooms"]:
            raise ValueError("AveBedrms cannot be greater than AveRooms")
        return v

class HousingOutput(BaseModel):
    predicted_price: float
    predicted_price_formatted: str
    version: str