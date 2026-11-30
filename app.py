from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict_one

# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"

model = None


# ==========================================
# 2. LOAD MODEL AT STARTUP
# ==========================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")

    model = load_model(MODEL_PATH)

    print("Model loaded successfully!")

    yield


# ==========================================
# 3. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting bank customer churn",
    version="1.0.0",
    lifespan=lifespan,
)


# ==========================================
# 4. PYDANTIC INPUT SCHEMA
# ==========================================


class CustomerFeatures(BaseModel):
    CreditScore: int
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# ==========================================
# 5. PREDICTION ENDPOINT
# ==========================================


@app.post("/predict")
def predict(customer: CustomerFeatures):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    try:
        features = customer.model_dump()

        prediction = predict_one(model, features)

        return {"prediction": prediction}

    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        ) from error
