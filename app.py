
from contextlib import asynccontextmanager

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel


model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    model = joblib.load("model.joblib")
    print("Machine failure model loaded successfully!")

    yield

    model = None


app = FastAPI(lifespan=lifespan)


class MachineData(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: MachineData):

    input_data = pd.DataFrame([{
        "air_temp_k": data.air_temp_k,
        "process_temp_k": data.process_temp_k,
        "rotational_speed_rpm": data.rotational_speed_rpm,
        "torque_nm": data.torque_nm,
        "tool_wear_min": data.tool_wear_min
    }])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    failure_index = list(model.classes_).index(1)
    failure_probability = probabilities[failure_index]

    return {
        "prediction": int(prediction),
        "failure_probability": float(failure_probability)
    }
