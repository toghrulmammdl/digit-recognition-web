from typing import List
import uuid

import tensorflow as tf
import numpy as np
model = tf.keras.models.load_model("Number_detector_model.h5")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title = "Number Detection API", version = "1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Hello there"}

class PredictRequest(BaseModel):
    pixels: List[float] = Field(..., description="28x28 image")

class PredictResponse(BaseModel):
    image_id: str
    prediction: int
    confidence: float
    probs: List[float]

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if len(request.pixels) != 784:
        return {"error": "Input image must have 784 pixels (28x28)"}
    
    x = np.array(request.pixels, dtype=np.float32).reshape(1, 28, 28, 1)
    
    mn = min(request.pixels)
    mx = max(request.pixels)
    if mn < 0.0 or mx > 1.0:
        return {"error": "Input image pixels must be between 0 and 1"}

    probs = model.predict(x)[0]
    prediction = int(np.argmax(probs))
    confidence = float(np.max(probs))
    return PredictResponse(image_id=str(uuid.uuid4()), prediction=prediction, confidence=confidence, probs=probs)
