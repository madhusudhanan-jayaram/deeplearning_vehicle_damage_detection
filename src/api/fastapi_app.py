

from fastapi import FastAPI, UploadFile, File
from keras.models import load_model
from dl.inference.predictor import predict
import shutil
import os
import uuid

app = FastAPI()

# Load the model once at startup
model = load_model("dl/models/MobileNet_Car_detection.h5")

@app.post("/predict/")
async def predict_damage(file: UploadFile = File(...)):
    # Save the uploaded file to a unique temporary location
    temp_file_path = f"temp_{uuid.uuid4().hex}_{file.filename}"
    file_bytes = await file.read()
    print(f"[DEBUG] First 20 bytes: {file_bytes[:20]}")
    with open(temp_file_path, "wb") as buffer:
        buffer.write(file_bytes)
    try:
        # Run prediction
        result = predict(model, temp_file_path)
        print(f"[DEBUG] Predicted for file: {temp_file_path} -> {result}")
    finally:
        # Remove the temp file
        os.remove(temp_file_path)
    return result
