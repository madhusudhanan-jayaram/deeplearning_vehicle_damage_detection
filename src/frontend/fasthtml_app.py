import requests
import base64
import os
from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.responses import RedirectResponse

app = FastAPI()

# Mount static directory for CSS/images if needed
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))

BACKEND_URL = os.environ.get("PREDICT_URL", "http://127.0.0.1:8000/predict")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None, "image_data": None})

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    contents = await file.read()
    files = {"file": (file.filename, contents, file.content_type)}
    response = requests.post(BACKEND_URL, files=files)
    result = response.json() if response.ok else {"error": "Prediction failed."}
    buetified_result = None
    damaged_prob = result.get("damage_probability", 0) * 100
    no_damage_prob = result.get("no_damage_probability", 0) * 100
    if damaged_prob > no_damage_prob:
        buetified_result = f"Damaged ({damaged_prob:.2f}% confidence)"
    else:
        buetified_result = f"Not Damaged ({no_damage_prob:.2f}% confidence)"
    image_data = base64.b64encode(contents).decode("utf-8")
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": buetified_result, "raw_result": result, "image_data": image_data, "filename": file.filename}
    )

# For local dev: run with `uvicorn frontend.fasthtml_app:app --reload`
