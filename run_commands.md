## 0. Train the Model
From the `src` directory:
```
python -m dl.scripts.run_train
```
- This will load your data, build the model, train it, and save the trained model to the models directory.

# Run Commands for Vehicle Damage Detection Project

## 1. Backend (FastAPI)
From the `src` directory:
```
uvicorn api.fastapi_app:app --reload
```
- This starts the FastAPI backend at http://127.0.0.1:8000

## 2. Frontend (Streamlit)
From the project root directory:
```
streamlit run src/frontend/vehicle_damage_app.py
```
- This starts the Streamlit frontend at http://localhost:8501

## 3. Python Prediction Script (for testing)
From the `src` directory:
```
python -m dl.scripts.run_predict
```
- This runs the standalone Python script to test predictions directly.

## 3. Frontend (FastHTML)
From the `src` directory:
```
python frontend/fasthtml_app.py
```
- This starts the FastHTML frontend at http://localhost:8502 (or opens in your browser).
- You can override the backend URL with the environment variable `PREDICT_URL` if needed.

---

**Note:**
- Make sure your Python environment is activated (e.g., `conda activate aiml`).
- The backend (FastAPI) must be running for the frontend to work.
- Adjust paths if your directory structure changes.
