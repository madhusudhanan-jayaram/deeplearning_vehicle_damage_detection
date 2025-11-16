## Vehicle Damage Detection

This project provides a deep learning-based vehicle damage detection system with a FastAPI backend and a professional HTML frontend.

### Features
- Deep learning model for vehicle damage classification
- FastAPI backend for prediction
- Modern HTML frontend (FastAPI + Jinja2) with file upload
- Customizable UI/UX

### Project Structure
```
src/
	api/                # FastAPI backend
	dl/                 # Deep learning code, models, scripts
	frontend/           # HTML frontend (FastAPI app, templates, static)
```

### Setup
1. **Clone the repository**
2. **Install dependencies** (activate your conda environment, e.g. `conda activate aiml`)
3. **Install required Python packages:**
	 - `pip install -r requirements.txt` (if available)
	 - Or manually: `pip install fastapi uvicorn requests jinja2 python-multipart keras` (and others as needed)

### Usage

#### 1. Train the Model
From the `src` directory:
```
python -m dl.scripts.run_train
```

#### 2. Start the Backend (FastAPI)
From the `src` directory:
```
uvicorn api.fastapi_app:app --reload
```
The backend will be available at http://127.0.0.1:8000

#### 3. Start the Frontend (HTML)
From the `src` directory:
```
uvicorn frontend.fasthtml_app:app --reload --port 8502
```
Then open [http://localhost:8502](http://localhost:8502) in your browser.

#### 4. Usage
- Upload an image of a vehicle.
- The backend will return the prediction (damaged/not damaged) and confidence.
- The frontend displays the uploaded image (prediction text can be enabled/disabled in the template).

### Customization
- To change the frontend port, use the `--port` option with uvicorn.
- To hide/show prediction results, edit `src/frontend/templates/index.html`.
- To change backend URL, set the `PREDICT_URL` environment variable before starting the frontend.

### Notes
- Ensure the backend is running before using the frontend.
- Adjust paths if your directory structure changes.
