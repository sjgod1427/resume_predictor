from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib
import os
import re
import io

# Initialize FastAPI app
app = FastAPI()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
MODEL_DIR = os.path.dirname(__file__)
models = {}

def load_models():
    global models
    try:
        models['tfidf'] = joblib.load(os.path.join(MODEL_DIR, 'tfidf.joblib'))
        models['classifier'] = joblib.load(os.path.join(MODEL_DIR, 'classifier.joblib'))
        models['label_encoder'] = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.joblib'))
        models['categories'] = joblib.load(os.path.join(MODEL_DIR, 'categories.joblib'))
    except Exception as e:
        print(f"Error loading models: {e}")

load_models()

def clean_resume(text: str) -> str:
    clean_text = re.sub(r'http\S+\s?', ' ', text)
    clean_text = re.sub(r'RT|cc', ' ', clean_text)
    clean_text = re.sub(r'#\S+\s?', ' ', clean_text)
    clean_text = re.sub(r'@\S+', ' ', clean_text)
    clean_text = re.sub(r'[%s]' % re.escape(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', clean_text)
    clean_text = re.sub(r'[^\x00-\x7f]', ' ', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text)
    return clean_text.strip()

# Response models
class CategoryProbability(BaseModel):
    category: str
    probability: float
    percentage: str

class PredictionResponse(BaseModel):
    predicted_category: str
    confidence: float
    probabilities: List[CategoryProbability]
    top_5_categories: List[CategoryProbability]

class TextAnalysisRequest(BaseModel):
    text: str

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    categories_count: int

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": bool(models),
        "categories_count": len(models.get('categories', []))
    }

@app.get("/api/categories")
async def get_categories():
    if 'categories' not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return models['categories']

def predict_with_probabilities(text: str) -> dict:
    if not models:
        raise HTTPException(status_code=503, detail="Models not loaded")

    cleaned_text = clean_resume(text)
    vectorized = models['tfidf'].transform([cleaned_text])
    vectorized_dense = vectorized.toarray()
    probabilities = models['classifier'].predict_proba(vectorized_dense)[0]

    temperature = 1.5
    smoothed_probs = np.exp(np.log(probabilities + 1e-10) / temperature)
    smoothed_probs = smoothed_probs / smoothed_probs.sum()

    categories = models['categories']
    prob_list = []
    for cat, prob in zip(categories, smoothed_probs):
        prob_list.append(CategoryProbability(
            category=cat,
            probability=round(float(prob), 4),
            percentage=f"{prob * 100:.2f}%"
        ))

    prob_list.sort(key=lambda x: x.probability, reverse=True)

    predicted_idx = np.argmax(smoothed_probs)
    predicted_category = categories[predicted_idx]
    confidence = float(smoothed_probs[predicted_idx])

    return {
        "predicted_category": predicted_category,
        "confidence": round(confidence, 4),
        "probabilities": prob_list,
        "top_5_categories": prob_list[:5],
    }

@app.post("/api/predict-text")
async def predict_from_text(request: TextAnalysisRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    result = predict_with_probabilities(request.text)
    return result

@app.post("/api/predict")
async def predict_from_file(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        text = contents.decode('utf-8', errors='ignore')
        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

    result = predict_with_probabilities(text)
    return result
