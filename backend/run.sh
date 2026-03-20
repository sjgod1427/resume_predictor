#!/bin/bash

# Resume Predictor Backend Startup Script

echo "=== Resume Category Predictor Backend ==="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt -q

# Download NLTK data
echo "Downloading NLTK data..."
python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('stopwords', quiet=True)"

# Check if models exist
if [ ! -f "models/classifier.joblib" ]; then
    echo ""
    echo "Models not found. Training model..."
    python3 model_trainer.py
fi

echo ""
echo "Starting FastAPI server on http://localhost:8000"
echo "API docs available at http://localhost:8000/docs"
echo ""

# Run the server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
