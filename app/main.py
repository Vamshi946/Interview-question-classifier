from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from pathlib import Path

app = FastAPI(title="Interview Question Classifier")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "classifier.joblib"

model = joblib.load(MODEL_PATH)

THRESHOLD = 0.40


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "ML Classifier API is running"}


@app.post("/predict")
def predict(request: QuestionRequest):

    probabilities = model.predict_proba(
        [request.question]
    )[0]

    confidence = float(max(probabilities))

    category = model.classes_[probabilities.argmax()]

    if confidence < THRESHOLD:
        category = "Unknown"

    return {
        "question": request.question,
        "category": category,
        "confidence": round(confidence, 4)
    }
