import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

# 1. Locate files
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "classifier.joblib"
DATA_PATH = BASE_DIR / "data" / "validation.csv"

# 2. Load trained model
model = joblib.load(MODEL_PATH)

# 3. Load validation dataset
df = pd.read_csv(DATA_PATH)

questions = df["question"].tolist()
actual_categories = df["category"].tolist()

# 4. Get model predictions and probabilities
predictions = model.predict(questions)
probabilities = model.predict_proba(questions)
# 5. Compare different thresholds

thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

print("\nThreshold Comparison:")

for threshold in thresholds:

    final_predictions = []

    for prediction, probability in zip(predictions, probabilities):

        confidence = max(probability)

        if confidence < threshold:
            final_predictions.append("Unknown")
        else:
            final_predictions.append(prediction)

    accuracy = accuracy_score(actual_categories, final_predictions)

    print(
        f"Threshold: {threshold:.2f} | "
        f"Validation Accuracy: {accuracy * 100:.2f}%"
    )
