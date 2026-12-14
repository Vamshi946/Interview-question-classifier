import joblib
from pathlib import Path

# 1. Locate the saved model
MODEL_PATH = Path(__file__).resolve().parent / "models" / "classifier.joblib"

# 2. Load the trained model
if not MODEL_PATH.exists():
    print("Model not found! Run train.py first.")
    raise SystemExit(1)

model = joblib.load(MODEL_PATH)

print("Trained model loaded successfully!")
print("INterview classification works perfect")
# 3. Accept questions from user
while True:
    question = input("\nEnter an interview question (or exit): ").strip()

    if question.lower() == "exit":
        break

    if not question:
        print("Please enter a question.")
        continue

    # 4. Predict category
    # Predict category
    prediction = model.predict([question])

    # Get probabilities
    probabilities = model.predict_proba([question])[0]

    # Get category names
    categories = model.classes_

    confidence = max(probabilities)

    if confidence < 0.40:
        print("Note: The model is uncertain about this question.")
    else:
        print("\nPredicted Category:", prediction[0])

    print(f"Highest Probability: {confidence * 100:.2f}%")

    print("\nPrediction Probabilities:")

    for category, probability in zip(categories, probabilities):
        print(f"{category}: {probability * 100:.2f}%")

