import joblib
import pytest
from pathlib import Path

# Locate saved model
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "classifier.joblib"
)

# Load model
@pytest.fixture
def model():
    return joblib.load(MODEL_PATH)


# Test 1: Model returns a valid category
def test_prediction_category(model):

    prediction = model.predict(["What is Python?"])

    valid_categories = [
        "Python",
        "Machine Learning",
        "GenAI",
        "DSA"
    ]

    assert prediction[0] in valid_categories


# Test 2: Probabilities add up to 1
def test_prediction_probabilities(model):

    probabilities = model.predict_proba(
        ["Explain machine learning"]
    )[0]

    assert sum(probabilities) == pytest.approx(1.0)


# Test 3: Model supports multiple questions
def test_multiple_predictions(model):

    questions = [
        "What is Python?",
        "Explain binary search"
    ]

    predictions = model.predict(questions)

    assert len(predictions) == 2