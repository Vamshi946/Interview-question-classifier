from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import joblib
import os





df = pd.read_csv("data/questions.csv")

questions = df["question"].tolist()
categories = df["category"].tolist()

# 3. Create model
model = Pipeline([
    ("vectorizer", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    questions,
    categories,
    test_size=0.34,
    random_state=42,
    stratify=categories
)

# 5. Train model
model.fit(X_train, y_train)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/classifier.joblib")

print("model saved successfully")
# Get the trained TF-IDF vectorizer
vectorizer = model.named_steps["vectorizer"]

# Get the learned vocabulary
vocabulary = vectorizer.get_feature_names_out()

print("\nTotal learned features:", len(vocabulary))

# Check important technical words
words = [
    "gradient",
    "descent",
    "python",
    "graph",
    "regularization",
    "complexity"
]

for word in words:
    if word in vocabulary:
        print(f"{word}: Learned")
    else:
        print(f"{word}: Not learned")

print("Model training completed!")

# 6. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nTest Results:")

print("Total questions:", len(questions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=model.classes_))

print("\nCategory Order:")
print(model.classes_)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))
#--------------------------

print("\nIncorrect Predictions:")

for question, actual, predicted in zip(
    X_test, y_test, predictions
):
    if actual != predicted:
        print(f"\nQuestion: {question}")
        print(f"Actual: {actual}")
        print(f"Predicted: {predicted}")

for question, actual, predicted in zip(
    X_test, y_test, predictions
):
    print(f"\nQuestion: {question}")
    print(f"Actual: {actual}")
    print(f"Predicted: {predicted}")

# 7. User interaction
# while True:
#     question = input("\nEnter an interview question (or exit): ")

#     if question.lower() == "exit":
#         break

#     prediction = model.predict([question])

#     print("Predicted Category:", prediction[0])