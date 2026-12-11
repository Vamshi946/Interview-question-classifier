# ML Training Recap: Interview Question Classifier

**Learner:** Vamshi Macharla  
**Project:** Interview Question Classifier  
**Purpose:** A practical AI/ML engineering portfolio project, built without Ollama.

## 1. What we built

A supervised machine-learning classifier that takes an interview question and predicts one of four categories: **Python, Machine Learning, GenAI, DSA**.

```text
Labeled questions + categories
          |
          v
   Train / test split
          |
          v
 TF-IDF text vectorizer
          |
          v
 Logistic Regression classifier
          |
          v
  Predicted category
```

We are **training our own classifier using existing algorithms**, not training a language model from scratch and not using Ollama.

## 2. Key concepts in plain language

| Concept | Meaning in this project |
|---|---|
| Supervised learning | Train with questions (inputs) and known categories (labels). |
| Dataset | Collection of labeled question examples, stored in `data/questions.csv`. |
| Feature | Numeric representation of a word or character pattern. |
| TF-IDF | Converts text into numerical features based on terms in the training vocabulary. |
| Logistic Regression | Learns weights for features to predict a category. |
| `fit()` | Learns vocabulary and classifier parameters from training data. |
| `predict()` | Uses learned parameters for inference; it does not retrain. |
| Generalization | Predicting correctly on new, unseen questions. |
| Overfitting | Performing well on training examples but poorly on unseen examples. |
| Train-test split | Keep some labeled examples out of training to evaluate on unseen data. |
| Accuracy | Correct predictions divided by all test predictions. |
| Precision | Of questions predicted as a category, how many actually belong to it? |
| Recall | Of questions actually in a category, how many were found? |
| F1-score | Harmonic mean of precision and recall. |
| Confusion matrix | Rows are actual labels, columns are predicted labels. |
| Out-of-vocabulary (OOV) | A word absent from training vocabulary cannot contribute a word-level TF-IDF feature at inference. |
| Error analysis | Inspect wrong predictions to form hypotheses about model weaknesses. |
| Fine-tuning | Further training an already pretrained model, distinct from this classifier project. |

## 3. What we actually observed

### Initial experiment: 12 questions
- 3 labeled questions per category.
- Stratified split with `test_size=0.25` failed: 3 test rows cannot cover 4 classes.
- Changed test fraction to `0.34`, giving 5 test questions.
- **Test accuracy: 40% (2/5 correct).**

### Expanded dataset: 100 questions
- 25 examples per category, generated with `create_dataset.py` into `data/questions.csv`.
- **Test accuracy: 64.71% (22/34 correct)** with the reported split.
- The improvement is encouraging but **not a controlled apples-to-apples comparison**: test examples changed.
- The dataset is manually constructed and small; these metrics are not production-quality evidence.

### Reported confusion matrix

Rows = actual; columns = predicted. Order: DSA, GenAI, Machine Learning, Python.

| Actual / Predicted | DSA | GenAI | ML | Python |
|---|---:|---:|---:|---:|
| DSA | 3 | 6 | 0 | 0 |
| GenAI | 0 | 8 | 0 | 0 |
| ML | 0 | 5 | 4 | 0 |
| Python | 1 | 0 | 0 | 7 |

**What it shows:** The classifier often overpredicts GenAI. GenAI recall was 100% (8/8), but precision was only about 42% (8/19). Python had 7/8 correct. Accuracy alone hid these differences.

### Error examples
- `What is gradient descent?` -> predicted GenAI, actual ML.
- `What is time complexity?` -> predicted GenAI, actual DSA.
- `Explain graph traversal` -> predicted GenAI, actual DSA.
- `Explain list comprehension` -> predicted DSA, actual Python.

### Feature experiments
- Word TF-IDF baseline: **64.71%**.
- Added word bigrams and sublinear term frequency: **64.71%**.
- Added English stop-word removal: **64.71%**.
- These changes produced the same reported predictions; tuning does not guarantee improvement.
- Character-level TF-IDF (`analyzer='char_wb'`, `ngram_range=(3,5)`) was proposed but **no results have been reported yet**.

### Vocabulary investigation
The trained word-level vectorizer reported **190 features**. `python` was present, while `gradient`, `descent`, `graph`, `regularization`, and `complexity` were absent. Since those terms did not appear in the training vocabulary, they could not directly inform the word-level classifier for test questions. This is a plausible cause of some errors, not a complete proof of every misclassification.

## 4. Code patterns to remember

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Read labeled data
df = pd.read_csv('data/questions.csv')
X = df['question'].tolist()
y = df['category'].tolist()

# Split before fitting the vectorizer to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.34, random_state=42, stratify=y
)

model = Pipeline([
    ('vectorizer', TfidfVectorizer()),
    ('classifier', LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print('Accuracy:', accuracy_score(y_test, predictions))
print('Labels:', model.classes_)
print(confusion_matrix(y_test, predictions, labels=model.classes_))
print(classification_report(y_test, predictions, zero_division=0))
```

**Accuracy example:** 15 correct out of 20 = `15 / 20 * 100 = 75%`.

## 5. Lessons from troubleshooting

- A CSV appearing empty in VS Code was caused by two `questions.csv` files: one at project root and another in `data/`. Keep only the intended `data/questions.csv`.
- Calculate evaluation metrics **once after training**, outside the interactive `while` loop.
- Avoid printing the same test results twice; keep a dedicated loop for errors.
- Unknown inputs such as `good` can still get a category because the classifier must choose among known labels. A trustworthy `Unknown` option needs deliberate design and evaluation; a probability threshold alone is not sufficient.
- Do **not** move misclassified test examples into training and then report performance on the same test set. That would contaminate evaluation.

## 6. Interview-ready explanation

> I built a supervised text-classification model using scikit-learn. I created a labeled dataset of technical interview questions, transformed text into TF-IDF features, and trained a Logistic Regression classifier. I used a stratified train-test split and evaluated accuracy, precision, recall, F1, and a confusion matrix. Error analysis showed that unseen technical terms and limited training coverage contributed to misclassifications. I experimented with word n-grams and stop-word removal, documented that they did not improve the observed test accuracy, and planned further controlled evaluation.

## 7. Next steps for a GitHub-ready project

- [x] Train initial classifier.
- [x] Create CSV dataset with 100 labeled examples.
- [x] Train-test split and evaluate.
- [x] Analyze confusion matrix and errors.
- [x] Inspect TF-IDF vocabulary.
- [ ] Test character-level features and record results.
- [ ] Use a validation strategy for tuning and reserve an untouched final test set.
- [ ] Expand with diverse, non-duplicate questions and realistic unknown inputs.
- [ ] Save the fitted pipeline with `joblib`.
- [ ] Add a prediction CLI / FastAPI endpoint and automated tests.
- [ ] Add README, requirements, .gitignore, and push to GitHub.

## 8. Quick recap questions

1. What is the difference between `fit()` and `predict()`?
2. Why do we split before fitting TF-IDF?
3. Why did 25% stratified testing fail for 12 questions and 4 classes?
4. If 22 out of 34 predictions are correct, what is accuracy?
5. How can GenAI recall be 100% while precision is only 42%?
6. Why might a word-level model misclassify `gradient descent` when both terms are OOV?
7. Why doesn't adding more data guarantee 100% accuracy?
8. Why shouldn't we repeatedly tune on the final test set?

**Core takeaway:** Train -> Evaluate -> Inspect mistakes -> Form a hypothesis -> Change one thing -> Re-evaluate fairly. This is the ML engineering workflow.
