# spam_detection.py
# Author: M. Bharat Kumar
# Project: Email Spam Detection using NLP and ML
# Runs in VS Code directly

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import joblib

# ------------- CONFIG -------------
DATA_PATH = "data/spam.csv"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ------------- LOAD DATA -------------
print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH, encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'text']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

print("\n✅ Dataset sample:")
print(df.head())
print("\n📊 Label distribution:\n", df['label'].value_counts())

# ------------- SPLIT DATA -------------
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, stratify=df['label'], random_state=42
)
print(f"\n✅ Data split complete: Train={len(X_train)} | Test={len(X_test)}")

# ------------- TF-IDF VECTORIZE -------------
print("\n⚙️ Converting text to TF-IDF features...")
tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Save TF-IDF model
joblib.dump(tfidf, os.path.join(RESULTS_DIR, "tfidf_vectorizer.joblib"))

# ------------- MODEL 1: LOGISTIC REGRESSION -------------
print("\n🤖 Training Logistic Regression model...")
lr = LogisticRegression(max_iter=1000, solver='liblinear')
lr.fit(X_train_tfidf, y_train)
y_pred_lr = lr.predict(X_test_tfidf)

acc_lr = accuracy_score(y_test, y_pred_lr)
print(f"\n✅ Logistic Regression Accuracy: {acc_lr:.4f}")
print(classification_report(y_test, y_pred_lr, digits=4))

cm_lr = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_lr.png"))
plt.close()

# Save model
joblib.dump(lr, os.path.join(RESULTS_DIR, "logistic_model.joblib"))

# ------------- MODEL 2: RANDOM FOREST -------------
print("\n🌲 Training Random Forest model...")
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_tfidf, y_train)
y_pred_rf = rf.predict(X_test_tfidf)

acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"\n✅ Random Forest Accuracy: {acc_rf:.4f}")
print(classification_report(y_test, y_pred_rf, digits=4))

cm_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_rf.png"))
plt.close()

# Save model
joblib.dump(rf, os.path.join(RESULTS_DIR, "randomforest_model.joblib"))

# ------------- SUMMARY -------------
summary = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [acc_lr, acc_rf]
})
summary.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
print("\n📈 Summary saved to results/summary.csv")
print(summary)

# ------------- MULTIPLE TEST CASES -------------
print("\n🧪 Testing Phase: Multiple Test Cases\n")

# Define multiple messages to test (you can add more)
test_cases = [
    "Congratulations! You have won a free ticket to Bahamas. Claim now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! Your account has been suspended. Verify your details immediately.",
    "Can you send me the project files?",
    "You have been selected for a $1000 Walmart gift card. Click the link to claim.",
    "Hi mom, I'll call you in 10 minutes.",
    "Exclusive offer just for you, lowest car insurance rates. Call now!"
]

# Convert test cases to TF-IDF
test_tfidf = tfidf.transform(test_cases)

# Predictions
pred_lr = lr.predict(test_tfidf)
pred_rf = rf.predict(test_tfidf)

# Display results in a table
results = []
for i, msg in enumerate(test_cases):
    label_lr = "SPAM" if pred_lr[i] == 1 else "HAM"
    label_rf = "SPAM" if pred_rf[i] == 1 else "HAM"
    results.append([msg[:60] + ("..." if len(msg) > 60 else ""), label_lr, label_rf])

df_results = pd.DataFrame(results, columns=["Test Message (truncated)", "LR Prediction", "RF Prediction"])
print(df_results.to_string(index=False))

# Save test case results
df_results.to_csv(os.path.join(RESULTS_DIR, "testcase_results.csv"), index=False)
print("\n📁 Test case results saved to results/testcase_results.csv")

print("\n🎯 Training, evaluation, and testing complete! Check the 'results/' folder for output files and screenshots.")
