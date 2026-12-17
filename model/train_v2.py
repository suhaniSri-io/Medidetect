import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import LabelEncoder

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "training_data_expanded.csv"
MODEL_OUT = BASE / "disease_model_improved.pkl"
ENCODER_OUT = BASE / "feature_encoder_improved.pkl"
METRICS_OUT = BASE / "model_metrics.json"

df = pd.read_csv(DATA)
SYMPTOMS = [c for c in df.columns if c not in ("disease", "source")]
X = df[SYMPTOMS]
le = LabelEncoder()
y = le.fit_transform(df["disease"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

candidates = {
    "RandomForest": (
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"n_estimators": [200, 400], "max_depth": [None, 10], "min_samples_leaf": [1, 2]},
    ),
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        {"C": [0.1, 1, 10]},
    ),
    "BernoulliNB": (
        BernoulliNB(),
        {"alpha": [0.1, 0.5, 1.0]},
    ),
}

# Choose the model using cross-validation on the TRAINING part only
cv_scores = {}
best_estimators = {}
for name, (estimator, grid) in candidates.items():
    search = GridSearchCV(estimator, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    search.fit(X_train, y_train)
    cv_scores[name] = search.best_score_
    best_estimators[name] = search.best_estimator_
    print(f"{name:20s} CV macro F1 = {search.best_score_:.4f}  {search.best_params_}")

best_name = max(cv_scores, key=cv_scores.get)
model = best_estimators[best_name]

# Final score on the held-out test set (measured before the full refit)
model.fit(X_train, y_train)
test_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)
test_f1 = f1_score(y_test, test_pred, average="macro")

print(f"\nSelected model: {best_name}")
print(f"Test accuracy:  {test_acc:.2%}")
print(f"Test macro F1:  {test_f1:.4f}\n")
print(classification_report(y_test, test_pred, target_names=le.classes_, zero_division=0))

# Refit on all rows so the app uses the most data
model.fit(X, y)

with MODEL_OUT.open("wb") as f:
    pickle.dump(model, f)
with ENCODER_OUT.open("wb") as f:
    pickle.dump({"label_encoder": le, "symptom_columns": SYMPTOMS}, f)

METRICS_OUT.write_text(json.dumps({
    "selected_model": best_name,
    "cv_macro_f1": round(cv_scores[best_name], 4),
    "test_accuracy": round(test_acc, 4),
    "test_macro_f1": round(test_f1, 4),
    "rows_total": len(df),
    "rows_original": int((df["source"] == "original").sum()),
    "rows_generated": int((df["source"] == "generated").sum()),
    "n_symptoms": len(SYMPTOMS),
    "n_diseases": len(le.classes_),
    "note": "Generated rows are synthetic; results describe the dataset, not real patients.",
}, indent=4))

print("Saved model, encoder, and metrics.")