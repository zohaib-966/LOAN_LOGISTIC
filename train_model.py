# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- 1) Load dataset ----------
# Make sure loan_dataset.csv is in the same folder
df = pd.read_csv("loan_dataset.csv")
print("Dataset shape:", df.shape)
print(df.head())

# ---------- 2) Define features and target ----------
# Adjust these names if your CSV columns differ
features = ['age', 'income', 'loan_amount', 'credit_score', 'employment_years', 'num_defaults']
target = 'target'   # 0 = approve / low risk, 1 = reject / high risk

# Basic check
if any(col not in df.columns for col in features + [target]):
    missing = [c for c in features + [target] if c not in df.columns]
    raise ValueError(f"Missing columns in CSV: {missing}")

X = df[features].copy()
y = df[target].copy()

# ---------- 3) Preprocessing: scale features ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- 4) Train-test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, stratify=y, random_state=42
)

# ---------- 5) Train Logistic Regression ----------
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# ---------- 6) Evaluate ----------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\nEvaluation on test set:")
print(f"Accuracy: {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall: {rec:.3f}")
print(f"F1 Score: {f1:.3f}")
print(f"AUC: {auc:.3f}")
print("Confusion Matrix:\n", cm)

# ---------- 7) Save model & scaler ----------
joblib.dump(model, "model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("Saved model.joblib and scaler.joblib")

# ---------- 8) Save ROC and Confusion Matrix plots for quick inspection ----------
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.close()

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

print("Saved roc_curve.png and confusion_matrix.png")