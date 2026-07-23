import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("=" * 60)
print("      DISEASE PREDICTION MODEL")
print("=" * 60)

# Load Dataset
dataset = load_breast_cancer(as_frame=True)
df = dataset.frame

# Save Dataset
df.to_csv("data/breast_cancer_dataset.csv", index=False)

print("\nDataset Loaded Successfully!")
print(df.head())

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=10000),
    "Support Vector Machine": SVC(),
    "Random Forest": RandomForestClassifier(random_state=42)
}

accuracy_list = []

best_model = None
best_accuracy = 0
best_model_name = ""

for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    print(f"{name} Accuracy : {accuracy*100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

    accuracy_list.append(accuracy * 100)

print("\nClassification Report\n")
print(classification_report(y_test, best_model.predict(X_test)))

# Save Best Model
joblib.dump(best_model, "models/disease_prediction_model.pkl")

# Accuracy Graph
plt.figure(figsize=(8,5))
plt.bar(models.keys(), accuracy_list)
plt.title("Disease Prediction Model Accuracy")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.savefig("reports/model_accuracy.png")
plt.show()

print("\n===================================")
print("Best Model :", best_model_name)
print(f"Accuracy   : {best_accuracy*100:.2f}%")
print("Model Saved Successfully!")
print("===================================")