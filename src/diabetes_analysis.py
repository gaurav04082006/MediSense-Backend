import pandas as pd

# Load diabetes dataset
df = pd.read_csv("data/diabetes.csv")

# Display basic information
print("Dataset loaded successfully!")
print("Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())
print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nTarget Distribution:")
print(df["Outcome"].value_counts())
print("\nMissing Values:")
print(df.isnull().sum())

print("\nZero Values:")
print((df == 0).sum())

# -----------------------------
# Step 5: Data Preprocessing
# -----------------------------

# Columns where zero can represent a missing/invalid measurement
zero_as_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Replace zero values with NaN
df[zero_as_missing] = df[zero_as_missing].replace(0, pd.NA)

print("\nMissing Values After Zero Handling:")
print(df.isnull().sum())

# Fill missing values using median
for column in zero_as_missing:
    df[column] = df[column].fillna(df[column].median())

print("\nMissing Values After Median Imputation:")
print(df.isnull().sum())

# Separate features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("\nFeatures (X):")
print(X.columns.tolist())

print("\nTarget (y):")
print(y.name)

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)

from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining and Testing Data:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

from sklearn.preprocessing import StandardScaler

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling:")
print("X_train_scaled shape:", X_train_scaled.shape)
print("X_test_scaled shape :", X_test_scaled.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# -----------------------------
# Step 8: Model Training
# -----------------------------

# Logistic Regression
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_scaled, y_train)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)

# Support Vector Machine
svm_model = SVC(
    probability=True,
    random_state=42
)
svm_model.fit(X_train_scaled, y_train)

print("\nModels trained successfully!")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Predictions
lr_pred = lr_model.predict(X_test_scaled)
rf_pred = rf_model.predict(X_test)
svm_pred = svm_model.predict(X_test_scaled)


# Evaluation function
def evaluate_model(name, y_true, y_pred):
    print(f"\n{name}")
    print("-" * 30)
    print("Accuracy :", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred), 4))
    print("Recall   :", round(recall_score(y_true, y_pred), 4))
    print("F1-Score :", round(f1_score(y_true, y_pred), 4))


# Evaluate all models
evaluate_model("Logistic Regression", y_test, lr_pred)
evaluate_model("Random Forest", y_test, rf_pred)
evaluate_model("SVM", y_test, svm_pred)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# # Confusion matrices
# models_predictions = {
#     "Logistic Regression": (y_test, lr_pred),
#     "Random Forest": (y_test, rf_pred),
#     "SVM": (y_test, svm_pred)
# }

# for name, (actual, predicted) in models_predictions.items():
#     cm = confusion_matrix(actual, predicted)

#     print(f"\n{name} Confusion Matrix:")
#     print(cm)

#     disp = ConfusionMatrixDisplay(
#         confusion_matrix=cm,
#         display_labels=["No Diabetes", "Diabetes"]
#     )

#     disp.plot()
#     plt.title(f"{name} - Confusion Matrix")
#     plt.show()

    # print("\n========== FINAL MODEL COMPARISON ==========")

for name, model, X_eval in [
    ("Logistic Regression", lr_model, X_test_scaled),
    ("Random Forest", rf_model, X_test),
    ("SVM", svm_model, X_test_scaled)
]:
    predictions = model.predict(X_eval)

    print(f"\n{name}")
    print("Accuracy :", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions), 4))
    print("Recall   :", round(recall_score(y_test, predictions), 4))
    print("F1-Score :", round(f1_score(y_test, predictions), 4))

    import joblib
import os

# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# Save Random Forest model
joblib.dump(rf_model, "models/diabetes_model.pkl")

print("\nRandom Forest model saved successfully!")
