import pandas as pd

# Load Liver Disease dataset
df = pd.read_csv("data/liver.csv")

print("Dataset Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nTarget Column: Dataset")
print(df["Dataset"].value_counts().sort_index())

# -----------------------------
# Handle Missing Values
# -----------------------------

# Fill missing values using median
df["Albumin_and_Globulin_Ratio"] = (
    df["Albumin_and_Globulin_Ratio"]
    .fillna(df["Albumin_and_Globulin_Ratio"].median())
)

print("\nMissing Values After Handling:")
print(df.isnull().sum())


# -----------------------------
# Convert Target to Binary
# -----------------------------

# Dataset:
# 1 = Liver Disease
# 2 = No Liver Disease

df["target"] = (df["Dataset"] == 1).astype(int)

# Remove original target column
df = df.drop(columns=["Dataset"])

print("\nBinary Target Distribution:")
print(df["target"].value_counts().sort_index())

# -----------------------------
# Separate Features and Target
# -----------------------------

X = df.drop(columns=["target"])
y = df["target"]

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFeatures:")
print(X.columns.tolist())


# -----------------------------
# Train/Test Split
# -----------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

# -----------------------------
# Encode Categorical Feature
# -----------------------------

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

categorical_features = ["Gender"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

print("\nEncoded Training Shape:", X_train_encoded.shape)
print("Encoded Testing Shape:", X_test_encoded.shape)

# -----------------------------
# Feature Scaling
# -----------------------------

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_encoded)
X_test_scaled = scaler.transform(X_test_encoded)

print("\nScaled Training Shape:", X_train_scaled.shape)
print("Scaled Testing Shape:", X_test_scaled.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train_encoded, y_train)

# SVM
svm_model = SVC(
    probability=True,
    random_state=42
)
svm_model.fit(X_train_scaled, y_train)

print("\nModels trained successfully!")

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Predictions
lr_pred = lr_model.predict(X_test_scaled)
rf_pred = rf_model.predict(X_test_encoded)
svm_pred = svm_model.predict(X_test_scaled)

# Evaluation function
def evaluate_model(name, y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"\n{name}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")


evaluate_model("Logistic Regression", y_test, lr_pred)
evaluate_model("Random Forest", y_test, rf_pred)
evaluate_model("SVM", y_test, svm_pred)

import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump(lr_model, "models/liver_model.pkl")
joblib.dump(preprocessor, "models/liver_preprocessor.pkl")
joblib.dump(scaler, "models/liver_scaler.pkl")

print("\nLiver model and preprocessing files saved successfully!")