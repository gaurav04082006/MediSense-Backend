import pandas as pd

df = pd.read_csv("data/cleanned.csv")

print("Dataset Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nTarget Column: num")
print(df["num"].value_counts().sort_index())

# Convert target into binary classification
df["target"] = (df["num"] > 0).astype(int)

# Remove original target column
df = df.drop(columns=["num"])

print("\nBinary Target Distribution:")
print(df["target"].value_counts().sort_index())

# Separate features and target
X = df.drop(columns=["target"])
y = df["target"]

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFeatures:")
print(X.columns.tolist())

from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets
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

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Categorical and numerical columns
categorical_features = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang"
]

numerical_features = [
    "age",
    "trestbps",
    "chol",
    "thalch",
    "oldpeak"
]

# Encode categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

print("\nEncoded Training Shape:", X_train_encoded.shape)
print("Encoded Testing Shape:", X_test_encoded.shape)

from sklearn.preprocessing import StandardScaler

# Convert encoded data to dense arrays


# Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_encoded)
X_test_scaled = scaler.transform(X_test_encoded)

print("\nScaled Training Shape:", X_train_scaled.shape)
print("Scaled Testing Shape:", X_test_scaled.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Train Logistic Regression
logistic_model = LogisticRegression(random_state=42, max_iter=1000)
logistic_model.fit(X_train_scaled, y_train)

# Train Random Forest
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
random_forest_model.fit(X_train_encoded, y_train)

# Train SVM
svm_model = SVC(
    probability=True,
    random_state=42
)
svm_model.fit(X_train_scaled, y_train)

print("\nAll three models trained successfully!")

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Predictions
logistic_pred = logistic_model.predict(X_test_scaled)
random_forest_pred = random_forest_model.predict(X_test_encoded)
svm_pred = svm_model.predict(X_test_scaled)

# Function to calculate metrics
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


# Evaluate all models
evaluate_model("Logistic Regression", y_test, logistic_pred)
evaluate_model("Random Forest", y_test, random_forest_pred)
evaluate_model("SVM", y_test, svm_pred)

import joblib

# Save preprocessing objects
joblib.dump(preprocessor, "models/heart_preprocessor.pkl")
joblib.dump(scaler, "models/heart_scaler.pkl")

# Save selected model
joblib.dump(logistic_model, "models/heart_model.pkl")

print("\nHeart Disease model saved successfully!")