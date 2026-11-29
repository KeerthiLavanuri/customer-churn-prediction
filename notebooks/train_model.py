# ==========================================
# CUSTOMER CHURN PREDICTION
# MACHINE LEARNING MODEL TRAINING
# ==========================================

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# STEP 1: Load cleaned dataset

df = pd.read_csv("dataset/cleaned_customer_churn.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# STEP 2: Prepare input and target

df.columns = df.columns.str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.dropna(subset=["Churn"])

X = df.drop(
    columns=["Churn", "customerID"],
    errors="ignore"
)

y = df["Churn"].astype(str).str.strip()


# STEP 3: Identify numerical and categorical columns

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)


# STEP 4: Preprocess numerical features

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# STEP 5: Preprocess categorical features

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# STEP 6: Combine preprocessing

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# STEP 7: Split training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 8: Create machine learning models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2
    )
}


# STEP 9: Train and compare models

best_model = None
best_model_name = None
best_f1 = -1

for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        pos_label="Yes",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        pos_label="Yes",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        pos_label="Yes",
        zero_division=0
    )

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = name


# STEP 10: Save the best model

os.makedirs("model", exist_ok=True)

model_bundle = {
    "model": best_model,
    "feature_columns": X.columns.tolist(),
    "model_name": best_model_name,
    "f1_score": best_f1
}

joblib.dump(
    model_bundle,
    "model/churn_model.pkl"
)


# STEP 11: Display final result

print("\n==============================")
print("MODEL TRAINING COMPLETED!")
print("==============================")

print("Best Model:", best_model_name)
print("Best F1 Score:", round(best_f1, 4))

print("Model saved successfully!")