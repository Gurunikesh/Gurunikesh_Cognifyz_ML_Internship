import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)



df = pd.read_csv("Dataset.csv", encoding="latin1")

print(f"Dataset shape: {df.shape}")

# Take only the first cuisine from entries like:
# "North Indian, Chinese"
df = df.dropna(subset=["Cuisines"]).copy()

df["Primary Cuisine"] = (
    df["Cuisines"]
    .astype(str)
    .apply(lambda x: x.split(",")[0].strip())
)

# Remove rare cuisines with fewer than 20 samples
cuisine_counts = df["Primary Cuisine"].value_counts()
valid_cuisines = cuisine_counts[cuisine_counts >= 20].index

df = df[df["Primary Cuisine"].isin(valid_cuisines)].copy()

print(f"Number of cuisine classes: {df['Primary Cuisine'].nunique()}")


target = "Primary Cuisine"

candidate_features = [
    "Country Code",
    "City",
    "Locality",
    "Longitude",
    "Latitude",
    "Average Cost for two",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Switch to order menu",
    "Price range",
    "Votes",
    "Aggregate rating"
]

features = [col for col in candidate_features if col in df.columns]

X = df[features]
y = df[target]


label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Save class names
class_names = label_encoder.classes_


numeric_features = (
    X.select_dtypes(include=["int64", "float64"])
    .columns
    .tolist()
)

categorical_features = (
    X.select_dtypes(include=["object"])
    .columns
    .tolist()
)



numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)


model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])



print("\nTraining Random Forest Classifier...")
pipeline.fit(X_train, y_train)


y_pred = pipeline.predict(X_test)



accuracy = accuracy_score(y_test, y_pred)

print("CUISINE CLASSIFICATION RESULTS")

print(f"Accuracy: {accuracy:.4f}")

# Convert labels back to cuisine names
y_test_labels = label_encoder.inverse_transform(y_test)
y_pred_labels = label_encoder.inverse_transform(y_pred)

print("\nClassification Report:")
print(
    classification_report(
        y_test_labels,
        y_pred_labels,
        zero_division=0
    )
)

# Save classification report
with open("classification_report.txt", "w", encoding="utf-8") as f:
    f.write(f"Accuracy: {accuracy:.4f}\n\n")
    f.write(
        classification_report(
            y_test_labels,
            y_pred_labels,
            zero_division=0
        )
    )


print("\nGenerating feature importance plot...")

preprocessor_fitted = pipeline.named_steps["preprocessor"]

feature_names = []

# Numeric features
feature_names.extend(numeric_features)

# Encoded categorical feature names
if categorical_features:
    encoder = (
        preprocessor_fitted
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )
    encoded_names = encoder.get_feature_names_out(
        categorical_features
    )
    feature_names.extend(encoded_names)

# Importances
importances = pipeline.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

top_features = (
    importance_df
    .sort_values("Importance", ascending=False)
    .head(20)
)

# Plot
plt.figure(figsize=(10, 8))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Top 20 Features for Cuisine Classification")
plt.tight_layout()
plt.savefig("cuisine_feature_importance.png", dpi=300)
plt.show()



joblib.dump(pipeline, "cuisine_classifier.pkl")
joblib.dump(label_encoder, "cuisine_label_encoder.pkl")

