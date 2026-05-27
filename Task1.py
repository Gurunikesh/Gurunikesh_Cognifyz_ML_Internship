import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import mean_squared_error, r2_score


# LOAD DATA


df = pd.read_csv("Dataset.csv")

print(f"Dataset shape: {df.shape}")
print("Columns:")
print(df.columns.tolist())


# SELECT FEATURES AND TARGET

target = "Aggregate rating"

# Candidate columns that are useful for prediction
candidate_features = [
    "Country Code",
    "City",
    "Locality",
    "Longitude",
    "Latitude",
    "Cuisines",
    "Average Cost for two",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Switch to order menu",
    "Price range",
    "Votes"
]

# Keep only columns that actually exist in the dataset
features = [col for col in candidate_features if col in df.columns]

print("\nSelected features:")
print(features)

# Remove rows where target is missing
df = df.dropna(subset=[target])

X = df[features]
y = df[target]


# IDENTIFY NUMERIC AND CATEGORICAL COLUMNS

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("\nNumeric features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# PREPROCESSING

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


# TRAIN / TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# 6. DEFINE MODELS

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


results = {}
best_model_name = None
best_r2 = -np.inf
best_pipeline = None



for name, model in models.items():
    print(f"Training {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results[name] = {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

    print(f"{name}")
    print(f"  MSE : {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²  : {r2:.4f}")
    print()

    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_pipeline = pipeline


print(f"Best Model: {best_model_name}")
print(f"Best R² Score: {best_r2:.4f}")



joblib.dump(best_pipeline, "best_rating_model.pkl")



results_df = pd.DataFrame(results).T
results_df.to_csv("model_comparison_results.csv")


if best_model_name in ["Random Forest", "Gradient Boosting"]:
    print("\nGenerating feature importance plot...")

    # Get transformed feature names
    preprocessor_fitted = best_pipeline.named_steps["preprocessor"]

    feature_names = []

    # Numeric feature names
    feature_names.extend(numeric_features)

    # Categorical encoded names
    if categorical_features:
        encoder = (
            preprocessor_fitted
            .named_transformers_["cat"]
            .named_steps["encoder"]
        )
        encoded_names = encoder.get_feature_names_out(categorical_features)
        feature_names.extend(encoded_names)

    # Importances
    model = best_pipeline.named_steps["model"]
    importances = model.feature_importances_

    # Create dataframe
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    # Top 20 features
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
    plt.title(f"Top 20 Important Features ({best_model_name})")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=300)
    plt.show()

   


print("\nSample Predictions:")
sample_predictions = best_pipeline.predict(X_test.iloc[:5])

for i in range(5):
    actual = y_test.iloc[i]
    predicted = sample_predictions[i]
    print(
        f"Sample {i+1}: "
        f"Actual = {actual:.2f}, "
        f"Predicted = {predicted:.2f}"
    )
