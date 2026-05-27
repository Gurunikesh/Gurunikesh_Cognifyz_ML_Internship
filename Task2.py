import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


df = pd.read_csv("Dataset.csv", encoding="latin1")

print(f"Dataset shape: {df.shape}")


required_columns = [
    "Restaurant Name",
    "Cuisines",
    "Price range",
    "Aggregate rating",
    "City",
    "Average Cost for two",
    "Votes"
]

# Keep only available columns
available_columns = [col for col in required_columns if col in df.columns]
df = df[available_columns].copy()

# Remove rows with missing cuisines
df = df.dropna(subset=["Cuisines"])

# Fill missing values
if "Price range" in df.columns:
    df["Price range"] = df["Price range"].fillna(1)

if "Aggregate rating" in df.columns:
    df["Aggregate rating"] = df["Aggregate rating"].fillna(0)

if "Votes" in df.columns:
    df["Votes"] = df["Votes"].fillna(0)

# Remove duplicate restaurant entries
df = df.drop_duplicates(
    subset=["Restaurant Name", "City", "Cuisines"]
).reset_index(drop=True)

# Combine cuisines and price range as recommendation criteria
df["combined_features"] = (
    df["Cuisines"].astype(str).str.lower()
    + " price_" +
    df["Price range"].astype(str)
)

# Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words="english")
feature_matrix = vectorizer.fit_transform(df["combined_features"])

# Compute cosine similarity between all restaurants
similarity_matrix = cosine_similarity(feature_matrix)


def recommend_restaurants(
    preferred_cuisine,
    preferred_price_range=None,
    top_n=10,
    min_rating=3.5
):
    """
    Recommend restaurants based on cuisine and price range.
    """

    preferred_cuisine = preferred_cuisine.lower()

    # Filter by cuisine
    filtered = df[
        df["Cuisines"].str.lower().str.contains(
            preferred_cuisine,
            na=False
        )
    ].copy()

    # Filter by price range if provided
    if preferred_price_range is not None:
        filtered = filtered[
            filtered["Price range"] == preferred_price_range
        ]

    # Filter by minimum rating
    filtered = filtered[
        filtered["Aggregate rating"] >= min_rating
    ]

    # If no results
    if filtered.empty:
        print("\nNo restaurants found for your criteria.")
        return pd.DataFrame()

    # Ranking score:
    # higher rating + more votes
    filtered["score"] = (
        filtered["Aggregate rating"] * 10
        + filtered["Votes"] / 100
    )

    # Sort by score
    recommendations = (
        filtered
        .sort_values(
            by=["score", "Aggregate rating", "Votes"],
            ascending=False
        )
        .head(top_n)
    )

    # Columns to display
    display_columns = [
        "Restaurant Name",
        "Cuisines",
        "City",
        "Price range",
        "Aggregate rating",
        "Average Cost for two",
        "Votes"
    ]

    display_columns = [
        col for col in display_columns if col in recommendations.columns
    ]

    return recommendations[display_columns]




print("RESTAURANT RECOMMENDATION SYSTEM")
print("--------------------------------")
print("\nExample cuisines:")
example_cuisines = (
    df["Cuisines"]
    .dropna()
    .astype(str)
    .str.split(",")
    .explode()
    .str.strip()
    .value_counts()
    .head(20)
    .index
    .tolist()
)

print(", ".join(example_cuisines))

preferred_cuisine = input("\nEnter your preferred cuisine (e.g., North Indian): ").strip()

price_input = input("Enter preferred price range (1-4) or press Enter to skip: ").strip()

if price_input == "":
    preferred_price_range = None
else:
    preferred_price_range = int(price_input)

top_n_input = input("How many recommendations do you want? (default 10): ").strip()

if top_n_input == "":
    top_n = 10
else:
    top_n = int(top_n_input)


recommendations = recommend_restaurants(
    preferred_cuisine=preferred_cuisine,
    preferred_price_range=preferred_price_range,
    top_n=top_n
)


if not recommendations.empty:
    print("\nTop Recommended Restaurants:\n")
    print(recommendations.to_string(index=False))

    # Save to CSV
    recommendations.to_csv("restaurant_recommendations.csv",index=False)

    print("\nRecommendations saved " )

