import pandas as pd
import matplotlib.pyplot as plt
import folium


df = pd.read_csv("Dataset.csv", encoding="latin1")

print(f"Dataset shape: {df.shape}")


# Keep rows with valid coordinates
df = df.dropna(subset=["Latitude", "Longitude"]).copy()

# Remove invalid coordinates
df = df[
    (df["Latitude"] != 0) &
    (df["Longitude"] != 0)
].copy()

print(f"Valid coordinate records: {len(df)}")


plt.figure(figsize=(10, 6))
plt.scatter(
    df["Longitude"],
    df["Latitude"],
    alpha=0.4,
    s=10
)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Worldwide Distribution of Restaurants")
plt.tight_layout()
plt.savefig("restaurant_distribution.png", dpi=300)
plt.show()


city_counts = (
    df["City"]
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10, 6))
city_counts.sort_values().plot(kind="barh")
plt.xlabel("Number of Restaurants")
plt.title("Top 10 Cities by Number of Restaurants")
plt.tight_layout()
plt.savefig("top_10_cities.png", dpi=300)
plt.show()



top_cities = city_counts.index

avg_rating_by_city = (
    df[df["City"].isin(top_cities)]
    .groupby("City")["Aggregate rating"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))
avg_rating_by_city.plot(kind="bar")
plt.ylabel("Average Aggregate Rating")
plt.title("Average Restaurant Rating in Top Cities")
plt.tight_layout()
plt.savefig("average_rating_by_city.png", dpi=300)
plt.show()


price_distribution = (
    df["Price range"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(8, 5))
price_distribution.plot(kind="bar")
plt.xlabel("Price Range (1 = Cheapest, 4 = Most Expensive)")
plt.ylabel("Number of Restaurants")
plt.title("Price Range Distribution")
plt.tight_layout()
plt.savefig("price_range_distribution.png", dpi=300)
plt.show()


all_cuisines = (
    df["Cuisines"]
    .dropna()
    .astype(str)
    .str.split(",")
    .explode()
    .str.strip()
)

top_cuisines = all_cuisines.value_counts().head(10)

plt.figure(figsize=(10, 6))
top_cuisines.sort_values().plot(kind="barh")
plt.xlabel("Number of Restaurants")
plt.title("Top 10 Most Popular Cuisines")
plt.tight_layout()
plt.savefig("top_cuisines.png", dpi=300)
plt.show()



city_summary = (
    df.groupby("City")
    .agg(
        Restaurant_Count=("Restaurant Name", "count"),
        Average_Rating=("Aggregate rating", "mean"),
        Average_Cost_For_Two=("Average Cost for two", "mean"),
        Average_Price_Range=("Price range", "mean")
    )
    .sort_values("Restaurant_Count", ascending=False)
)

city_summary.to_csv("city_summary.csv")




print("Generating interactive map...")

# Center map on mean coordinates
center_lat = df["Latitude"].mean()
center_lon = df["Longitude"].mean()

restaurant_map = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=2
)

# Top 200 highest-rated restaurants
top_restaurants = (
    df.sort_values(
        ["Aggregate rating", "Votes"],
        ascending=False
    )
    .head(200)
)

for _, row in top_restaurants.iterrows():
    popup_text = (
        f"<b>{row['Restaurant Name']}</b><br>"
        f"City: {row['City']}<br>"
        f"Rating: {row['Aggregate rating']}<br>"
        f"Cuisine: {row['Cuisines']}"
    )

    folium.CircleMarker(
        location=[row["Latitude"], row["Longitude"]],
        radius=4,
        popup=popup_text,
        fill=True
    ).add_to(restaurant_map)

restaurant_map.save("restaurant_map.html")
print("Saved: restaurant_map.html")




print(
    f"Total Restaurants Analysed: {len(df)}"
)

print(
    f"Number of Cities: {df['City'].nunique()}"
)

print(
    f"Most Common City: "
    f"{df['City'].value_counts().idxmax()}"
)

print(
    f"Most Popular Cuisine: "
    f"{top_cuisines.index[0]}"
)

print(
    f"Average Rating: "
    f"{df['Aggregate rating'].mean():.2f}"
)

print(
    f"Average Cost for Two: "
    f"{df['Average Cost for two'].mean():.2f}"
)


