"""
Real Estate Price Predictor — Streamlit app
Loads a model trained from scratch with Batch Gradient Descent (see the companion
Colab notebook: real_estate_price_predictor.ipynb) and serves live predictions for
California housing districts.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Real Estate Price Predictor", page_icon="🏡", layout="centered")

# ---------------------------------------------------------------------------
# Load model artifact
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifact(path="model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

try:
    artifact = load_artifact()
except FileNotFoundError:
    st.error(
        "`model.pkl` not found. Train the model in the Colab notebook "
        "(real_estate_price_predictor.ipynb), download model.pkl, and place it "
        "in the same folder as this app.py."
    )
    st.stop()

weights = artifact["weights"]
bias = artifact["bias"]
X_mean = artifact["X_mean"]
X_std = artifact["X_std"]
y_mean = artifact["y_mean"]
y_std = artifact["y_std"]
medians = artifact["medians"]
feature_cols = artifact["feature_cols"]
ocean_categories = artifact["ocean_proximity_categories"]


def build_feature_vector(longitude, latitude, housing_median_age, total_rooms,
                          total_bedrooms, population, households, median_income,
                          ocean_proximity):
    rooms_per_household = total_rooms / households if households else medians.get("rooms_per_household", 0)
    bedrooms_per_room = total_bedrooms / total_rooms if total_rooms else medians.get("bedrooms_per_room", 0)
    population_per_household = population / households if households else medians.get("population_per_household", 0)

    row = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "rooms_per_household": rooms_per_household,
        "bedrooms_per_room": bedrooms_per_room,
        "population_per_household": population_per_household,
    }
    baseline_cat = ocean_categories[0]
    for cat in ocean_categories:
        if cat == baseline_cat:
            continue
        row[f"ocean_proximity_{cat}"] = 1 if ocean_proximity == cat else 0

    x = np.array([row.get(col, medians.get(col, 0)) for col in feature_cols], dtype=float).reshape(1, -1)
    return x


def predict(x_raw):
    x_scaled = (x_raw - X_mean) / X_std
    y_scaled = x_scaled @ weights + bias
    y_pred = y_scaled * y_std + y_mean
    return float(y_pred.ravel()[0])


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🏡 Real Estate Price Predictor")
st.caption(
    "Linear Regression trained from scratch with Batch Gradient Descent on the "
    "California Housing Prices dataset (1990 census, ~20,640 districts)."
)

with st.form("predict_form"):
    st.subheader("Location")
    col1, col2 = st.columns(2)
    with col1:
        latitude = st.slider("Latitude", 32.5, 42.0, 34.2, step=0.01)
    with col2:
        longitude = st.slider("Longitude", -124.5, -114.0, -118.4, step=0.01)
    ocean_proximity = st.selectbox("Ocean proximity", ocean_categories, index=0)

    st.subheader("Housing stock (district-level totals)")
    col3, col4 = st.columns(2)
    with col3:
        housing_median_age = st.slider("Median age of houses (years)", 1, 55, 25)
        total_rooms = st.number_input("Total rooms in district", min_value=1, value=2000, step=50)
        total_bedrooms = st.number_input("Total bedrooms in district", min_value=1, value=400, step=10)
    with col4:
        population = st.number_input("Population in district", min_value=1, value=1000, step=50)
        households = st.number_input("Households in district", min_value=1, value=350, step=10)
        median_income = st.slider("Median income (in $10,000s)", 0.5, 15.0, 3.9, step=0.1)

    submitted = st.form_submit_button("Predict median house value", use_container_width=True)

if submitted:
    x_raw = build_feature_vector(
        longitude, latitude, housing_median_age, total_rooms,
        total_bedrooms, population, households, median_income, ocean_proximity
    )
    prediction = predict(x_raw)
    prediction = max(prediction, 0)

    st.success(f"### Estimated median house value: **${prediction:,.0f}**")

    st.subheader("Where is this district?")
    map_df = pd.DataFrame({"lat": [latitude], "lon": [longitude]})
    st.map(map_df, zoom=5)

    st.subheader("What's driving this estimate?")
    x_scaled = ((x_raw - X_mean) / X_std).ravel()
    w = weights.ravel()
    idx = {c: i for i, c in enumerate(feature_cols)}
    key_features = ["median_income", "latitude", "longitude", "housing_median_age", "rooms_per_household"]
    labels = ["Median income", "Latitude", "Longitude", "House age", "Rooms/household"]
    contribs = [abs(w[idx[f]] * x_scaled[idx[f]]) for f in key_features]
    other = sum(abs(w[idx[c]] * x_scaled[idx[c]]) for c in feature_cols if c not in key_features)
    labels.append("Other (bedrooms ratio, ocean proximity, etc.)")
    contribs.append(other)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(labels, contribs, color="#55A868")
    ax.set_xlabel("Relative influence on prediction")
    ax.invert_yaxis()
    st.pyplot(fig)

    st.info(
        "In this dataset, median income and location (coastal proximity, latitude) are "
        "typically the strongest price drivers — consistent with real California housing "
        "market patterns from the 1990 census."
    )

st.divider()
st.caption(
    "Model trained on the California Housing Prices dataset (1990 census). "
)
