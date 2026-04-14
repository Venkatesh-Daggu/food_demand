import streamlit as st
import pickle
import pandas as pd
import holidays
from datetime import date

# ============================
# PAGE CONFIG
# ============================
st.set_page_config(page_title="Food Demand Predictor", layout="centered")

# ============================
# LOAD FILES
# ============================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

with open("features.pkl", "rb") as f:
    features = pickle.load(f)

with open("last_history.pkl", "rb") as f:
    last_history = pickle.load(f)

# ============================
# TITLE
# ============================
st.title("🍽️ Restaurant Food Demand Prediction")
st.write("Predict expected sales, preparation quantity, and waste estimate for a food item.")

# ============================
# HELPERS
# ============================
def encode_item(item_name):
    le = encoders["Item"]
    return int(le.transform([item_name])[0])

def get_is_holiday(selected_date):
    india_holidays = holidays.India()
    ts = pd.Timestamp(selected_date)
    return 1 if (ts in india_holidays or ts.weekday() == 6) else 0

def get_history(item_name):
    item_enc = encode_item(item_name)

    row = last_history[last_history["Item"] == item_enc]

    if row.empty:
        return {
            "previous_day_sales": 0.0,
            "previous_week_sales": 0.0,
            "same_day_last_month": 0.0,
            "avg_last_7_days": 0.0,
            "item_avg_sales": 0.0
        }

    row = row.iloc[0]

    return {
        "previous_day_sales": float(row["previous_day_sales"]),
        "previous_week_sales": float(row["previous_week_sales"]),
        "same_day_last_month": float(row["same_day_last_month"]),
        "avg_last_7_days": float(row["avg_last_7_days"]),
        "item_avg_sales": float(row["item_avg_sales"])
    }

def apply_weather_adjustment(prediction, weather_type):
    weather_type = weather_type.lower()

    if weather_type == "rainy":
        prediction *= 0.92
    elif weather_type == "sunny":
        prediction *= 1.05
    elif weather_type == "cloudy":
        prediction *= 1.02
    elif weather_type == "hot":
        prediction *= 0.95
    elif weather_type == "cold":
        prediction *= 1.03

    return max(prediction, 0)

# ============================
# ITEM LIST WITH REAL NAMES
# ============================
item_list = sorted(list(encoders["Item"].classes_))

# ============================
# INPUTS
# ============================
selected_date = st.date_input("📅 Select Date", value=date.today())
item_name = st.selectbox("🍛 Select Item", item_list)

weather_type = st.selectbox(
    "🌦️ Select Weather",
    ["Normal", "Sunny", "Cloudy", "Rainy", "Hot", "Cold"]
)

buffer_percent = st.slider(
    "📦 Extra Preparation Buffer (%)",
    min_value=0,
    max_value=30,
    value=10
)

# ============================
# PREDICT BUTTON
# ============================
if st.button("🔮 Predict Demand"):
    try:
        ts = pd.Timestamp(selected_date)

        day_of_week = ts.weekday()
        month = ts.month
        is_holiday = get_is_holiday(ts)

        item_enc = encode_item(item_name)
        hist = get_history(item_name)

        input_df = pd.DataFrame([{
            "Item": item_enc,
            "day_of_week": day_of_week,
            "month": month,
            "is_holiday": is_holiday,
            "previous_day_sales": hist["previous_day_sales"],
            "previous_week_sales": hist["previous_week_sales"],
            "same_day_last_month": hist["same_day_last_month"],
            "avg_last_7_days": hist["avg_last_7_days"],
            "item_avg_sales": hist["item_avg_sales"]
        }])

        input_df = input_df[features]

        base_prediction = model.predict(input_df)[0]
        final_prediction = apply_weather_adjustment(base_prediction, weather_type)

        expected_sales = max(0, round(final_prediction))
        prepare_quantity = max(0, round(final_prediction * (1 + buffer_percent / 100)))
        estimated_waste = max(0, prepare_quantity - expected_sales)

        # ============================
        # RESULTS
        # ============================
        st.subheader("📊 Prediction Result")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Expected Sales", f"{expected_sales} items")

        with col2:
            st.metric("Prepare Quantity", f"{prepare_quantity} items")

        with col3:
            st.metric("Estimated Waste", f"{estimated_waste} items")

        st.subheader("📌 Selected Details")
        st.write(f"**Item:** {item_name}")
        st.write(f"**Date:** {selected_date}")
        st.write(f"**Weather:** {weather_type}")
        st.write(f"**Holiday:** {'Yes' if is_holiday == 1 else 'No'}")

    except Exception as e:
        st.error(f"Error: {e}")