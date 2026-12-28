
import streamlit as st

import joblib
import pandas as pd

from src.preprocessing import preprocess_input

model = joblib.load("models/best_xgb_model.pkl")
scaler = joblib.load("models/scaler.pkl")
from datetime import date, time

st.set_page_config(
    page_title="Flight Fare Predictor",
    page_icon="✈️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f8fc;
}
.title {
    text-align: center;
    color: #1e3a5f;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}
.stButton > button {
    width: 100%;
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="title">✈️ Flight Fare Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict your flight ticket price using Machine Learning</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

st.subheader("Enter Your Flight Details")

# Flight information
col1, col2 = st.columns(2)

with col1:
    airline = st.selectbox(
        "Select Airline",
        [
            "IndiGo",
            "Air India",
            "Jet Airways",
            "SpiceJet",
            "Vistara",
            "Air Asia",
            "GoAir"
        ]
    )

    source = st.selectbox(
        "Departure City",
        ["Delhi", "Kolkata", "Mumbai", "Chennai", "Bangalore"]
    )

    destination = st.selectbox(
        "Destination City",
        ["Cochin", "Delhi", "New Delhi", "Hyderabad",
         "Kolkata", "Bangalore"]
    )

    journey_date = st.date_input(
        "Journey Date",
        value=date.today()
    )

with col2:
    departure_time = st.time_input(
        "Departure Time",
        value=time(8, 0)
    )

    arrival_time = st.time_input(
        "Arrival Time",
        value=time(11, 0)
    )

    total_stops = st.selectbox(
        "Number of Stops",
        [0, 1, 2, 3, 4]
    )

    additional_info = st.selectbox(
        "Additional Information",
        ["No info", "In-flight meal", "Other"]
    )

st.write("")
st.divider()

# Prediction button
if st.button("Predict Flight Fare"):

    if source == destination:
        st.error("Departure and destination cities must be different.")

    else:
        st.success("Flight details submitted successfully!")

        st.write("### Your Flight Details")

        st.write(f"**Airline:** {airline}")
        st.write(f"**From:** {source}")
        st.write(f"**To:** {destination}")
        st.write(f"**Date:** {journey_date}")
        st.write(f"**Stops:** {total_stops}")

        st.info(
            "Frontend is ready. We will connect the trained "
            "Machine Learning model in the next stage."
        )





# Example: input_data should contain the raw user inputs


from datetime import datetime, timedelta

dep = datetime.strptime(departure_time.strftime("%H:%M"), "%H:%M")
arr = datetime.strptime(arrival_time.strftime("%H:%M"), "%H:%M")

if arr < dep:
    arr += timedelta(days=1)

duration = arr - dep

duration_hours = duration.seconds // 3600
duration_minutes = (duration.seconds % 3600) // 60

duration_str = f"{duration_hours}h {duration_minutes}m"

input_data = pd.DataFrame([{
    "Airline": airline,
    "Source": source,
    "Destination": destination,
    "Date_of_Journey": journey_date.strftime("%d/%m/%Y"),
    "Dep_Time": departure_time.strftime("%H:%M"),
    "Arrival_Time": arrival_time.strftime("%H:%M"),
    "Total_Stops": total_stops,
    "Duration": duration_str
}])


processed_data = preprocess_input(input_data)

scaled_data = scaler.transform(processed_data)

prediction = model.predict(scaled_data)

st.success(f"Predicted Flight Fare: ₹{prediction[0]:,.2f}")