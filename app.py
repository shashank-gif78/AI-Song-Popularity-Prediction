import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI Song Popularity Prediction", layout="centered")

st.title("🎵 AI Song Popularity Prediction")
st.write("Analyze real songs from the dataset and predict Top 10 potential.")

st.divider()

# ---------------- LOAD FILES ----------------
model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

data = pd.read_csv("songs_audio_features_updated.csv")

# ---------------- FILTER SECTION ----------------
st.subheader("Filter Songs")

filter_option = st.radio(
    "Select Category",
    ["All Songs", "Top 10 Songs Only", "Not Top 10 Only"]
)

if filter_option == "Top 10 Songs Only":
    filtered_data = data[data["Top10"] == 1].copy()
elif filter_option == "Not Top 10 Only":
    filtered_data = data[data["Top10"] == 0].copy()
else:
    filtered_data = data.copy()

# Create display column safely
filtered_data["display_name"] = (
    filtered_data["songtitle"].astype(str) + " - " +
    filtered_data["artistname"].astype(str)
)

selected_song = st.selectbox("Choose Song", filtered_data["display_name"])

selected_row = filtered_data[
    filtered_data["display_name"] == selected_song
].iloc[0]

st.divider()

# ---------------- SONG DETAILS ----------------
st.subheader("Song Details")

col1, col2 = st.columns(2)

with col1:
    st.write("🎵 Song:", selected_row["songtitle"])
    st.write("👤 Artist:", selected_row["artistname"])

with col2:
    st.write("🎼 Tempo:", round(selected_row["tempo"], 2))
    st.write("🎧 Spectral Centroid:", round(selected_row["spectral_centroid"], 2))

actual = selected_row["Top10"]

st.write(
    "Actual Chart Status:",
    "🔥 Top 10" if actual == 1 else "Not Top 10"
)

st.divider()

# ---------------- PREDICTION ----------------
if st.button("Predict with Random Forest"):

    input_data = pd.DataFrame([{
        "tempo": selected_row["tempo"],
        "spectral_centroid": selected_row["spectral_centroid"],
        "zero_crossing_rate": selected_row["zero_crossing_rate"],
        "mfcc_mean": selected_row["mfcc_mean"]
    }])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    confidence = probability[0][1] * 100

    st.subheader("Model Prediction")

    if prediction[0] == 1:
        st.success("🔥 Model predicts: Top 10")
    else:
        st.error("😐 Model predicts: Not Top 10")

    st.metric("Confidence", f"{confidence:.2f}%")

    # Compare with actual
    if prediction[0] == actual:
        st.success("✅ Prediction Correct")
    else:
        st.error("❌ Prediction Incorrect")