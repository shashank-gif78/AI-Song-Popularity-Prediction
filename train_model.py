import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load updated dataset
data = pd.read_csv(r"C:\Users\ranja\Desktop\Song Pred\songs_audio_features_updated.csv")


# Target
y = data["Top10"]

# Features (audio-based)
features = [
    "tempo",
    "spectral_centroid",
    "zero_crossing_rate",
    "mfcc_mean"
]

X = data[features]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train Random Forest
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, rf_model.predict(X_test))

# Save model + scaler
joblib.dump(rf_model, "rf_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Random Forest trained successfully!")
print("Accuracy:", accuracy)