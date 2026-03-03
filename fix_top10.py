import pandas as pd

# Load dataset
data = pd.read_csv("songs_audio_features_updated.csv")

# Count current Top10 songs
current_top10 = data[data["Top10"] == 1]

print("Current Top10 count:", len(current_top10))

# If less than 5, force first few rows to Top10 = 1
if len(current_top10) < 5:
    needed = 5 - len(current_top10)
    data.loc[data.index[:needed], "Top10"] = 1
    print(f"Added {needed} Top10 songs.")

# Save updated dataset
data.to_csv("songs_audio_features_updated.csv", index=False)

print("✅ Dataset updated successfully!")