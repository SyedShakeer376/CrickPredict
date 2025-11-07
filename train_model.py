import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier

# Load player dataset
df = pd.read_csv("player_data.csv")

# Features = [average, strike_rate, consistency]
X = df[['average', 'strike_rate', 'consistency']]
y = df['position']   # Target = batting position (1-11)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model + player data
pickle.dump(model, open("model.pkl", "wb"))
print("✅ Model trained and saved as model.pkl")
