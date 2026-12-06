import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("data/sprint.csv")

X = data.drop("outcome", axis=1)
y = data["outcome"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Calculate accuracy
y_pred = model.predict(X)
accuracy = accuracy_score(y, y_pred)

# Save model
joblib.dump(model, "sprint_model.pkl")

print("Model trained successfully")
print("Accuracy:", round(accuracy * 100, 2), "%")