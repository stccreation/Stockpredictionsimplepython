
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv("GOOG_data.csv")

# Ensure 'Close' column exists
if "Close" not in data.columns:
    raise ValueError("The dataset must contain a 'Close' column.")

# Simple feature: previous close
data["Prev_Close"] = data["Close"].shift(1)
data = data.dropna()

X = data[["Prev_Close"]]
y = data["Close"]

# Time‑aware split
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))

# Plot
plt.figure(figsize=(12,6))
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.legend()
plt.title("GOOG Stock Price Prediction")
plt.savefig("prediction_plot.png")
