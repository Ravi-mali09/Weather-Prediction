from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib


# Load dataset relative to this script's directory
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset_weather.csv"
data = pd.read_csv(DATA_PATH)
print("Columns found:", list(data.columns))

print("\n--- DATASET PREVIEW ---")
print(data.head(10))

# Create rain column
if "precip_mm" in data.columns:
    data["RainToday"] = (data["precip_mm"] > 0).astype(int)
else:
    data["RainToday"] = (data["precip_in"] > 0).astype(int)


# Select useful features
features = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb"]
features = [f for f in features if f in data.columns]

X = data[features]
X = X.fillna(X.median())

y_temp = data["temperature_celsius"]
y_humidity = data["humidity"]
y_pressure = data["pressure_mb"]
y_wind = data["wind_kph"]
y_rain = data["RainToday"]


# Train-test split
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)


# Helper function for regression
def train_model(target):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, target.loc[X_train.index])
    predictions = model.predict(X_test)
    error = mean_squared_error(target.loc[X_test.index], predictions)
    return model, predictions, error


print("Training models...")

reg_temp, temp_pred, _ = train_model(y_temp)
reg_humidity, humidity_pred, _ = train_model(y_humidity)
reg_pressure, pressure_pred, _ = train_model(y_pressure)
reg_wind, wind_pred, _ = train_model(y_wind)


# Rain classification
rain_model = RandomForestClassifier(n_estimators=200, random_state=42)
rain_model.fit(X_train, y_rain.loc[X_train.index])

rain_pred = rain_model.predict(X_test)
print("Rain accuracy (%):", accuracy_score(y_rain.loc[X_test.index], rain_pred) * 100)


# Save models
joblib.dump(reg_temp, BASE_DIR / "Temperature.pkl")
joblib.dump(reg_humidity, BASE_DIR / "Humidity.pkl")
joblib.dump(reg_pressure, BASE_DIR / "Pressure.pkl")
joblib.dump(reg_wind, BASE_DIR / "WindSpeed.pkl")
joblib.dump(rain_model, BASE_DIR / "RainClassifier.pkl")


# Example prediction
sample = pd.DataFrame([X.median()])
print("\nSample Prediction:")
print("Temperature:", reg_temp.predict(sample)[0])
print("Humidity:", reg_humidity.predict(sample)[0])
print("Pressure:", reg_pressure.predict(sample)[0])
print("Wind Speed:", reg_wind.predict(sample)[0])
print("Rain:", "Yes" if rain_model.predict(sample)[0] == 1 else "No")


# ----------------- Visualization -----------------

plt.figure(figsize=(9, 7))

plots = [
    (y_temp, temp_pred, "Temperature"),
    (y_humidity, humidity_pred, "Humidity"),
    (y_pressure, pressure_pred, "Pressure"),
    (y_wind, wind_pred, "Wind Speed")
]

for i, (y, pred, title) in enumerate(plots, 1):
    plt.subplot(3, 2, i)
    plt.scatter(y.loc[X_test.index], pred, s=8)
    plt.title(title, fontsize=10)

plt.subplot(3, 2, 5)
pd.Series(rain_pred).value_counts().plot(kind="bar")
plt.title("Rain Prediction", fontsize=10)
plt.xticks([0, 1], ["No", "Yes"], fontsize=9)

plt.tight_layout(pad=1)
plt.show()
