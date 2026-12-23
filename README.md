# Weather Prediction 🌦️

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random_Forest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A machine learning weather prediction project built with **Python**, **Pandas**, and **Scikit-learn**. It trains Random Forest regression and classification models on weather dataset features to forecast key meteorological values and rainfall occurrence, saves the trained models with `joblib`, and visualizes predictions with `matplotlib`.

---

## ✨ Features & Models

Using four input features (`temperature_celsius`, `humidity`, `wind_kph`, `pressure_mb`), the pipeline performs an 80/20 train-test split, median imputation for missing values, and trains 5 models:

| Target | Model | Saved File |
| :--- | :--- | :--- |
| Temperature (°C) | `RandomForestRegressor` (200 trees) | `Temperature.pkl` |
| Humidity (%) | `RandomForestRegressor` (200 trees) | `Humidity.pkl` |
| Pressure (mb) | `RandomForestRegressor` (200 trees) | `Pressure.pkl` |
| Wind Speed (kph) | `RandomForestRegressor` (200 trees) | `WindSpeed.pkl` |
| Rain Today (Yes/No) | `RandomForestClassifier` (200 trees) | `RainClassifier.pkl` |

### Visualization Output
- Scatter plots comparing actual vs. predicted values for **Temperature**, **Humidity**, **Pressure**, and **Wind Speed**
- Bar chart summarizing predicted **Rain** distribution (`No` / `Yes`)

---

## 🗂️ Project Structure

```text
Weather-Prediction/
├── dataset_weather.csv    # Weather dataset
├── test weather.py        # Training, evaluation, saving & plotting script
├── requirements.txt       # Python dependencies
├── .gitignore             # Ignores generated .pkl models & cache files
└── LICENSE                # MIT License
```

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/Ravi-mali09/Weather-Prediction.git
cd Weather-Prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the training & prediction script
```bash
python "test weather.py"
```

The script prints the dataset preview, rain classification accuracy, sample predictions, saves the `.pkl` models locally, and opens the visualization window.

---

## 🚀 Future Improvements

- Avoid target leakage by using lagged/historical features for forecasting instead of same-row target features
- Add `R²`, `MAE`, and `RMSE` evaluation metrics for regression models
- Build a Django / Streamlit web interface for interactive weather predictions

---

## 👤 Author

**Ravi Mali** — BCA Graduate | Python & Django Developer  
[Portfolio](https://ravi-mali09.github.io/portfolio/) · [LinkedIn](https://www.linkedin.com/in/ravi-mali-b0572933a) · [GitHub](https://github.com/Ravi-mali09)

## 📄 License

This project is licensed under the [MIT License](LICENSE).
