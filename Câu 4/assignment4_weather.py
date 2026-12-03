from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import precision_recall_fscore_support
from sklearn.svm import SVC
from svm import SVM

DATA_FILE = Path("data/weather_daily.csv")

def load_weather(path: Path):
    data = pd.read_csv(path, parse_dates=["time"])
    years = data["time"].dt.year
    train = years.between(2021, 2024)
    test = years == 2025

    columns = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "sunshine_duration", "wind_speed_10m_max"]
    scaler = StandardScaler().fit(data.loc[train, columns])
    numeric = scaler.transform(data[columns])

    encoder = OneHotEncoder(drop="first", sparse_output=False)
    encoder.fit(data.loc[train, ["city"]])
    city = encoder.transform(data[["city"]])

    angle = 2 * np.pi * (data["time"].dt.month - 1) / 12
    X = np.column_stack([numeric, np.sin(angle), np.cos(angle), city])
    y = np.where(data["precipitation_sum"] > 0, 1, -1)
    return X[train], y[train], X[test], y[test]

def print_scores(name, y_true, y_predict):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_predict, average="binary")
    print(name)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)

X_train, y_train, X_test, y_test = load_weather(DATA_FILE)
model = SVM()
model.fit(X_train, y_train)
print_scores("SVM (NumPy + SGD)", y_test, model.predict(X_test))

library_model = SVC(kernel="linear", C=model.C)
library_model.fit(X_train, y_train)
print_scores("SVM (scikit-learn)", y_test, library_model.predict(X_test))
