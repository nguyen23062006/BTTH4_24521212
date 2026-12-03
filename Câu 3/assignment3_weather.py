import argparse
import csv
from pathlib import Path
import numpy as np
from svm import SVM

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE/"weather_daily.csv"
if not DATA_FILE.is_file():
    DATA_FILE = HERE.parent.parent/"data"/"weather_daily.csv"
NUMERIC_COLUMNS = (
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "sunshine_duration",
    "wind_speed_10m_max",
)

def load_weather(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    X = np.array([[float(row[column]) for column in NUMERIC_COLUMNS] for row in rows])
    rainfall = np.array([float(row["precipitation_sum"]) for row in rows])
    y = np.where(rainfall > 0, 1, -1)
    dates = np.array([row["time"] for row in rows])
    cities = np.array([row["city"] for row in rows])
    return X, y, dates, cities

def prepare_features(X, dates, cities, train_mask):
    mean = X[train_mask].mean(axis=0)
    std = X[train_mask].std(axis=0)
    std[std == 0] = 1.0
    numeric = (X - mean) / std

    months = np.array([int(date[5:7]) for date in dates])
    angles = 2 * np.pi * (months - 1) / 12
    month_features = np.column_stack([np.sin(angles), np.cos(angles)])

    city_names = np.unique(cities[train_mask])
    city_features = (cities[:, None] == city_names[None, 1:]).astype(float)
    return np.column_stack([numeric, month_features, city_features])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", type=Path, default=DATA_FILE)
    args = parser.parse_args()

    X, y, dates, cities = load_weather(args.data_file.expanduser())
    train_mask = (dates >= "2021-01-01") & (dates < "2025-01-01")
    test_mask = (dates >= "2025-01-01") & (dates < "2026-01-01")
    X = prepare_features(X, dates, cities, train_mask)

    model = SVM()
    model.fit(X[train_mask], y[train_mask])
    scores = model.evaluate(X[test_mask], y[test_mask])
    print("Precision:", scores["precision"])
    print("Recall:", scores["recall"])
    print("F1:", scores["f1"])

if __name__ == "__main__":
    main()
