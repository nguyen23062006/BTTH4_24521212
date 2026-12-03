import argparse
from pathlib import Path
import sys
from sklearn.metrics import precision_recall_fscore_support
from svm_sklearn import fit_predict

HERE = Path(__file__).resolve().parent
ASSIGNMENT_3 = HERE.parent/"Câu 3"
if not (HERE/"assignment3_weather.py").is_file() and ASSIGNMENT_3.is_dir():
    sys.path.insert(0, str(ASSIGNMENT_3))

from assignment3_weather import DATA_FILE, load_weather, prepare_features
from svm import SVM


def print_scores(model_name, y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    print(model_name)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", type=Path, default=DATA_FILE)
    args = parser.parse_args()

    X, y, dates, cities = load_weather(args.data_file.expanduser())
    train_mask = (dates >= "2021-01-01") & (dates < "2025-01-01")
    test_mask = (dates >= "2025-01-01") & (dates < "2026-01-01")
    X = prepare_features(X, dates, cities, train_mask)
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    custom = SVM(feature_scale=1.0).fit(X_train, y_train)
    custom_predictions = custom.predict(X_test)

    library_predictions = fit_predict(X_train, y_train, X_test, C=custom.C, kernel="linear")

    print_scores("Soft-margin SVM (NumPy + SGD)", y_test, custom_predictions)
    print()
    print_scores("SVM scikit-learn (kernel tuyến tính)", y_test, library_predictions)


if __name__ == "__main__":
    main()
