import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from svm_sklearn import fit_predict, linear_kernels

HERE = Path(__file__).resolve().parent
ASSIGNMENT_3 = HERE.parent/"Câu 3"
if not (HERE/"svm.py").is_file() and ASSIGNMENT_3.is_dir():
    sys.path.insert(0, str(ASSIGNMENT_3))

from svm import SVM as NumpySVM

DATA_DIR = HERE.parent.parent/"data"/"chest_xray"
IMAGE_SIZE = (512, 512)
FEATURE_COUNT = IMAGE_SIZE[0] * IMAGE_SIZE[1]
LABEL = {"NORMAL": -1, "PNEUMONIA": 1}
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}

def get_data(base_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    records = []
    for folder, label in LABEL.items():
        class_dir = base_dir/split/folder
        paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and not path.name.startswith(".")
        )
        records.extend((path, label) for path in paths)

    X = np.empty((len(records), FEATURE_COUNT), dtype=np.uint8)
    y = np.empty(len(records), dtype=np.int8)
    for i, (path, label) in enumerate(records):
        with Image.open(path) as image:
            resized = image.convert("L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            X[i] = np.asarray(resized).ravel()
        y[i] = label
    return X, y

def print_scores(model_name, y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=LABEL["PNEUMONIA"], zero_division=0)
    print(model_name)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser()
    X_train, y_train = get_data(data_dir, "train")
    X_test, y_test = get_data(data_dir, "test")
    scale = 1.0 / (255 * np.sqrt(FEATURE_COUNT))

    custom = NumpySVM(feature_scale=scale)
    custom.fit(X_train, y_train)
    custom_predictions = custom.predict(X_test)

    train_kernel, test_kernel = linear_kernels(X_train, X_test, custom.mean_, scale)
    del X_train, X_test

    library_predictions = fit_predict(train_kernel, y_train, test_kernel, C=custom.C)

    print_scores("Soft-margin SVM (NumPy + SGD)", y_test, custom_predictions)
    print()
    print_scores("SVM scikit-learn ", y_test, library_predictions)

if __name__ == "__main__":
    main()
