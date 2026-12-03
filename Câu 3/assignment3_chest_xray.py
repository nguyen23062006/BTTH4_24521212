import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from svm import SVM

IMAGE_SIZE = (512, 512)
FEATURE_COUNT = IMAGE_SIZE[0] * IMAGE_SIZE[1]
LABEL = {"NORMAL": -1, "PNEUMONIA": 1}
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}
BASE_DIR = Path(__file__).resolve().parent.parent.parent/"data"/"chest_xray"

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR)
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser()
    model = SVM(feature_scale=1.0 / (255 * np.sqrt(FEATURE_COUNT)))
    X_train, y_train = get_data(data_dir, "train")
    model.fit(X_train, y_train)
    del X_train, y_train

    X_test, y_test = get_data(data_dir, "test")
    scores = model.evaluate(X_test, y_test)

    print("Precision:", scores["precision"])
    print("Recall:", scores["recall"])
    print("F1:", scores["f1"])


if __name__ == "__main__":
    main()
