from pathlib import Path
import cv2 as cv
import numpy as np
from svm import SVM

BASE_DIR = Path("data/chest_xray")
LABEL = {"NORMAL": -1, "PNEUMONIA": 1}

def get_data(split: str):
    paths = sorted((BASE_DIR / split).glob("*/*.jpeg"))
    X = np.empty((len(paths), 512 * 512), dtype=np.float32)
    y = np.empty(len(paths), dtype=np.int8)

    for i, path in enumerate(paths):
        image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        X[i] = cv.resize(image, (512, 512)).ravel() / 255
        y[i] = LABEL[path.parent.name]
    return X, y

X_train, y_train = get_data("train")
X_test, y_test = get_data("test")
model = SVM(learning_rate=0.001)
model.fit(X_train, y_train)
scores = model.evaluate(X_test, y_test)

print("Precision:", scores["precision"])
print("Recall:", scores["recall"])
print("F1:", scores["f1"])
