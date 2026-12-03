from pathlib import Path
import cv2 as cv
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics.pairwise import linear_kernel
from sklearn.svm import SVC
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

def print_scores(name, y_true, y_predict):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_predict, average="binary")
    print(name)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)

X_train, y_train = get_data("train")
X_test, y_test = get_data("test")
model = SVM(learning_rate=0.001)
model.fit(X_train, y_train)
print_scores("SVM (NumPy + SGD)", y_test, model.predict(X_test))

K_train = linear_kernel(X_train)
K_test = linear_kernel(X_test, X_train)
library_model = SVC(kernel="precomputed", C=model.C)
library_model.fit(K_train, y_train)
print_scores("SVM (scikit-learn)", y_test, library_model.predict(K_test))
