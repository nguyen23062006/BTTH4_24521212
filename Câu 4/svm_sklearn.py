import numpy as np
from sklearn.svm import SVC

PIXEL_BLOCK_SIZE = 4096

def linear_kernels(X_train, X_test, mean, scale):
    train_kernel = np.zeros((len(X_train), len(X_train)), dtype=np.float32)
    test_kernel = np.zeros((len(X_test), len(X_train)), dtype=np.float32)

    for start in range(0, X_train.shape[1], PIXEL_BLOCK_SIZE):
        pixels = slice(start, start + PIXEL_BLOCK_SIZE)
        train_block = np.subtract(X_train[:, pixels], mean[pixels], dtype=np.float32)
        test_block = np.subtract(X_test[:, pixels], mean[pixels], dtype=np.float32)
        train_block *= scale
        test_block *= scale
        train_kernel += train_block @ train_block.T
        test_kernel += test_block @ train_block.T

    return train_kernel, test_kernel

def fit_predict(X_train, y_train, X_test, *, C, kernel="precomputed"):
    model = SVC(kernel=kernel, C=C, class_weight="balanced")
    model.fit(X_train, y_train)
    return model.predict(X_test)
