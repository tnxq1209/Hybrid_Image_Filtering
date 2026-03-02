import numpy as np

_EPS = 1e-6

def log_transform(img):
    return np.log(img + _EPS)

def inverse_log_transform(img):
    return np.exp(img)
