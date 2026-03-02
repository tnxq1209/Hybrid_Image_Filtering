import numpy as np

def add_speckle_noise(img, sigma=0.2):
    """
    Multiplicative speckle noise:
    y = x + x * n,  n ~ N(0, sigma^2)
    """
    noise = np.random.normal(0, sigma, img.shape)
    noisy = img + img * noise
    return np.clip(noisy, 0, 1)
