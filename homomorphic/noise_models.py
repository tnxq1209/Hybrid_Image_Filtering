import numpy as np

def add_speckle_noise(img, variance=0.04):
    """
    img: uint8 grayscale
    """
    img = img.astype(np.float32) / 255.0
    noise = np.random.normal(0, np.sqrt(variance), img.shape)
    noisy = img * (1 + noise)

    noisy = np.clip(noisy, 0, 1)
    return (noisy * 255).astype(np.uint8)

