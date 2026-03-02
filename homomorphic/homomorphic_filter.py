import numpy as np
import cv2

def homomorphic_filter(
    img,
    gamma_l=0.85,
    gamma_h=1.4,
    d0=60,
    c=1.0
):
    """
    img: float32 image in range [0,1]
    """

    eps = 1e-6

    # Log transform
    img_log = np.log(img + eps)

    # FFT
    fft = np.fft.fft2(img_log)
    fft_shift = np.fft.fftshift(fft)

    # Frequency grid
    rows, cols = img.shape
    u = np.arange(rows) - rows / 2
    v = np.arange(cols) - cols / 2
    U, V = np.meshgrid(u, v, indexing='ij')
    D = np.sqrt(U**2 + V**2)

    # Homomorphic filter
    H = (gamma_h - gamma_l) * (1 - np.exp(-(D**2) / (d0**2))) + gamma_l

    # Apply
    fft_filt = fft_shift * H

    # Inverse FFT
    img_ifft = np.real(np.fft.ifft2(np.fft.ifftshift(fft_filt)))

    # Restore mean (VERY IMPORTANT)
    img_ifft = img_ifft - img_ifft.mean() + img_log.mean()

    # Inverse log
    img_exp = np.exp(img_ifft)

    # Normalize back to [0,1]
    img_exp = img_exp - img_exp.min()
    img_exp = img_exp / (img_exp.max() + eps)

    return img_exp
