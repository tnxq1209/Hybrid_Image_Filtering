import cv2
import numpy as np

from noise_models import add_speckle_noise
from transforms import log_transform, inverse_log_transform
from bm3d_wrappers import bm3d_log_domain
from postprocess import unsharp_mask
from utils import compute_ssim, save_image

# -----------------------
# Load clean image
# -----------------------
img = cv2.imread("images/h99.jpg", cv2.IMREAD_GRAYSCALE)
img = img.astype(np.float32) / 255.0

# -----------------------
# Noise
# -----------------------
sigma_speckle = 0.2
noisy = add_speckle_noise(img, sigma_speckle)

# -----------------------
# Log-domain BM3D
# -----------------------
log_noisy = log_transform(noisy)


log_denoised = bm3d_log_domain(
    log_noisy,
    sigma=sigma_speckle,
    profile="np",
    sigma_scale=0.8
)
den = inverse_log_transform(log_denoised)
den = np.clip(den, 0, 1)
# -----------------------
# Post-processing
# -----------------------
den = unsharp_mask(den)
print("np", compute_ssim(img, den))
    
# -----------------------
# Metrics + save
# -----------------------

save_image("output/clean.jpg", img)
save_image("output/noisy.jpg", noisy)
save_image("output/denoised.jpg", den)
