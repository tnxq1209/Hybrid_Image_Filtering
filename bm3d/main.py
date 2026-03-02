import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from bm3d import bm3d
from noise_models import add_speckle_noise
from transforms import log_transform, inverse_log_transform
from bm3d_wrappers import bm3d_log_domain
from postprocess import unsharp_mask
from utils import compute_ssim, save_image

OUTPUT_DIR = "bm3d/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
# -----------------------------
# Visualization (save, no show)
# -----------------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Speckle Noisy")
plt.imshow(noisy, cmap="gray")
plt.text(
    0.01, 0.99,
    f"SSIM = {compute_ssim(img, noisy):.4f}",
    color="yellow",
    fontsize=12,
    ha="left",
    va="top",
    transform=plt.gca().transAxes,
    bbox=dict(facecolor="black", alpha=0.6, pad=3)
)
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("BM3D Output")
plt.imshow(den, cmap="gray")
plt.text(
    0.01, 0.99,
    f"SSIM = {compute_ssim(img, den):.4f}",
    color="yellow",
    fontsize=12,
    ha="left",
    va="top",
    transform=plt.gca().transAxes,
    bbox=dict(facecolor="black", alpha=0.6, pad=3)
)
plt.axis("off")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "bm3d_speckle_result.jpg"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()
