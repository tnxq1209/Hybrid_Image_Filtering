import cv2
import matplotlib.pyplot as plt
import os
import numpy as np
from noise_models import add_speckle_noise
from homomorphic_filter import homomorphic_filter
from utils import compute_ssim, save_image

OUTPUT_DIR = "Homomorphic/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

img = cv2.imread("images/a8.jpg", cv2.IMREAD_GRAYSCALE)
sigma_speckle = 0.2
noisy = add_speckle_noise(img, sigma_speckle)
noisy = noisy.astype(np.float32) / 255.0
filtered = homomorphic_filter(
    noisy,
    gamma_l=0.9,
    gamma_h=1.2,
    c=1.0,
    d0=80
)
filtered = np.clip(filtered * 2.0, 0, 1)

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
    f"SSIM = {compute_ssim(img.astype(np.float32) / 255.0, noisy):.4f}",
    color="yellow",
    fontsize=12,
    ha="left",
    va="top",
    transform=plt.gca().transAxes,
    bbox=dict(facecolor="black", alpha=0.6, pad=3)
)
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Homomorphic Output")
plt.imshow(filtered, cmap="gray", vmin=0, vmax=1)
plt.text(
    0.01, 0.99,
    f"SSIM = {compute_ssim(img.astype(np.float32) / 255.0, filtered):.4f}",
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
    os.path.join(OUTPUT_DIR, "homomorphic_results.jpg"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print(
    "HOMO min:", filtered.min(),
    "max:", filtered.max(),
    "mean:", filtered.mean()
)
