import cv2
import numpy as np
from skimage.metrics import structural_similarity

def compute_ssim(ref, test):
    return structural_similarity(ref, test, data_range=1.0)

def save_image(path, img):
    cv2.imwrite(path, (img * 255).astype(np.uint8))
