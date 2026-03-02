import cv2
import numpy as np

def unsharp_mask(img, strength=1.2, blur_sigma=0.6):
    blur = cv2.GaussianBlur(img, (0,0), blur_sigma)
    sharp = cv2.addWeighted(img, strength, blur, -(strength-1), 0)
    return np.clip(sharp, 0, 1)
