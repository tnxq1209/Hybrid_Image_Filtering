import cv2
import torch

# ---- Import filters ----
from homomorphic.homomorphic_filter import apply_filter as homomorphic
from bm3d.bm3d_filter import apply_filter as bm3d
from dncnn.dncnn_filter import apply_filter as dncnn
from guided.guided_filter import apply_filter as guided


def main():

    # ---- Load image ----
    img = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)
    img = img.astype("float32") / 255.0

    # ---- Load DnCNN model once ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load("dncnn/checkpoints/dncnn_final.pth", map_location=device)
    model.eval()

    # ================= PIPELINE =================

    # 1. Homomorphic Filter
    img = homomorphic(img, gamma_l=0.6, gamma_h=1.8)

    # 2. BM3D
    img = bm3d(img, sigma=25)

    # 3. DnCNN
    img = dncnn(img, model=model, device=device)

    # 4. Guided Filter
    img = guided(img, radius=8, eps=1e-3)

    # ===========================================

    # ---- Save result ----
    output = (img * 255).clip(0, 255).astype("uint8")
    cv2.imwrite("output.jpg", output)

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
