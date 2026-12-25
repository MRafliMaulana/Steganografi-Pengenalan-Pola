import cv2
import numpy as np
from PIL import Image


def handle_transparency(img: Image.Image) -> Image.Image:
    """Menggabungkan citra PNG berlatar transparan (RGBA/LA/P) ke latar putih."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba)
        return composited.convert("RGB")
    return img.convert("RGB")


def preprocess_image(
    img: Image.Image,
    target_size: int = 28,
    inner_size: int = 20,
    return_steps: bool = False,
):
    """
    Pipeline preprocessing standar untuk pengenalan pola karakter (28x28):
    1. Penanganan latar transparan PNG
    2. Konversi ke Grayscale
    3. Normalisasi polaritas (pastikan latar terang, objek gelap)
    4. Thresholding otomatis (Otsu) -> objek putih di latar hitam
    5. Cropping bounding box, resize proporsional, & centering ke 28x28
    """
    # 1. Tangani transparansi
    rgb_img = handle_transparency(img)
    rgb_arr = np.array(rgb_img)

    # 2. Konversi Grayscale
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)

    # 3. Normalisasi polaritas berdasarkan piksel tepi (border)
    h_img, w_img = gray.shape
    border_pixels = np.concatenate([
        gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
    ])
    if np.median(border_pixels) < 127:
        gray_norm = 255 - gray
    else:
        gray_norm = gray.copy()

    # 4. Otsu Thresholding (objek jadi putih=255, latar jadi hitam=0)
    _, binary = cv2.threshold(
        gray_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 5. Bounding Box, Resize Proporsional, dan Centering ke 28x28
    coords = cv2.findNonZero(binary)
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        roi = binary[y : y + h, x : x + w]

        # Jika font berupa garis tipis/outline pada resolusi besar, tebalkan sedikit agar tidak hilang saat di-resize
        fg_ratio = np.count_nonzero(roi) / max(1, roi.size)
        if max(w, h) >= 56 and fg_ratio < 0.08:
            kernel = np.ones((2, 2), np.uint8)
            roi = cv2.dilate(roi, kernel, iterations=1)

        scale = inner_size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(roi, (new_w, new_h), interpolation=interp)

        x_offset = (target_size - new_w) // 2
        y_offset = (target_size - new_h) // 2
        canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    if return_steps:
        return {
            "rgb_no_alpha": rgb_arr,
            "grayscale": gray,
            "threshold": binary,
            "final_28x28": canvas,
        }
    return canvas