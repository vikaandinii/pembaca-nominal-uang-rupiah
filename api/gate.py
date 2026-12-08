"""
Modul gate tipe objek berbasis heuristik bentuk OpenCV.
Dipisahkan dalam modul tersendiri agar mudah diganti dengan classifier terlatih di kemudian hari.
"""

from typing import Literal, Tuple
import cv2
import numpy as np

ObjectType = Literal["kertas", "koin", "kosong", "ragu"]


def classify_object_type(image_bytes: bytes) -> Tuple[ObjectType, dict]:
    """
    Menentukan tipe objek dari crop gambar viewfinder:
      - 'kosong' : tidak ada kontur objek yang jelas / gambar terlalu seragam
      - 'koin'   : kontur terbesar memiliki sirkularitas tinggi dan rasio aspek mendekati 1:1
      - 'kertas' : kontur terbesar berbentuk persegi panjang dengan rasio aspek > 1
      - 'ragu'   : bentuk/kontur berada di area abu-abu antara koin dan kertas
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return "kosong", {"reason": "decode_failed"}

    h, w = img.shape[:2]
    img_area = float(h * w)
    if img_area == 0:
        return "kosong", {"reason": "empty_image"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    std_dev = float(np.std(gray))
    if std_dev < 10.0:
        return "kosong", {"reason": "uniform_background", "std_dev": round(std_dev, 2)}

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 130)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "kosong", {"reason": "no_contours"}

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    area_ratio = area / img_area

    if area_ratio < 0.04:
        return "kosong", {"reason": "contour_too_small", "area_ratio": round(area_ratio, 4)}

    perimeter = float(cv2.arcLength(largest, True))
    circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0

    rect = cv2.minAreaRect(largest)
    rw, rh = rect[1]
    if rw <= 0 or rh <= 0:
        return "ragu", {"reason": "invalid_rect"}

    aspect_ratio = max(rw, rh) / min(rw, rh)

    info = {
        "area_ratio": round(area_ratio, 4),
        "circularity": round(circularity, 4),
        "aspect_ratio": round(aspect_ratio, 4),
    }

    # Koin: sirkularitas tinggi & rasio aspek mendekati 1:1
    if circularity >= 0.62 and aspect_ratio <= 1.28:
        return "koin", info

    # Uang kertas: persegi panjang dengan rasio aspek jelas > 1
    if aspect_ratio >= 1.38:
        return "kertas", info

    return "ragu", info
