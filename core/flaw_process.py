import cv2
import numpy as np
import time

from utils.helpers.img_format_helper import ImgFormatHelper



def fix(img):
    if img is None:
        return img

    if isinstance(img, dict):
        img = img.get('background')

    img = ImgFormatHelper._to_numpy(img)

    # -------------------------------------------------
    # 1. 灰階
    # -------------------------------------------------
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # -------------------------------------------------
    # 2. 偵測白色刮痕（高亮區）
    # -------------------------------------------------
    # 閾值可微調：230～245
    _, mask = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY)

    # -------------------------------------------------
    # 3. 形態學處理（連接刮痕）
    # -------------------------------------------------
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # -------------------------------------------------
    # 4. 修復（Inpainting）
    # -------------------------------------------------
    start_time = time.perf_counter()
    restored = cv2.inpaint(
        img,
        mask,
        inpaintRadius=3,
        flags=cv2.INPAINT_TELEA   # 老照片非常適合
    )
    end_time = time.perf_counter()
    repair_time = end_time - start_time

    restored = ImgFormatHelper._to_pil(restored)

    return restored