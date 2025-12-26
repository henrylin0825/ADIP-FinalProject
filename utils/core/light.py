import cv2
import numpy as np
import gradio as gr
from PIL import Image

from utils.helpers.ui_helper import UiHelper
from utils.helpers.img_format_helper import ImgFormatHelper



class Light:
    @staticmethod
    def lighting(origin_img, lx_ratio, ly_ratio, strength=1.0, light_depth_ratio=0.7, nothing=None):
        lx_ratio /= 100.0
        ly_ratio /= 100.0

        if origin_img is None:
            return None, None

        img = origin_img.convert('RGB')
        img_np = np.array(img, dtype=np.float32)
        H, W, _ = img_np.shape

        Y, X = np.indices((H, W))

        lx = int(lx_ratio * W)
        ly = int(ly_ratio * H)
        # dz_value = max(50, np.sqrt((lx - W/2)**2 + (ly - H/2)**2) * light_depth_ratio)
        dz_value = max(0, 500 * (1.0 - light_depth_ratio))
        dz = np.full_like(X, dz_value)

        dx = X - lx
        dy = Y - ly
        dist3d = np.sqrt(dx**2 + dy**2 + dz**2)
        decay = 1.0 / (1.0 + (dist3d / 450.0)**2)
        angle = dz / dist3d
        light_map = strength * decay[..., None] * angle[..., None]

        # 套用光照
        result = img_np + img_np * light_map
        result = np.clip(result, 0, 255).astype(np.uint8)

        return Image.fromarray(result), origin_img