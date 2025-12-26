import cv2
import math
import numpy as np
from PIL import Image, ImageEnhance


    
class ImgFormatHelper:
    @staticmethod
    def _to_numpy(img: Image.Image) -> np.ndarray:
        # PIL (RGB/RGBA) -> numpy (RGB/RGBA)
        np_img = np.array(img)
        print(np_img.ndim, np_img.shape)
        if np_img.ndim == 2: # 灰階圖轉為 RGB
             np_img = cv2.cvtColor(np_img, cv2.COLOR_GRAY2BGR)
        elif np_img.shape[2] == 4:
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGBA2BGRA)
        elif np_img.shape[2] == 3:
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
        return np_img

    @staticmethod
    def _to_pil(np_img: np.ndarray) -> Image.Image:
        if np_img.shape[2] == 4:
            # BGRA -> RGBA -> PIL Image
            np_img = cv2.cvtColor(np_img, cv2.COLOR_BGRA2RGBA)
        elif np_img.shape[2] == 3:
            # BGR -> RGB -> PIL Image
            np_img = cv2.cvtColor(np_img, cv2.COLOR_BGR2RGB)           

        return Image.fromarray(np_img)
    
    @staticmethod
    def _resize_to_scale(img_pil: Image.Image, scale_factor: float, interpolation=Image.Resampling.BILINEAR):
        """將 PIL 圖像縮放到指定比例"""
        if scale_factor == 1.0:
            return img_pil
        
        W, H = img_pil.size
        total_pixel = W * H
        scale_factor = math.sqrt(math.exp(-(math.log(total_pixel + 1) / (1.2 * (math.exp(1) ** math.exp(1)))) * math.pi))
        new_W = int(W * scale_factor)
        new_H = int(H * scale_factor)
        return img_pil.resize((new_W, new_H), interpolation)

    @staticmethod
    def _resize_to_original(img_np: np.ndarray, original_size: tuple, is_mask=False) -> np.ndarray:
        """將 NumPy 陣列放大回原始尺寸"""
        W_orig, H_orig = original_size
        
        # 遮罩使用 NEAREST (最近鄰插值)
        if is_mask:
            interpolation = cv2.INTER_NEAREST 
        # 圖使用線性插值
        else:
            interpolation = cv2.INTER_LINEAR 
            
        return cv2.resize(img_np, (W_orig, H_orig), interpolation=interpolation)