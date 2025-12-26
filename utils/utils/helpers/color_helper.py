import cv2
import numpy as np
import gradio as gr
from PIL import Image, ImageEnhance


    
class ColorHelper:
    @staticmethod
    def adjust_image(image, brightness, contrast, hue_shift):
        if image is None: return None
        img = image.convert('RGBA')
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(brightness)
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(contrast)
        if hue_shift != 0:
            r, g, b, a = img.split()
            rgb_img = Image.merge('RGB', (r, g, b))
            hsv_img = rgb_img.convert('HSV')
            h, s, v = hsv_img.split()
            np_h = np.array(h, dtype=np.float32)
            shift = hue_shift * 255
            np_h = (np_h + shift) % 255
            h = Image.fromarray(np_h.astype('uint8'))
            new_hsv = Image.merge('HSV', (h, s, v))
            new_rgb = new_hsv.convert('RGB')
            r_new, g_new, b_new = new_rgb.split()
            img = Image.merge('RGBA', (r_new, g_new, b_new, a))
        return img