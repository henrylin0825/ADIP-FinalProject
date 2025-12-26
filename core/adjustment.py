import cv2
import numpy as np

from PIL import Image, ImageEnhance

from utils.helpers.img_format_helper import ImgFormatHelper
from core.diff_compositor import refine_mask_by_diff



class Adjustment:
    @staticmethod
    def scale_move_flip(background_img, person_img, scale, pos_x, pos_y, rotation_angle, person_on_canvas, flip_h_state, flip_v_state, 
                        diff_ratio_slider, diff_sensitivity_slider, origin_bg):
        
        diff_ratio_slider = 1 - diff_ratio_slider
        diff_sensitivity_slider = 100 - diff_sensitivity_slider

        if background_img is None:
            return None, person_img
        
        bg = background_img.copy().convert("RGBA")
        
        # 只有當人物已經被「加入畫布」且人物圖層存在時，才執行疊加
        # print(person_on_canvas)
        if not person_on_canvas or person_img is None:
            return bg, person_img
        
        person = person_img.copy()

        if flip_h_state or flip_v_state:
            person_np = ImgFormatHelper._to_numpy(person.convert("RGBA"))
            
            if flip_h_state:
                person_np = cv2.flip(person_np, 1) # 水平翻轉
            
            if flip_v_state:
                person_np = cv2.flip(person_np, 0) # 垂直翻轉

            person = ImgFormatHelper._to_pil(person_np)
        
        person_flip_state = person.copy()

        # 1. 縮放人物
        original_width, original_height = person.size
        new_width = int(original_width * scale)
        new_height = int(original_height * scale)

        if new_width <= 0 or new_height <= 0:
            return bg, person_flip_state

        person_resized = person.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # 2. 旋轉人物
        person_rotated = person_resized.rotate(rotation_angle, expand=True, resample=Image.Resampling.BICUBIC)
        
        # 3. 計算疊加位置 (以旋轉後的人物圖層中心為基準)
        bg_width, bg_height = bg.size
        rotated_width, rotated_height = person_rotated.size

        # pos_x/pos_y: 0 (最左/最上) 到 100 (最右/最下)
        center_offset_x = (pos_x - 50) / 100.0 * bg_width
        center_offset_y = (pos_y - 50) / 100.0 * bg_height
        
        target_center_x = bg_width / 2 + center_offset_x
        target_center_y = bg_height / 2 + center_offset_y
        
        paste_x = int(target_center_x - rotated_width / 2)
        paste_y = int(target_center_y - rotated_height / 2)
        
        # 4. 執行疊加
        if paste_x < bg_width and paste_y < bg_height and paste_x + rotated_width > 0 and paste_y + rotated_height > 0:
            person_rotated = person_rotated.convert("RGBA")
            bg = bg.convert("RGBA")
            bg.paste(
                person_rotated,
                (paste_x, paste_y),
                person_rotated.split()[-1]
            )

        # --- 加入差分修正的部分 ---
        # 將 PIL 轉回 Numpy 供 OpenCV 處理
        bg_with_p_fill = np.array(bg.convert("RGB"))
        bg_with_fill = np.array(background_img.convert("RGB"))
        
        # 執行精煉 (現在傳入的是 Numpy RGB)
        refined_np = refine_mask_by_diff(bg_with_fill, bg_with_p_fill, diff_ratio_slider, diff_sensitivity_slider, paste_y, rotated_height)
        
        # 將結果轉回 PIL 以維持與 return 的一致性
        bg = Image.fromarray(refined_np)
        
        return bg, person_flip_state