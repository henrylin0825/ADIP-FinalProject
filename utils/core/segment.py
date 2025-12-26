import cv2
import numpy as np
import gradio as gr
from PIL import Image

from utils.helpers.ui_helper import UiHelper
from utils.helpers.img_format_helper import ImgFormatHelper



class Segment:
    @staticmethod
    def take_person_mask(img_editor_output, remove_mode=False, scale_factor=0.25): 
        
        if img_editor_output is None:
            gr.Info("請先上傳圖片。")
            return None, None
            
        background_img = img_editor_output.get('background') 
        composite_img = img_editor_output.get('composite')

        if background_img is None or composite_img is None:
            gr.Warning("圖像編輯器輸出無效，請確保已上傳圖片。")
            return None, None
        
        original_size = background_img.size # (W, H)
        
        resized_bg = ImgFormatHelper._resize_to_scale(background_img, scale_factor)
        resized_comp = ImgFormatHelper._resize_to_scale(composite_img, scale_factor)
        
        RED_RGB = (204, 50, 50) 
        BLUE_RGB = (50, 112, 204) 
        TOLERANCE = 0 
        initial_mask = None

        try:
            # 1. 轉換為 NumPy 陣列
            bg_np = np.array(resized_bg.convert("RGB")).astype(np.float32)
            comp_np = np.array(resized_comp.convert("RGB")).astype(np.float32)
            
            initial_mask_np = np.full(bg_np.shape[:2], 1, dtype=np.uint8) 
            diff_total = np.sum(np.abs(comp_np - bg_np), axis=2) 
            is_painted = diff_total > 30 
            
            # --- 前景偵測：藍色 ---
            r_min, r_max = BLUE_RGB[0] - TOLERANCE, BLUE_RGB[0] + TOLERANCE
            g_min, g_max = BLUE_RGB[1] - TOLERANCE, BLUE_RGB[1] + TOLERANCE
            b_min, b_max = BLUE_RGB[2] - TOLERANCE, BLUE_RGB[2] + TOLERANCE
            
            is_blue = (
                is_painted &
                (comp_np[:,:,0] >= r_min) & (comp_np[:,:,0] <= r_max) & 
                (comp_np[:,:,1] >= g_min) & (comp_np[:,:,1] <= g_max) & 
                (comp_np[:,:,2] >= b_min) & (comp_np[:,:,2] <= b_max)
            )
            initial_mask_np[is_blue] = 255 
            
            # --- 背景偵測：紅色 ---
            r_min, r_max = RED_RGB[0] - TOLERANCE, RED_RGB[0] + TOLERANCE
            g_min, g_max = RED_RGB[1] - TOLERANCE, RED_RGB[1] + TOLERANCE
            b_min, b_max = RED_RGB[2] - TOLERANCE, RED_RGB[2] + TOLERANCE
            
            is_red = (
                is_painted &
                (comp_np[:,:,0] >= r_min) & (comp_np[:,:,0] <= r_max) & 
                (comp_np[:,:,1] >= g_min) & (comp_np[:,:,1] <= g_max) & 
                (comp_np[:,:,2] >= b_min) & (comp_np[:,:,2] <= b_max) 
            )
            initial_mask_np[is_red] = 0
            
            # 5. 轉換為 PIL 遮罩
            initial_mask = Image.fromarray(initial_mask_np, mode='L')
            
        except Exception as e:
            gr.Warning(f"遮罩推導失敗: {e}")
            return None, None
        
        num_fg_points = np.sum(initial_mask_np == 255)

        if num_fg_points < 1:
            gr.Warning("GrabCut 要求至少有確定前景點。請使用藍色塗抹人物主體。")
            return None, None

        try:
            final_mask_pil = Segment.take_person(
                resized_bg,        # 縮小圖
                initial_mask,      # 縮小遮罩
                original_size      # 原始尺寸
            )
            
            if final_mask_pil is None:
                return None, None 

            mask_np = np.array(final_mask_pil).astype(np.uint8)  # 0~255
            mask_bin = (mask_np > 127).astype(np.uint8)          # 二值化 0/1

            # -----------------------------------------------------------------
            # 形態學處理 (修補小洞與邊緣雜訊)
            # -----------------------------------------------------------------
            kernel = np.ones((3,3), np.uint8)
            mask_morph = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel, iterations=1)
            mask_morph = mask_morph * 255

            # -----------------------------------------------------------------
            # ★ Feather / 邊緣平滑
            # -----------------------------------------------------------------
            mask_feather = cv2.GaussianBlur(mask_morph, (7,7), sigmaX=2)
            refined_mask_pil = Image.fromarray(mask_feather.astype(np.uint8), mode="L")

            img_orig_rgb = np.array(background_img.convert("RGB"))
            person_rgba = Image.fromarray(img_orig_rgb, mode="RGB")
            person_rgba.putalpha(refined_mask_pil)

            
            if remove_mode:
                gr.Info("人物移除成功！")
                return person_rgba, refined_mask_pil, refined_mask_pil
            else:
                gr.Info("人物提取成功！")
                return person_rgba, refined_mask_pil
            
        except Exception as e:
            gr.Warning(f"GrabCut 處理失敗: {e}")
            print(f"ERROR: GrabCut processing failed in Segment.take_person_mask: {e}")
            return None, None


    @staticmethod
    def take_person(img_pil: Image.Image, initial_mask: Image.Image, original_size: tuple): 
        try:
            # 轉換為 OpenCV 格式
            img = np.array(img_pil.convert("RGB"))
            initial_mask_np = np.array(initial_mask) 
            
            # 準備 GrabCut 遮罩
            gc_mask = np.full(img.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8) 
            gc_mask[initial_mask_np == 255] = cv2.GC_FGD 
            gc_mask[initial_mask_np == 0] = cv2.GC_BGD
            
            # 設置 GrabCut 模型參數
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)

            # 執行 GrabCut (在縮小圖上執行！)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.grabCut(img_bgr, gc_mask, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK) 

            # 產生最終遮罩 (縮小尺寸的 0/1 遮罩)
            person_mask_small = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                1, 0
            ).astype('uint8')
            
            # -----------------------------------------------------------------
            # 放大遮罩到原始尺寸
            # -----------------------------------------------------------------
            person_mask_np = ImgFormatHelper._resize_to_original(
                person_mask_small, 
                original_size, 
                is_mask=True # 使用最近鄰插值
            )

            # 轉換為 PIL 格式 (255 灰階遮罩)
            mask_pil = Image.fromarray((person_mask_np * 255).astype(np.uint8), mode="L")
            
            # 返回放大後的原始遮罩
            return mask_pil

        except Exception as e:
            print(f"Segment.take_person ERROR (Scaled): GrabCut failed. Details: {e}") 
            return None

# =========================================================================================================================================================
    @staticmethod
    def bg_initial(input_image: Image.Image):
        btn_activate = UiHelper.btn_interactivity(input_image)
        
        remove_btn_activate = gr.update(interactive=True) if input_image is not None else gr.update(interactive=False)

        if input_image is None:
            return None, btn_activate, remove_btn_activate
        
        return input_image.copy(), btn_activate, remove_btn_activate


    @staticmethod
    def bg_inpaint(image_data: Image.Image, mask_image: Image.Image):
        """
        多階段背景修復：
        1. mask 反相（人物 → 白、背景 → 黑）
        2. 收縮 mask 讓背景慢慢推進
        3. 用縮小 mask 進行第一次 inpaint（模糊邊界）
        4. 用原mask 進行第二次 inpaint（補真正的洞）
        """

        if image_data is None or mask_image is None:
            return image_data, image_data

        # PIL to NumPy
        img = np.array(image_data.convert("RGB"))
        mask = np.array(mask_image.convert("L"))

        # 反相：使人物變白 (255)，背景變黑 (0)
        mask = 255 - mask

        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # 多次縮小 mask（讓背景慢慢推進）
        mask_small = cv2.erode(mask, np.ones((35, 35), np.uint8))
        mask_mid   = cv2.erode(mask, np.ones((25, 25), np.uint8))

        # 第 1 階段：用最小 mask 模糊邊界
        step1 = cv2.inpaint(img, mask_small, 3, cv2.INPAINT_TELEA)

        # 第 2 階段：中尺寸 mask 做進一步修補
        step2 = cv2.inpaint(step1, mask_mid, 3, cv2.INPAINT_TELEA)

        # 第 3 階段：用原始 mask 補真正的洞
        final = cv2.inpaint(step2, mask, 3, cv2.INPAINT_TELEA)

        # NumPy to PIL
        final_pil = Image.fromarray(final)

        return final_pil, final_pil