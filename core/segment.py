import cv2
import numpy as np
import gradio as gr
from PIL import Image

from utils.helpers.ui_helper import UiHelper
from utils.helpers.img_format_helper import ImgFormatHelper

import time


def bg_inpaint(image_data, mask_image, fill_source=None):
    if image_data is None or mask_image is None:
        return image_data, image_data

    import numpy as np
    import cv2
    from PIL import Image

    img = np.array(image_data.convert("RGB"))
    mask = np.array(mask_image.convert("L"))

    mask = 255 - mask
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    h, w = mask.shape
    result = img.copy()

    use_fill_source = fill_source is not None

    if use_fill_source:
        fs_rgba = np.array(fill_source.convert("RGBA"))
        fs_rgb = fs_rgba[:, :, :3]
        fs_a = fs_rgba[:, :, 3]
        fs_h, fs_w = fs_a.shape

        fs_lr = []
        for y in range(fs_h):
            xs = np.where(fs_a[y] > 0)[0]
            fs_lr.append((int(xs.min()), int(xs.max())) if xs.size else None)
    else:
        fs_rgb = None
        fs_lr = None

    for y in range(h):
        xs = np.where(mask[y] == 255)[0]
        if xs.size == 0:
            continue

        left_edge = int(xs.min())
        right_edge = int(xs.max())
        seg_len = right_edge - left_edge + 1

        if use_fill_source and fs_rgb is not None:
            sy = int(round(y * (fs_h / h)))
            sy = max(0, min(fs_h - 1, sy))
            lr = fs_lr[sy]

            if lr is not None:
                src_l, src_r = lr
                span = src_r - src_l + 1
                if span > 0:
                    period = 2 * span
                    for i, x in enumerate(range(left_edge, right_edge + 1)):
                        if mask[y, x] != 255:
                            continue
                        d = i % period
                        if d >= span:
                            d = period - d - 1
                        result[y, x] = fs_rgb[sy, src_l + d]
                    continue

        for x in range(left_edge, right_edge + 1):
            if mask[y, x] != 255:
                continue

            if left_edge > 0:
                src_x = left_edge - 1 - (x - left_edge)
                src_x = max(0, src_x)
            else:
                src_x = right_edge + 1 + (right_edge - x)
                src_x = min(w - 1, src_x)

            result[y, x] = img[y, src_x]

    out = Image.fromarray(result.astype(np.uint8))
    return out, out






# # 傳統 PatchMatch 演算法補背景        


def bg_inpaint1(image_data, mask_image):
    if image_data is None or mask_image is None:
        return image_data, image_data

    import numpy as np
    import cv2
    from PIL import Image
    import math

    # =========================
    # 參數
    # =========================
    EDGE_K = 4
    SEARCH_LEN = 40
    MAX_PATCH = 25
    MIN_PATCH = 3
    DILATE_K = 9   # 加厚，避免取到物件邊緣

    # =========================
    # 影像 / mask
    # =========================
    img = np.array(image_data.convert("RGB"))
    mask = np.array(mask_image.convert("L"))

    # 人物 = 255，背景 = 0
    mask = 255 - mask
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    h, w = mask.shape
    result = img.copy()

    # =========================
    # dilate mask（安全區）
    # =========================
    kernel = np.ones((DILATE_K, DILATE_K), np.uint8)
    mask_safe = cv2.dilate(mask, kernel, iterations=1)

    # =========================
    # 邊緣
    # =========================
    edge = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))

    dirs = [(-1, -1), (-1, 0), (-1, 1),
            (0, -1),          (0, 1),
            (1, -1),  (1, 0), (1, 1)]

    def edge_neighbors(y, x):
        for dy, dx in dirs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and edge[ny, nx] == 255:
                yield ny, nx

    # =========================
    # 主流程：只補最外一圈
    # =========================
    for y in range(h):
        for x in range(w):
            if edge[y, x] != 255:
                continue

            # ---- 局部邊緣段 ----
            chain = [(y, x)]

            cy, cx = y, x
            for _ in range(EDGE_K):
                nbrs = list(edge_neighbors(cy, cx))
                if not nbrs:
                    break
                ny, nx = nbrs[0]
                if (ny, nx) in chain:
                    break
                chain.append((ny, nx))
                cy, cx = ny, nx

            cy, cx = y, x
            for _ in range(EDGE_K):
                nbrs = list(edge_neighbors(cy, cx))
                if not nbrs:
                    break
                ny, nx = nbrs[-1]
                if (ny, nx) in chain:
                    break
                chain.insert(0, (ny, nx))
                cy, cx = ny, nx

            if len(chain) < 2:
                continue

            # ---- 邊緣方向 ----
            y0, x0 = chain[0]
            y1, x1 = chain[-1]

            tx = x1 - x0
            ty = y1 - y0
            mag = math.hypot(tx, ty)
            if mag < 1e-6:
                continue

            nx = -ty / mag
            ny = tx / mag

            ty_test = int(round(y + ny))
            tx_test = int(round(x + nx))
            if 0 <= ty_test < h and 0 <= tx_test < w:
                if mask[ty_test, tx_test] == 255:
                    nx = -nx
                    ny = -ny

            # ---- 填補方向 & patch 尺寸 ----
            if abs(nx) > abs(ny):
                step = (0, 1 if nx > 0 else -1)   # 水平補
                L = abs(y1 - y0)
                mirror_axis = 1
            else:
                step = (1 if ny > 0 else -1, 0)   # 垂直補
                L = abs(x1 - x0)
                mirror_axis = 0

            size = max(MIN_PATCH, min(L, MAX_PATCH))
            if size % 2 == 0:
                size += 1
            half = size // 2

            # ---- 找背景 patch ----
            patch = None
            for d in range(1, SEARCH_LEN + 1):
                sy = y + step[0] * d
                sx = x + step[1] * d
                if not (half <= sy < h - half and half <= sx < w - half):
                    break

                if mask_safe[sy, sx] != 0:
                    continue

                area = mask_safe[
                    sy - half:sy + half + 1,
                    sx - half:sx + half + 1
                ]
                if np.any(area == 255):
                    continue

                patch = img[
                    sy - half:sy + half + 1,
                    sx - half:sx + half + 1
                ].copy()
                break

            if patch is None:
                continue

            mirror_patch = np.flip(patch, axis=mirror_axis)

            # ---- 只補最外一圈 ----
            ty_fill = y - step[0] * size
            tx_fill = x - step[1] * size
            if not (half <= ty_fill < h - half and half <= tx_fill < w - half):
                continue
            if mask[ty_fill, tx_fill] != 255:
                continue

            result[
                ty_fill - half:ty_fill + half + 1,
                tx_fill - half:tx_fill + half + 1
            ] = mirror_patch

    out = Image.fromarray(result.astype(np.uint8))
    return out, out




class Segment:
    @staticmethod
    def bg_inpaint(image_data, mask_image, fill_source=None):
        return bg_inpaint(image_data, mask_image, fill_source)

    
    @staticmethod
    def take_person_mask(img_editor_output, remove_mode=False, scale_factor=0.25): 
        a=time.perf_counter()
        if img_editor_output is None:
            gr.Info("請先上傳圖片。")
            return None, None
            
        background_img = img_editor_output.get('background')
        composite_img = img_editor_output.get('composite')

        if background_img is None or composite_img is None:
            gr.Warning("圖像編輯器輸出無效，請確保已上傳圖片。")
            return background_img, composite_img
        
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
            return background_img, composite_img
        
        num_fg_points = np.sum(initial_mask_np == 255)

        # if num_fg_points < 1:
        #     gr.Warning("GrabCut 要求至少有確定前景點。請使用藍色塗抹人物主體。")
        #     return None, None

        try:
            final_mask_pil = Segment.take_person(
                resized_bg,        # 縮小圖
                initial_mask,      # 縮小遮罩
                original_size      # 原始尺寸
            )
            
            if final_mask_pil is None:
                if remove_mode:
                    return background_img, composite_img, composite_img
                else:
                    return background_img, composite_img

            mask_np = np.array(final_mask_pil).astype(np.uint8)  # 0~255
            mask_bin = (mask_np > 127).astype(np.uint8)          # 二值化 0/1

            # -----------------------------------------------------------------
            # 形態學處理 (修補小洞與邊緣雜訊)
            # -----------------------------------------------------------------
            kernel = np.ones((3,3), np.uint8)
            mask_morph = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel, iterations=3)
            kernel = np.ones((5,5), np.uint8)
            mask_morph = cv2.morphologyEx(mask_bin, cv2.MORPH_ERODE, kernel, iterations=5)
            mask_morph = mask_morph * 255

            # -----------------------------------------------------------------
            # ★ Feather / 邊緣平滑
            # -----------------------------------------------------------------
            mask_feather = cv2.GaussianBlur(mask_morph, (25,25), sigmaX=4)
            _, mask_binary = cv2.threshold(mask_feather, 1, 255, cv2.THRESH_BINARY)

            refined_mask_pil = Image.fromarray(mask_binary.astype(np.uint8), mode="L")

            img_orig_rgb = np.array(background_img.convert("RGB"))
            person_rgba = Image.fromarray(img_orig_rgb, mode="RGB")
            person_rgba.putalpha(refined_mask_pil)

            b=time.perf_counter()
            print(b-a)
            if remove_mode:
                gr.Info("人物移除成功！")
                return person_rgba, refined_mask_pil, refined_mask_pil
            else:
                gr.Info("人物提取成功！")
                return person_rgba, refined_mask_pil
            
        except Exception as e:
            gr.Warning(f"GrabCut 處理失敗: {e}")
            print(f"ERROR: GrabCut processing failed in Segment.take_person_mask: {e}")
            return background_img, composite_img
        
    @staticmethod
    def take_fill_background(img_editor_output, background_data, scale_factor=0.25):
        import cv2, numpy as np
        from PIL import Image
        from utils.helpers.img_format_helper import ImgFormatHelper

        background_img = img_editor_output.get("background")
        composite_img = img_editor_output.get("composite")

        resized_bg = ImgFormatHelper._resize_to_scale(background_img, scale_factor)
        resized_comp = ImgFormatHelper._resize_to_scale(composite_img, scale_factor)

        bg_np = np.array(resized_bg.convert("RGB"))
        comp_np = np.array(resized_comp.convert("RGB"))

        diff = np.sum(np.abs(comp_np - bg_np), axis=2)
        painted = diff > 30

        BLUE = (50, 112, 204)
        mask = np.full(bg_np.shape[:2], cv2.GC_PR_BGD, np.uint8)

        is_blue = painted & (comp_np[:, :, 0] == BLUE[0])
        mask[is_blue] = cv2.GC_FGD

        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        cv2.grabCut(
            cv2.cvtColor(bg_np, cv2.COLOR_RGB2BGR),
            mask, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK
        )

        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype("uint8")
        fg = ImgFormatHelper._resize_to_original(fg, background_img.size, True) * 255

        src = Image.fromarray(np.array(background_img.convert("RGB")))
        src.putalpha(Image.fromarray(fg.astype(np.uint8)))

        return src, Image.fromarray(fg.astype(np.uint8))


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
    

