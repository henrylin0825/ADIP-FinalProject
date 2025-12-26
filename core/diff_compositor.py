import cv2
import numpy as np
import os



def refine_mask_by_diff(origin_bg, bg_with_p_fill, diff_ratio_slider, diff_sensitivity_slider, paste_y, rotated_height):
    if origin_bg is None or bg_with_p_fill is None:
        return bg_with_p_fill

    # 強制確保輸入是 Numpy Array (避免 PIL 對象傳入)
    origin_bg = np.array(origin_bg)
    bg_with_p_fill = np.array(bg_with_p_fill)

    # 尺寸對齊 (OpenCV resize 格式為 (w, h))
    h, w = bg_with_p_fill.shape[:2]
    if origin_bg.shape[0] != h or origin_bg.shape[1] != w:
        origin_bg = cv2.resize(origin_bg, (w, h))

    # 1. 計算影像差
    diff = cv2.absdiff(origin_bg, bg_with_p_fill)
    
    # 如果是 4 通道，只取前 3 通道計算差異，避免 Alpha 干擾
    if diff.shape[-1] == 4:
        diff = diff[:, :, :3]
        
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY) # 注意這裡用 RGB2GRAY 如果你是 PIL 轉過來的

    # -------------------------------------------------
    # 2. 二值化：找出「被你影響的區域」
    # -------------------------------------------------
    _, diff_mask = cv2.threshold(diff_gray, diff_sensitivity_slider, 255, cv2.THRESH_BINARY) # 調整差異敏感度，在介面用滑條調整

    # -------------------------------------------------
    # 3. 只保留下半部（前排人物）
    # -------------------------------------------------
    # y_cut = int(h * diff_ratio_slider) # 調整人物消除多少，在介面用滑條調整
    # mask = np.zeros_like(diff_mask)
    # mask[y_cut:, :] = diff_mask[y_cut:, :]

    y_cut_abs = int(paste_y + (rotated_height * diff_ratio_slider))
    
    # 防止數值越界
    y_cut_abs = max(0, min(h - 1, y_cut_abs))

    mask = np.zeros_like(diff_mask)
    mask[y_cut_abs:, :] = diff_mask[y_cut_abs:, :]
    
    # -------------------------------------------------
    # 4. 形態學：清除殘渣 + 連成實體
    # -------------------------------------------------

    # (A) 先用 opening 清掉人物底下的小殘留
    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    # (B) 再用 close 把主要遮擋連起來
    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (25, 25)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # (C) 最後柔化邊緣
    mask = cv2.GaussianBlur(mask, (31, 31), 0)
    # ★ 關鍵：重新二值化，消除 ghost
    _, mask = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)
    # ===== 到這裡為止，mask 是乾淨的 0 / 255 =====
    
    
    # -------------------------------------------------
    # ★ 4.5 邊緣 feather（只影響邊界）
    # -------------------------------------------------
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated = cv2.dilate(mask, kernel_edge)
    edge = cv2.subtract(dilated, mask)

    edge_blur = cv2.GaussianBlur(edge, (21, 21), 0)

    mask = mask.copy()
    mask[edge > 0] = edge_blur[edge > 0]
    
    # ===== feather 完成，mask 邊緣變柔 =====

    """
    # -------------------------------------------------
    # 4. 形態學：把遮擋連成實體
    # -------------------------------------------------
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.GaussianBlur(mask, (31, 31), 0)
    """

    # 5. 合成 (確保 mask_f 廣播到 3 通道)
    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    
    # 確保 bg 也是 3 通道
    final = origin_bg[:,:,:3] * mask_f + bg_with_p_fill[:,:,:3] * (1.0 - mask_f)
    return final.astype(np.uint8)