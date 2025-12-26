import cv2
import numpy as np
import gradio as gr
from PIL import Image

from utils.helpers.img_format_helper import ImgFormatHelper


"""
class ColorProcessing:
    @staticmethod
    def match_foreground_color_to_background(bg: Image.Image, per: Image.Image) -> Image.Image:

        if bg is None or per is None:
            return per

        # ---- PIL → numpy ----
        bg_np = ImgFormatHelper._to_numpy(bg.convert("RGB"))
        fg_rgba = ImgFormatHelper._to_numpy(per.convert("RGBA"))

        # ---- 前景 BGR + alpha ----
        man_bgr = fg_rgba[:, :, :3]
        alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0
        mask = alpha > 0

        # ---- BGR → LAB ----
        man_lab = cv2.cvtColor(man_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab  = cv2.cvtColor(bg_np,  cv2.COLOR_BGR2LAB).astype(np.float32)

        out_lab = man_lab.copy()
        eps = 1e-6

        # =========================
        # 1) Reinhard L channel
        # =========================
        src = man_lab[:, :, 0][mask]
        ref = bg_lab[:, :, 0].reshape(-1)

        src_mean, src_std = np.mean(src), np.std(src) + eps
        ref_mean, ref_std = np.mean(ref), np.std(ref) + eps

        mapped_L = (src - src_mean) * (ref_std / src_std) + ref_mean
        out_lab[:, :, 0][mask] = mapped_L

        # =========================
        # 2) 背景彩度能量
        # =========================
        bg_A_std = np.std(bg_lab[:, :, 1])
        bg_B_std = np.std(bg_lab[:, :, 2])
        bg_chroma_energy = bg_A_std + bg_B_std

        gray_threshold = 5.0

        # =========================
        # 3) A/B 處理策略
        # =========================
        if bg_chroma_energy < gray_threshold:
            # 背景接近灰階 → 人物去彩度
            desat_strength = 0.9

            out_lab[:, :, 1][mask] = (
                (1 - desat_strength) * man_lab[:, :, 1][mask] + desat_strength * 128
            )
            out_lab[:, :, 2][mask] = (
                (1 - desat_strength) * man_lab[:, :, 2][mask] + desat_strength * 128
            )
        else:
            # 彩色背景 → 弱 Reinhard
            ab_strength = 0.35

            for c in (1, 2):
                src = man_lab[:, :, c][mask]
                ref = bg_lab[:, :, c].reshape(-1)

                src_mean, src_std = np.mean(src), np.std(src) + eps
                ref_mean, ref_std = np.mean(ref), np.std(ref) + eps

                mapped = (src - src_mean) * (ref_std / src_std) + ref_mean
                out_vals = (1 - ab_strength) * src + ab_strength * mapped
                out_lab[:, :, c][mask] = out_vals

        # =========================
        # 4) LAB → BGR → PIL
        # =========================
        out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)

        return Image.fromarray(out_bgr)
"""
"""
class ColorProcessing:
    @staticmethod
    def match_foreground_color_to_background(
        bg: Image.Image,
        per: Image.Image
    ) -> Image.Image:

        if bg is None or per is None:
            return per

        # =========================
        # 1. PIL → numpy
        # =========================
        fg_rgba = ImgFormatHelper._to_numpy(per.convert("RGBA"))
        bg_np   = ImgFormatHelper._to_numpy(bg.convert("RGB"))

        H, W = fg_rgba.shape[:2]

        # ★★★ 關鍵：背景 resize 成與前景畫布一致 ★★★
        bg_np = cv2.resize(bg_np, (W, H), interpolation=cv2.INTER_LINEAR)

        man_bgr = fg_rgba[:, :, :3]
        alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0
        mask = alpha > 0

        if not np.any(mask):
            return per

        # =========================
        # 2. BGR → LAB
        # =========================
        man_lab = cv2.cvtColor(man_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab  = cv2.cvtColor(bg_np,  cv2.COLOR_BGR2LAB).astype(np.float32)

        out_lab = man_lab.copy()
        eps = 1e-6

        # =========================
        # 3. 取「人物腳下」的背景
        # =========================
        ys, xs = np.where(mask)
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()

        pad = 15
        y0 = max(0, y0 - pad)
        y1 = min(H, y1 + pad)
        x0 = max(0, x0 - pad)
        x1 = min(W, x1 + pad)

        bg_local = bg_lab[y0:y1, x0:x1]

        # =========================
        # 4. L：Reinhard
        # =========================
        src_L = man_lab[:, :, 0][mask]
        ref_L = bg_local[:, :, 0].reshape(-1)

        out_lab[:, :, 0][mask] = (
            (src_L - np.mean(src_L)) *
            (np.std(ref_L) / (np.std(src_L) + eps)) +
            np.mean(ref_L)
        )

        # =========================
        # 5. 背景色彩分析（真正有效）
        # =========================
        bg_A = bg_local[:, :, 1]
        bg_B = bg_local[:, :, 2]

        chroma_std  = np.std(bg_A) + np.std(bg_B)
        chroma_bias = abs(np.mean(bg_A) - 128) + abs(np.mean(bg_B) - 128)

        gray_std_th   = 6.0
        sepia_bias_th = 6.0

        # =========================
        # 6. A/B 策略
        # =========================
        if chroma_std < gray_std_th and chroma_bias < sepia_bias_th:
            # ---- 黑白 ----
            out_lab[:, :, 1][mask] = 128
            out_lab[:, :, 2][mask] = 128

        elif chroma_bias >= sepia_bias_th:
            # ---- Sepia / Yellow ----
            cast = 0.8
            shift_A = np.mean(bg_A) - np.mean(man_lab[:, :, 1][mask])
            shift_B = np.mean(bg_B) - np.mean(man_lab[:, :, 2][mask])

            out_lab[:, :, 1][mask] += cast * shift_A
            out_lab[:, :, 2][mask] += cast * shift_B

        else:
            # ---- 一般彩色 ----
            ab_strength = 0.35
            for c in [1, 2]:
                src = man_lab[:, :, c][mask]
                ref = bg_local[:, :, c].reshape(-1)
                mapped = (
                    (src - np.mean(src)) *
                    (np.std(ref) / (np.std(src) + eps)) +
                    np.mean(ref)
                )
                out_lab[:, :, c][mask] = (1 - ab_strength) * src + ab_strength * mapped

        # =========================
        # 7. 回 RGBA
        # =========================
        out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)

        out_rgba = np.dstack([out_bgr, (alpha * 255).astype(np.uint8)])
        return Image.fromarray(out_rgba, mode="RGBA")
"""

class ColorProcessing:
    @staticmethod
    def match_foreground_color_to_background(bg: Image.Image, per: Image.Image) -> Image.Image:

        if bg is None or per is None:
            return per

        # =========================
        # 1. PIL → numpy (B/G/R/A)
        # =========================
        # 💡 注意：ImgFormatHelper._to_numpy 應返回 BGR(A)
        fg_bgra = ImgFormatHelper._to_numpy(per.convert("RGBA"))
        bg_np   = ImgFormatHelper._to_numpy(bg.convert("RGB"))

        H, W = fg_bgra.shape[:2]

        # 確保背景和前景大小一致 (對於 Color Transfer 步驟 1-4)
        bg_np = cv2.resize(bg_np, (W, H), interpolation=cv2.INTER_LINEAR)

        # 提取 BGR 人物和 Alpha
        man_bgr = fg_bgra[:, :, :3]
        alpha = fg_bgra[:, :, 3].astype(np.float32) / 255.0
        mask = alpha > 0

        if not np.any(mask):
            return per

        # =========================
        # 2. bgr → LAB
        # =========================
        # 💡 注意：OpenCV 預設是 BGR <-> LAB
        man_lab = cv2.cvtColor(man_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab  = cv2.cvtColor(bg_np,   cv2.COLOR_BGR2LAB).astype(np.float32)

        out_lab = man_lab.copy()
        eps = 1e-6

        # =========================
        # 3. L：局部背景統計量提取
        # =========================
        ys, xs = np.where(mask)
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()

        pad = 15
        y0 = max(0, y0 - pad)
        y1 = min(H, y1 + pad)
        x0 = max(0, x0 - pad)
        x1 = min(W, x1 + pad)

        # 局部背景數據 (已裁切到人物周圍)
        bg_local = bg_lab[y0:y1, x0:x1] 

        src_L = man_lab[:, :, 0][mask]
        ref_L = bg_local[:, :, 0].reshape(-1)

        # L 通道匹配 (保持不變，使用局部背景)
        out_lab[:, :, 0][mask] = (
            (src_L - np.mean(src_L)) *
            (np.std(ref_L) / (np.std(src_L) + eps)) +
            np.mean(ref_L)
        )

        # =========================
        # 4. A/B：色彩匹配邏輯
        # =========================
        # 💡 使用全局背景統計量計算 Chroma 判斷 (保持原邏輯)
        bg_A = bg_lab[:, :, 1]
        bg_B = bg_lab[:, :, 2]
        
        # 這裡仍然使用全局統計量判斷背景是否為灰階/褐色調
        chroma_std  = np.std(bg_A) + np.std(bg_B)
        chroma_bias = abs(np.mean(bg_A) - 128) + abs(np.mean(bg_B) - 128)

        gray_std_th  = 6.0
        sepia_bias_th = 6.0

        if chroma_std < gray_std_th and chroma_bias < sepia_bias_th:
            # 灰階背景：去飽和度處理 (保持原邏輯)
            desat = 0.95
            out_lab[:, :, 1][mask] = (1 - desat) * man_lab[:, :, 1][mask] + desat * 128
            out_lab[:, :, 2][mask] = (1 - desat) * man_lab[:, :, 2][mask] + desat * 128

        elif chroma_bias >= sepia_bias_th:
            man_A = man_lab[:, :, 1][mask]
            man_B = man_lab[:, :, 2][mask]

            bg_A_mean = np.mean(bg_A)
            bg_B_mean = np.mean(bg_B)

            shift_A = bg_A_mean - np.mean(man_A)
            shift_B = bg_B_mean - np.mean(man_B)

            chroma = np.sqrt((man_A - 128)**2 + (man_B - 128)**2)
            chroma_norm = np.clip(chroma / 20.0, 0, 1)

            boost = 1.0 + (1.0 - chroma_norm) * 0.8   # ★ 降低

            sepia_A = +6
            sepia_B = +14

            out_lab[:, :, 1][mask] = man_A + boost * (0.7 * shift_A + sepia_A)
            out_lab[:, :, 2][mask] = man_B + boost * (0.7 * shift_B + sepia_B)

            # ★ 老照片褪色感
            out_lab[:, :, 1][mask] = 0.85 * out_lab[:, :, 1][mask] + 0.15 * 128
            out_lab[:, :, 2][mask] = 0.85 * out_lab[:, :, 2][mask] + 0.15 * 128
        else:
            # ★ 關鍵修正區塊：使用局部背景統計量進行 A/B 通道匹配 ★
            ab_strength = 0.35
            for c in [1, 2]:
                src = man_lab[:, :, c][mask]
                
                # 💡 修正點：ref_local 必須從 bg_local (局部背景) 中提取 A 或 B 通道
                # bg_local 是在步驟 3 中裁切的人物周圍的 LAB 數據
                ref_local = bg_local[:, :, c].reshape(-1)  

                # 進行色彩統計匹配 (Color Transfer)
                mapped = (
                    (src - np.mean(src)) *
                    (np.std(ref_local) / (np.std(src) + eps)) +
                    np.mean(ref_local)
                )
                
                # 應用混合
                out_lab[:, :, c][mask] = (1 - ab_strength) * src + ab_strength * mapped

        # =========================
        # 5. 回 RGBA
        # =========================
        out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
        # 💡 注意：LAB → BGR
        out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR) 

        # 組合 BGR 和 Alpha
        out_rgba = np.dstack([out_bgr, (alpha * 255).astype(np.uint8)])
        # 最終 PIL 輸出應為 RGBA 模式
        return Image.fromarray(cv2.cvtColor(out_rgba, cv2.COLOR_BGRA2RGBA), mode="RGBA")
