import cv2
import numpy as np
from PIL import Image
from utils.helpers.img_format_helper import ImgFormatHelper


# TODO: A
class ColorProcessing:
    @staticmethod
    def _calculate_rotated_bbox_dimensions(width, height, angle_degrees):
        angle_radians = np.deg2rad(angle_degrees)
        cos_a = np.abs(np.cos(angle_radians))
        sin_a = np.abs(np.sin(angle_radians))
        return (
            int(width * cos_a + height * sin_a),
            int(width * sin_a + height * cos_a)
        )

    @staticmethod
    def _hist_match_channel(source, template, mask):
        src_pixels = source[mask].ravel()
        tmpl_pixels = template.ravel()
        if src_pixels.size == 0 or tmpl_pixels.size == 0:
            return source

        s_vals, bin_idx, s_cnt = np.unique(src_pixels, return_inverse=True, return_counts=True)
        t_vals, t_cnt = np.unique(tmpl_pixels, return_counts=True)

        s_q = np.cumsum(s_cnt).astype(np.float64)
        s_q /= s_q[-1]
        t_q = np.cumsum(t_cnt).astype(np.float64)
        t_q /= t_q[-1]

        mapped_vals = np.interp(s_q, t_q, t_vals)
        out = source.copy()
        out[mask] = mapped_vals[bin_idx]
        return out

    @staticmethod
    def match_foreground_color_to_background(
        bg: Image.Image,
        per: Image.Image,
        scale: float,
        pos_x: float,
        pos_y: float,
        rotation_angle: float,
        flip_h_state: bool,
        flip_v_state: bool
    ) -> Image.Image:

        if bg is None or per is None:
            return per

        # -------------------------------------------------
        # 1. 人物 alpha bbox（真正人物範圍）
        # -------------------------------------------------
        fg_bgra = ImgFormatHelper._to_numpy(per.convert("RGBA"))
        alpha = fg_bgra[:, :, 3]
        nz = np.where(alpha > 0)

        if nz[0].size == 0:
            return per

        y0, y1 = nz[0].min(), nz[0].max() + 1
        x0, x1 = nz[1].min(), nz[1].max() + 1

        fg_crop = fg_bgra[y0:y1, x0:x1]
        alpha_crop = fg_crop[:, :, 3].astype(np.float32) / 255.0
        person_mask = alpha_crop > 0.01

        ph, pw = fg_crop.shape[:2]

        # -------------------------------------------------
        # 2. 人物 bbox 映射到背景座標（⚠️ 不使用旋轉 bbox）
        # -------------------------------------------------
        scaled_w = pw * scale
        scaled_h = ph * scale

        bbox_w = int(round(scaled_w))
        bbox_h = int(round(scaled_h))

        bg_w, bg_h = bg.size
        cx = bg_w / 2 + (pos_x - 50) / 100 * bg_w
        cy = bg_h / 2 + (pos_y - 50) / 100 * bg_h

        bbox_x_bg = int(round(cx - bbox_w / 2))
        bbox_y_bg = int(round(cy - bbox_h / 2))

        # -------------------------------------------------
        # 3. 背景裁切（人物 bbox + pad）
        # -------------------------------------------------
        pad = 15
        x0_bg = max(0, bbox_x_bg - pad)
        y0_bg = max(0, bbox_y_bg - pad)
        x1_bg = min(bg_w, bbox_x_bg + bbox_w + pad)
        y1_bg = min(bg_h, bbox_y_bg + bbox_h + pad)

        bg_region = bg.crop((x0_bg, y0_bg, x1_bg, y1_bg))
        region_w, region_h = bg_region.size

        # -------------------------------------------------
        # DEBUG
        # -------------------------------------------------
        # cv2.imshow("DEBUG BG ring", cv2.cvtColor(np.array(bg_region), cv2.COLOR_RGB2BGR))
        # cv2.imshow("DEBUG Person", cv2.cvtColor(fg_crop[:, :, :3], cv2.COLOR_BGR2RGB)) # 偏藍正常 主要確認 BBOX 是否為人物四周而非整個人物圖層
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        # -------------------------------------------------
        # 4. 背景 LAB（去除人物實際 alpha 區域）
        # -------------------------------------------------
        bg_lab = cv2.cvtColor(
            ImgFormatHelper._to_numpy(bg_region.convert("RGB")),
            cv2.COLOR_BGR2LAB
        ).astype(np.float32)

        bg_mask = np.ones((region_h, region_w), dtype=bool)

        # 人物 alpha 投影到背景
        py0 = max(0, -bbox_y_bg)
        px0 = max(0, -bbox_x_bg)
        py1 = min(ph, region_h - (bbox_y_bg - y0_bg))
        px1 = min(pw, region_w - (bbox_x_bg - x0_bg))

        by0 = bbox_y_bg - y0_bg + py0
        bx0 = bbox_x_bg - x0_bg + px0
        by1 = by0 + (py1 - py0)
        bx1 = bx0 + (px1 - px0)

        bg_mask[by0:by1, bx0:bx1] &= ~person_mask[py0:py1, px0:px1]

        ref_L = bg_lab[:, :, 0][bg_mask]
        ref_A = bg_lab[:, :, 1][bg_mask]
        ref_B = bg_lab[:, :, 2][bg_mask]

        # -------------------------------------------------
        # 5. 人物 LAB + 直方圖匹配
        # -------------------------------------------------
        man_lab = cv2.cvtColor(fg_crop[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
        out_lab = man_lab.copy()

        out_lab[:, :, 0] = ColorProcessing._hist_match_channel(man_lab[:, :, 0], ref_L, person_mask)
        out_lab[:, :, 1] = ColorProcessing._hist_match_channel(man_lab[:, :, 1], ref_A, person_mask)
        out_lab[:, :, 2] = ColorProcessing._hist_match_channel(man_lab[:, :, 2], ref_B, person_mask)

        # -------------------------------------------------
        # 6. 回貼 alpha，還原為原始人物圖層大小
        # -------------------------------------------------
        out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
        out_bgra_crop = np.dstack([out_bgr, (alpha_crop * 255).astype(np.uint8)])

        # 建立與原始人物圖層相同大小的空 BGRA
        full_h, full_w = fg_bgra.shape[:2]
        out_full = np.zeros((full_h, full_w, 4), dtype=np.uint8)

        # 貼回原本 alpha bbox 位置
        out_full[y0:y1, x0:x1] = out_bgra_crop

        return ImgFormatHelper._to_pil(out_full)