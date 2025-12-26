import numpy as np
import gradio as gr
from PIL import Image, ImageEnhance

from utils.helpers.ui_helper import UiHelper
from utils.helpers.color_helper import ColorHelper
from core.light import Light
from core.segment import Segment
from core.color import ColorProcessing
from core.adjustment import Adjustment



with gr.Blocks(title="第四組") as demo:
    gr.Markdown("# 第四組")
    
    # --- 狀態變數 ---
    person_state = gr.State(None) # 人物暫存
    processed_person_state = gr.State(None) # 去背後人物
    background_data_state = gr.State(None) # 背景暫存
    flip_h_state = gr.State(False) # 水平翻轉觸發
    flip_v_state = gr.State(False) # 垂直翻轉觸發
    
    new_image_state = gr.State(None) # 殺人後背景
    new_image_mask_state = gr.State(None) # 殺人後背景遮罩儲存
    background_history = gr.State([]) # 歷史紀錄
    history_index = gr.State(-1) # 歷史紀錄 index
    person_on_canvas_state = gr.State(False) # 人物是否在畫布上

    generate_light = gr.State(None)
    light_recovery = gr.State(None)
    

    with gr.Column(variant="panel"):
        with gr.Row():
            # ================= 左側：上傳與控制 =================
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("### 1. 上傳人物照片並分離")
                # gr.Markdown("💡 **藍色標記前景(+)，紅色標記背景(-)**")
                upload_input = gr.ImageEditor(
                    label="💡 藍色標記前景(+)，紅色標記背景(-)", type="pil", height=350, image_mode="RGB",
                    brush=gr.Brush(colors=["#3270cc", "#cc3232"]),
                    layers=False,
                    show_label=True, sources=["upload"]
                )
                segment_btn = gr.Button("🤏 人物提取", variant="primary", interactive=False)
                
                gr.Markdown("---")
                gr.Markdown("### 2. 上傳背景")
                bg_input = gr.Image(
                    label=None, type="pil", height=300, image_mode="RGB",
                    sources=["upload"], show_label=False
                )

            # ================= 右側：顯示、處理、編輯 =================
            with gr.Column(scale=2, min_width=400):
                
                gr.Markdown("### 提取結果預覽")
                with gr.Row(scale=1, height=250):
                    extracted_person_output = gr.Image(label="人物 (原始)", type="pil", format="png", image_mode="RGBA", height=250, interactive=False)
                    mask_output = gr.Image(label="人物遮罩", type="pil", format="png", image_mode="L", height=250, interactive=False)

                gr.Markdown("---")
                gr.Markdown("### 3. 背景編輯區")
                
                edit_area = gr.ImageEditor(
                    label="Layer 1 背景修復畫布", type="pil", format="png", image_mode="RGBA",
                    height=400, interactive=True, show_label=False, sources=[],
                    layers=False, 
                    brush=gr.Brush(colors=["#3270cc", "#cc3232"], color_mode="fixed") 
                )

                with gr.Row():
                    remove_btn = gr.Button("✂️ 移除畫筆塗抹物件並修復背景", variant="secondary", interactive=False)
                    undo_btn = gr.Button("↩️ 背景上一步", interactive=False)
                    redo_btn = gr.Button("↪️ 背景下一步", interactive=False)


        with gr.Row():
            with gr.Column(scale=2, min_width=400):
                gr.Markdown("---")
                gr.Markdown("### 4. 人物控制 (X, Y, 縮放, 旋轉)")

                # 重新加入：加入/重置人物圖層按鈕
                with gr.Row():
                    add_layer2_btn = gr.Button("➕ 加入人物至輸出", variant="primary", interactive=False)

                with gr.Row():
                    scale_slider = gr.Slider(0.01, 3.0, value=1.0, step=0.01, label="縮放比例")
                    rotation_slider = gr.Slider(-180, 180, value=0.0, step=1, label="旋轉角度")
                with gr.Row():
                    horizontal_btn = gr.Button("水平鏡像翻轉人物")
                    vertical_btn = gr.Button("垂直鏡像翻轉人物")
                with gr.Row():
                    x_slider = gr.Slider(0, 100, value=50, step=0.5, label="X 座標")
                    y_slider = gr.Slider(0, 100, value=50, step=0.5, label="Y 座標")
        
                gr.Markdown("---")
                gr.Markdown("### 最終合成結果即時預覽")
                result_output = gr.Image(
                    label="最終合成結果", type="pil", format="png", image_mode="RGBA", 
                    height=500, interactive=False, show_label=False
                )

                with gr.Row():
                    light_1 = gr.Button("打光")
                    # light_1 = gr.Button("點光源")
                    # light_2 = gr.Button("平行光")
                    # light_3 = gr.Button("聚光燈")

                with gr.Row():
                    light_strength = gr.Slider(0, 5, value=1.0, step=0.05, label="光源強度")
                    light_x_slider = gr.Slider(0, 100, value=50, step=1, label="光源 X 座標")
                    light_y_slider = gr.Slider(0, 100, value=50, step=1, label="光源 Y 座標")
                    light_Z_slider = gr.Slider(0, 1, value=0.5, step=0.02, label="光源 Z 距離")



    # ================= 各物件事件 =================
    # 合成所需的輸入參數
    composite_inputs = [background_data_state, processed_person_state, scale_slider, x_slider, y_slider, rotation_slider, person_on_canvas_state, flip_h_state, flip_v_state]

    # 1. 提取人物
    upload_input.change(fn=UiHelper.btn_interactivity, inputs=upload_input, outputs=segment_btn, queue=False)
    
    segment_btn.click(
        fn=Segment.take_person_mask,
        inputs=upload_input,
        outputs=[extracted_person_output, mask_output]
    ).success(
        fn=lambda p: (p, p), inputs=extracted_person_output, outputs=[person_state, processed_person_state]
    ).success(
        fn=lambda: gr.update(interactive=True), outputs=add_layer2_btn
    ).success(
        fn=lambda: False, outputs=person_on_canvas_state
    )

    # 加入/重置人物圖層按鈕
    add_layer2_btn.click(
        fn=lambda: True,
        inputs=None,
        outputs=person_on_canvas_state
    ).then(
        fn=ColorProcessing.match_foreground_color_to_background,
        inputs=[new_image_state, processed_person_state], # 移除人物的背景圖、人物
        outputs=processed_person_state,
    ).success(
        fn=Adjustment.scale_move_flip,
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=lambda a: a,
        inputs=result_output,
        outputs=light_recovery
    )

    # 水平翻轉觸發
    horizontal_btn.click(
        fn=lambda: True,
        inputs=None,
        outputs=flip_h_state
    ).success(
        fn=Adjustment.scale_move_flip, 
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=lambda: False,
        inputs=None,
        outputs=flip_h_state
    ).success(
        fn=lambda a: a,
        inputs=result_output,
        outputs=light_recovery
    )
    
    # 垂直翻轉觸發
    vertical_btn.click(
        fn=lambda: True,
        inputs=None,
        outputs=flip_v_state
    ).success(
        fn=Adjustment.scale_move_flip, 
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=lambda: False,
        inputs=None,
        outputs=flip_v_state
    ).success(
        fn=lambda a: a,
        inputs=result_output,
        outputs=light_recovery
    )


    # 背景初始化 (背景改變後，重新合成)
    bg_input.change(
        fn=Segment.bg_initial,
        inputs=bg_input,
        outputs=[edit_area, gr.State(None), remove_btn]
    ).success(
        fn=lambda img: UiHelper.add_to_history(img, [], -1),
        inputs=bg_input,
        outputs=[background_history, history_index]
    ).success(
        fn=lambda img: img.copy().convert("RGBA") if img else None,
        inputs=bg_input,
        outputs=background_data_state
    ).success(
        fn=lambda: gr.update(interactive=True), outputs=edit_area
    ).success(
        # 背景初始化後，重置人物已加入畫布的狀態
        fn=lambda: False, outputs=person_on_canvas_state
    ).success(
        fn=Adjustment.scale_move_flip, 
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=lambda a: a,
        inputs=result_output,
        outputs=light_recovery
    )

    # 背景編輯 (背景編輯後，更新狀態並重新合成)
    remove_btn.click(
        fn=lambda: [gr.update(interactive=False), gr.update(interactive=False)],
        inputs=None, outputs=[undo_btn, redo_btn], queue=False
    ).then(
        fn=Segment.take_person_mask, 
        inputs=[edit_area, background_data_state],
        outputs=[new_image_state, new_image_mask_state, edit_area] 
    ).then(
        fn=Segment.bg_inpaint, 
        inputs=[new_image_state, new_image_mask_state],
        outputs=[new_image_state, edit_area] 
    ).success(
        fn=lambda img: img.copy().convert("RGBA") if img else None, 
        inputs=new_image_state,
        outputs=background_data_state
    ).success(
        fn=lambda img: gr.ImageEditor(value=img), 
        inputs=background_data_state,
        outputs=edit_area, queue=False
    ).success(
        fn=UiHelper.add_to_history,
        inputs=[new_image_state, background_history, history_index],
        outputs=[background_history, history_index]
    ).success(
        fn=lambda h_idx, h_list: [gr.update(interactive=h_idx > 0), gr.update(interactive=h_idx < len(h_list) - 1)],
        inputs=[history_index, background_history],
        outputs=[undo_btn, redo_btn], queue=False
    ).success(
        fn=Adjustment.scale_move_flip, 
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=lambda a: a,
        inputs=result_output,
        outputs=light_recovery
    )

    # 歷史紀錄還原 (歷史紀錄變動後，更新狀態並重新合成)
    def history_wrapper_controls(h_list, h_idx, step):
        new_idx = h_idx + step
        if new_idx < 0: new_idx = 0
        if new_idx >= len(h_list): new_idx = len(h_list) - 1
        
        bg_img = h_list[new_idx]
        value = bg_img
            
        can_undo = new_idx > 0
        can_redo = new_idx < len(h_list) - 1
        
        return value, new_idx, gr.update(interactive=can_undo), gr.update(interactive=can_redo), bg_img

    # 綁定 Undo
    undo_btn.click(
        fn=lambda h, i: history_wrapper_controls(h, i, -1),
        inputs=[background_history, history_index],
        outputs=[edit_area, history_index, undo_btn, redo_btn, background_data_state]
    ).success(
        fn=Adjustment.scale_move_flip, 
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=lambda a: a,
        inputs=result_output,
        outputs=light_recovery
    )

    # 綁定 Redo
    redo_btn.click(
        fn=lambda h, i: history_wrapper_controls(h, i, 1),
        inputs=[background_history, history_index],
        outputs=[edit_area, history_index, undo_btn, redo_btn, background_data_state]
    ).success(
        fn=Adjustment.scale_move_flip, 
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=lambda a: a,
        inputs=result_output,
        outputs=light_recovery
    )

    # 綁定四個控制滑桿 (控制項變動時，人物必須已在畫布上才能更新)
    for control in [scale_slider, x_slider, y_slider, rotation_slider]:
        control.change(
            fn=Adjustment.scale_move_flip,
            inputs=composite_inputs,
            outputs=[result_output, processed_person_state],
            queue=False 
        ).success(
            fn=lambda a: a,
            inputs=result_output,
            outputs=light_recovery
        )

    
    # 打光
    # =====================================================================================
    light_1.click(
        fn=lambda: "point",
        inputs=None,
        outputs=generate_light
    )

    # light_2.click(
    #     fn=lambda: "directional",
    #     inputs=None,
    #     outputs=generate_light
    # )

    # light_3.click(
    #     fn=lambda: "spot",
    #     inputs=None,
    #     outputs=generate_light
    # )

    generate_light.change(
        fn=Light.lighting,
        inputs=[light_recovery, light_x_slider, light_y_slider, light_strength, light_Z_slider, generate_light],
        outputs=[result_output, light_recovery],
        queue=False 
    )

    # 綁定打光座標控制
    for l in [light_x_slider, light_y_slider, light_strength, light_Z_slider]:
        l.change(
            fn=Light.lighting,
            inputs=[light_recovery, light_x_slider, light_y_slider, light_strength, light_Z_slider, generate_light],
            outputs=[result_output, light_recovery],
            queue=False 
        )
    

if __name__ == "__main__":
    demo.launch(share=False, theme=gr.themes.Soft(), inbrowser=True)