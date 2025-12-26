import gradio as gr

from utils.helpers.ui_helper import UiHelper

from core.light import Light
from core.segment import Segment
from core.color import ColorProcessing
from core.adjustment import Adjustment

from core.flaw_process import fix



dark_js = """
() => {
    const url = new URL(window.location.href);
    if (url.searchParams.get('__theme') !== 'dark') {
        url.searchParams.set('__theme', 'dark');
        window.location.replace(url.href);
    }else if (url.searchParams.get('__theme') == 'dark') {
        url.searchParams.set('__theme', 'light');
        window.location.replace(url.href);
    }
}
"""

with gr.Blocks(title="第四組") as demo:
    # --- 狀態變數 ---
    # =================================================================
    person_state = gr.State(None) # 人物暫存
    processed_person_state = gr.State(None) # 去背後人物
    background_data_state = gr.State(None) # 背景暫存
    flip_h_state = gr.State(False) # 水平翻轉觸發
    flip_v_state = gr.State(False) # 垂直翻轉觸發
    fill_direction_state = gr.State("left")  # left / right / both
    
    new_image_state = gr.State(None) # 處理後背景
    new_image_mask_state = gr.State(None) # 背景遮罩儲存
    background_history = gr.State([]) # 歷史紀錄
    history_index = gr.State(-1) # 歷史紀錄 index
    person_on_canvas_state = gr.State(False) # 人物是否在畫布上
    fill_bg_source_state = gr.State(None)        # ★ 填補來源背景 (RGBA)
    fill_bg_source_mask_state = gr.State(None)   # ★ 填補來源遮罩


    after_fusion = gr.State(None) # 融合後人物

    generate_light = gr.State(False)
    light_recovery = gr.State(None)

    gr_false = gr.State(False)   
    # =================================================================

    block_height_1 = 400

    # =================================================================

    with gr.Row():
        with gr.Column(scale=12):
            gr.Markdown("# 第四組")

        with gr.Column(scale=1):
            with gr.Row():
                gr.Markdown("")
                theme_btn = gr.Button("🌞 / 🌙  切換模式", variant="secondary", size="sm")

    gr.Markdown("---")

    with gr.Column(variant="panel"):
        with gr.Row():
            # ================= 左側：上傳與控制 =================
            with gr.Column(scale=1):
                gr.Markdown("## 1. 上傳人物照片並分離")
                gr.Markdown("<span style='color:red'>💡 可使用 點 / 線 / 大面積塗抹 方式進行標記</span>")
                upload_input = gr.ImageEditor(
                    label="💡 藍色標記前景(+)，紅色標記背景(-)", 
                    type="pil", 
                    image_mode="RGB",
                    height=block_height_1, 
                    brush=gr.Brush(colors=["#3270cc", "#cc3232"]),
                    layers=False,
                    show_label=True, sources=["upload"]
                )
                with gr.Row():
                    fix_btn_1 = gr.Button("🔧 瑕疵修復", interactive=False)
                    segment_btn = gr.Button("🤏 人物提取", interactive=False)

            with gr.Column(scale=1):
                gr.Markdown("## 2. 提取結果預覽")
                gr.Markdown("<br>")

                with gr.Row():
                    extracted_person_output = gr.Image(label="人物", type="pil", format="png", image_mode="RGBA", height=block_height_1 + 75, interactive=False)
                    mask_output = gr.Image(label="人物遮罩", type="pil", format="png", image_mode="L", height=block_height_1 + 75, interactive=False)
        
        # -----------------------------------------------------------------------------------------------------------------

        gr.Markdown("---")
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## 3. 上傳背景")
                gr.Markdown("<br>")

                bg_input = gr.Image(
                    label=None, 
                    type="pil", 
                    height=block_height_1 + 126, 
                    image_mode="RGB",
                    sources=["upload"], 
                    show_label=False
                )
                fix_btn_2 = gr.Button("🔧 瑕疵修復", interactive=False)


            with gr.Column(scale=2):
                gr.Markdown("## 4. 背景編輯區")
                gr.Markdown("<span style='color:red'>💡 可使用 點 / 線 / 大面積塗抹 方式進行標記、移除物件，也可直接點擊 \"加入人物至輸出\" 按鈕進行後續處理</span>")
                
                edit_area = gr.ImageEditor(
                    label="Layer 1 背景修復畫布", 
                    type="pil", 
                    format="png", 
                    image_mode="RGBA",
                    height=block_height_1, 
                    interactive=True, 
                    show_label=False, 
                    sources=[],
                    layers=False, 
                    brush=gr.Brush(colors=["#3270cc", "#cc3232"], color_mode="fixed") 
                )

                # 新增功能：選擇填補方向按鈕（帶有變亮/變暗邏輯）
                # with gr.Row():
                #     gr.Markdown("<span style='color:red'>🔍 選擇修復填補參考方向</span>")

                # with gr.Row():
                #     # 初始狀態：left 預設變亮 (primary)
                #     fill_left_btn = gr.Button("⬅️ 用左邊補", variant="primary") 
                #     fill_both_btn = gr.Button("🔼 用上邊補", variant="secondary")
                #     fill_right_btn = gr.Button("➡️ 用右邊補", variant="secondary")

            with gr.Row():
                undo_btn = gr.Button("↩️ 背景上一步", interactive=False)

                extract_fill_bg_btn = gr.Button(
                    "🧩 擷取填補背景來源（GrabCut）",
                    interactive=False
                )

                remove_btn = gr.Button("✂️ 移除畫筆塗抹物件並修復背景", interactive=False)
                redo_btn = gr.Button("↪️ 背景下一步", interactive=False)

                fill_bg_preview = gr.Image(
                    label="填補來源背景（預覽）",
                    type="pil",
                    format="png",
                    image_mode="RGBA",
                    height=200,
                    interactive=False,
                    show_label=True
                )


        # -----------------------------------------------------------------------------------------------------------------

        with gr.Row():
            with gr.Column(scale=2, min_width=400):
                gr.Markdown("---")
                gr.Markdown("## 5. 人物控制 (X, Y, 縮放, 旋轉)")

                # 重新加入：加入/重置人物圖層按鈕
                with gr.Row():
                    horizontal_btn = gr.Button("◐ 水平鏡像翻轉人物", interactive=False)
                    add_layer2_btn = gr.Button("➕ 加入人物至輸出", interactive=False)
                    vertical_btn = gr.Button("◓ 垂直鏡像翻轉人物", interactive=False)

                with gr.Row():
                    scale_slider = gr.Slider(0.01, 3.0, value=0.5, step=0.01, label="縮放比例")
                    rotation_slider = gr.Slider(-180, 180, value=0.0, step=1, label="旋轉角度")
                # with gr.Row():
                #     horizontal_btn = gr.Button("◐ 水平鏡像翻轉人物")
                #     vertical_btn = gr.Button("◓ 垂直鏡像翻轉人物")
                with gr.Row():
                    x_slider = gr.Slider(0, 100, value=50, step=0.5, label="X 座標")
                    y_slider = gr.Slider(0, 100, value=50, step=0.5, label="Y 座標")
                
                with gr.Row():
                    diff_ratio_slider = gr.Slider(0, 1, value=0.45, step=0.01, label="差分比例")
                    diff_sensitivity_slider = gr.Slider(0, 100, value=80, step=0.5, label="差分靈敏度")
        
                gr.Markdown("---")
                gr.Markdown("## 6. 最終合成結果即時預覽")
                result_output = gr.Image(
                    label="最終合成結果", type="pil", format="png", image_mode="RGBA", 
                    height=500, interactive=False, show_label=False
                )

                with gr.Row():
                    fusion = gr.Button("💞 人物融合", interactive=False)
                    light_1 = gr.Button("🌞 最後打光", interactive=False)
                    # light_1 = gr.Button("點光源")
                    # light_2 = gr.Button("平行光")
                    # light_3 = gr.Button("聚光燈")

                with gr.Row():
                    light_strength = gr.Slider(0, 5, value=0.5, step=0.05, label="光源強度")
                    light_x_slider = gr.Slider(0, 100, value=50, step=1, label="光源 X 座標")
                    light_y_slider = gr.Slider(0, 100, value=50, step=1, label="光源 Y 座標")
                    light_Z_slider = gr.Slider(0, 1, value=0.5, step=0.02, label="光源 Z 距離")



    # ================= 各物件事件 =================
    # 合成所需的輸入參數
    composite_inputs = [background_data_state, processed_person_state, scale_slider, x_slider, y_slider, rotation_slider, person_on_canvas_state, flip_h_state, flip_v_state, 
                        diff_ratio_slider, diff_sensitivity_slider, bg_input]
    person_use_img = [person_state, processed_person_state, after_fusion]
    person_use_bt = [add_layer2_btn, horizontal_btn, vertical_btn, fusion, light_1, fix_btn_1]

    

    # 提取人物
    upload_input.change(
        fn=lambda img: [UiHelper.btn_interactivity(img), UiHelper.btn_interactivity(img)], 
        inputs=upload_input, 
        outputs=[segment_btn, fix_btn_1],
        queue=False
    ).success(
        fn=lambda: (
            gr.State(None), gr.State(None), gr.State(None),
            gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False), 
            gr.update(interactive=False), gr.update(interactive=False)
        ),
        inputs=None,
        outputs=[person_state, processed_person_state, after_fusion, 
                 add_layer2_btn, horizontal_btn, vertical_btn, fusion, light_1]
    ).success(
        fn=lambda: (None, None),
        inputs=None,
        outputs=[extracted_person_output, mask_output]
    )

    fix_btn_1.click(
        fn=fix,
        inputs=upload_input,
        outputs=upload_input
    )
    
    segment_btn.click(
        fn=Segment.take_person_mask,
        inputs=upload_input,
        outputs=[extracted_person_output, mask_output]
    ).success(
        fn=lambda p: [p, p], 
        inputs=extracted_person_output, 
        outputs=[person_state, processed_person_state]
    ).success(
        fn=lambda: gr.update(interactive=True), 
        outputs=add_layer2_btn
    ).success(
        fn=UiHelper.reset_ui,
        inputs=[gr_false],
        outputs=[person_on_canvas_state]
    ).success(
        fn=lambda: (
            gr.update(interactive=True),
            gr.update(interactive=True),
            gr.update(interactive=True),
            gr.update(interactive=True),
            gr.update(interactive=True),
            gr.update(interactive=True)
        ),
        inputs=None,
        outputs=[add_layer2_btn, horizontal_btn, vertical_btn, fusion, light_1, fix_btn_1]
    )

    # =====================================================================================

    # 背景初始化
    bg_input.change(
        fn=Segment.bg_initial,
        inputs=bg_input,
        outputs=[edit_area, gr.State(None), remove_btn]
    ).success(
        fn=lambda img: UiHelper.add_to_history(img, [], -1),
        inputs=bg_input,
        outputs=[background_history, history_index]
    ).success(
        fn=lambda img: [img.copy().convert("RGBA") if img else None for _ in range(2)],
        inputs=bg_input,
        outputs=[background_data_state, new_image_state]
    ).success(
        fn=lambda: gr.update(interactive=True), 
        outputs=edit_area
    ).success(
        fn=lambda: gr.update(interactive=True), 
        outputs=fix_btn_2
    ).success(
        fn=Adjustment.scale_move_flip, 
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false, gr_false],
        outputs=[light_recovery, person_on_canvas_state, generate_light]
    ).success(
        fn=lambda: gr.update(interactive=True),
        outputs=extract_fill_bg_btn
    ).success(
        fn=lambda: (None, None, None),
        inputs=None,
        outputs=[fill_bg_source_state, fill_bg_source_mask_state, fill_bg_preview]
    )


    fix_btn_2.click(
        fn=fix,
        inputs=bg_input,
        outputs=bg_input
    )
    
    # 背景編輯 (背景編輯後，更新狀態並重新合成)
    extract_fill_bg_btn.click(
    fn=Segment.take_fill_background,
    inputs=[edit_area, background_data_state],
    outputs=[fill_bg_source_state, fill_bg_source_mask_state]
    ).success(
        fn=lambda img: img,
        inputs=fill_bg_source_state,
        outputs=fill_bg_preview
    )

    remove_btn.click(
        fn=lambda: [gr.update(interactive=False), gr.update(interactive=False)],
        inputs=None, outputs=[undo_btn, redo_btn], queue=False
    ).then(
        fn=Segment.take_person_mask, 
        inputs=[edit_area, background_data_state],
        outputs=[new_image_state, new_image_mask_state, edit_area]
    ).then(
        fn=Segment.bg_inpaint, 
        inputs=[new_image_state, new_image_mask_state, fill_bg_source_state],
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
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false],
        outputs=[light_recovery, generate_light]
    )

    # 方向切換與按鈕 UI 更新邏輯
    def update_fill_ui(direction):
        updates = [
            gr.update(variant="secondary"), # Left
            gr.update(variant="secondary"), # Right
            gr.update(variant="secondary"), # Both
            direction # state
        ]
        if direction == "left":
            updates[0] = gr.update(variant="primary")
        elif direction == "right":
            updates[1] = gr.update(variant="primary")
        elif direction == "both":
            updates[2] = gr.update(variant="primary")
        return updates

    # fill_left_btn.click(
    #     fn=lambda: update_fill_ui("left"),
    #     inputs=None,
    #     outputs=[fill_left_btn, fill_right_btn, fill_both_btn, fill_direction_state],
    #     queue=False
    # )
    # fill_right_btn.click(
    #     fn=lambda: update_fill_ui("right"),
    #     inputs=None,
    #     outputs=[fill_left_btn, fill_right_btn, fill_both_btn, fill_direction_state],
    #     queue=False
    # )
    # fill_both_btn.click(
    #     fn=lambda: update_fill_ui("both"),
    #     inputs=None,
    #     outputs=[fill_left_btn, fill_right_btn, fill_both_btn, fill_direction_state],
    #     queue=False
    # )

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
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false],
        outputs=[light_recovery, generate_light]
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
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false],
        outputs=[light_recovery, generate_light]
    )

    # =====================================================================================

    # 加入/重置人物圖層按鈕
    add_layer2_btn.click(
        fn=lambda: True,
        inputs=None,
        outputs=person_on_canvas_state
    ).success(
        fn=Adjustment.scale_move_flip,
        inputs=composite_inputs,
        outputs=[result_output, processed_person_state]
    ).success(
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false],
        outputs=[light_recovery, generate_light]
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
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false, gr_false],
        outputs=[light_recovery, flip_h_state, generate_light]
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
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false, gr_false],
        outputs=[light_recovery, flip_v_state, generate_light]
    )

    # 綁定四個控制滑桿 (控制項變動時，人物必須已在畫布上才能更新)
    for control in [scale_slider, x_slider, y_slider, rotation_slider, diff_ratio_slider, diff_sensitivity_slider]:
        control.change(
            fn=Adjustment.scale_move_flip,
            inputs=composite_inputs,
            outputs=[result_output, processed_person_state],
            queue=False 
        ).success(
            fn=UiHelper.reset_ui,
            inputs=[result_output, gr_false],
            outputs=[light_recovery, generate_light]
        )

    # 融合
    # =====================================================================================
    fusion_inputs = [
        new_image_state, 
        processed_person_state, 
        scale_slider, 
        x_slider, 
        y_slider, 
        rotation_slider,
        flip_h_state,
        flip_v_state
    ]

    fusion.click(
        fn=ColorProcessing.match_foreground_color_to_background,
        inputs=fusion_inputs, # 移除人物的背景圖、人物
        outputs=after_fusion,
    ).success(
        fn=Adjustment.scale_move_flip,
        inputs=[background_data_state, after_fusion, scale_slider, x_slider, y_slider, rotation_slider, person_on_canvas_state, flip_h_state, flip_v_state, 
                diff_ratio_slider, diff_sensitivity_slider, bg_input],
        outputs=[result_output, after_fusion],
        queue=False
    ).success(
        fn=UiHelper.reset_ui,
        inputs=[result_output, gr_false],
        outputs=[light_recovery, generate_light]
    )

    
    # 打光
    # =====================================================================================
    light_1.click(
        fn=lambda state: not state,
        inputs=generate_light,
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

    theme_btn.click(None, None, None, js=dark_js)

if __name__ == "__main__":
    custom_theme = gr.themes.Citrus(
        primary_hue="blue", 
        secondary_hue="sky",
        neutral_hue="slate",
    )
    
    demo.launch(share=False, theme=custom_theme, css="footer{display:none !important}", inbrowser=True, server_port=8817)