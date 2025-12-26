import gradio as gr



# 歷史記錄的最大長度
MAX_HISTORY = 10

class UiHelper:
    @staticmethod
    def btn_interactivity(img):
        activate = img is not None
        return gr.Button(interactive=activate)
    
    @staticmethod
    def add_to_history(current_bg_img, history_list, history_index):
        if current_bg_img is None:
            return history_list, history_index
            
        # 如果索引不在末尾，則清除後面的紀錄
        if history_index < len(history_list) - 1:
            history_list = history_list[:history_index + 1]
        
        # 加入新紀錄
        history_list.append(current_bg_img.copy())

        # 限制歷史記錄長度
        if len(history_list) > MAX_HISTORY:
            history_list.pop(0)
            new_index = MAX_HISTORY - 1
        else:
            new_index = len(history_list) - 1
            
        return history_list, new_index
    
    @staticmethod
    def go_history(history_list, history_index, direction):
        if not history_list:
            return None, 0, gr.update(interactive=False), gr.update(interactive=False), None
        
        # 計算新索引
        new_index = max(0, min(len(history_list) - 1, history_index + direction))
        
        # 獲取歷史圖
        new_image = history_list[new_index]
        
        # 更新按鈕狀態
        undo_enabled = new_index > 0
        redo_enabled = new_index < len(history_list) - 1

        return new_image.copy(), new_index, gr.update(interactive=undo_enabled), gr.update(interactive=redo_enabled), new_image.copy()
    
    @staticmethod
    def reset_ui(*args):
        if len(args) > 1:
            return args

        return args[0]