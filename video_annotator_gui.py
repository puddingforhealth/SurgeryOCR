#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time


import json
import numpy as np
from pathlib import Path
from typing import Optional

import cv2
from PIL import Image, ImageTk, ImageDraw, ImageColor
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog, TclError

import traceback
import colorsys

from utils.cv_processing import (
    binarize_pil,
    calculate_roi_diff,
    calculate_average_binary_diff,
    resize_keep_aspect,
)
from utils.get_configs import (
    load_roi_config,
    load_roi_header_config,
    load_pattern_name_mapping,
    save_roi_config,
    resolve_stage_rois,
    update_stage_roi,
)
from utils.get_paths import (
    get_analysis_root,
    resolve_video_analysis_dir,
    set_analysis_root,
)
from utils.viewer_context import (
    analysis_machine,
    analysis_rois,
    machine_config,
    numeric_summary_regions,
    scene_stage_changes,
)
from utils.video_display import fit_video_size
from utils.workstation_theme import (
    COLORS as UI,
    MONO,
    KeyHintBar,
    TimeRuler,
    WidgetHint,
    install_theme,
    button as ui_button,
)
from utils.workstation_interactions import (
    EVENTS,
    FRAME_TRACK,
    PANEL_HINTS,
    SHORTCUTS,
    TIMELINE,
    ReadoutFeedback,
    adjacent_segment,
    format_timecode,
    hint_context,
    navigation_owned_by_widget,
    route_action,
    segment_at,
    step_track,
)
from utils.indexed_video import IndexedVideoCapture, VideoIndexError
from utils.viewer_reference import ReferenceChecker, recorded_segment, region_segments


def is_release_mode():
    """
    Determines if the application is running in RELEASE mode by checking
    if it's a frozen executable and if its name contains 'Release'.
    """
    # Check if the application is running as a frozen executable (packaged by PyInstaller)
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        executable_name = os.path.basename(sys.executable)
        # Check if the executable name contains 'Release'
        if "Release" in executable_name:
            print("INFO: Running in RELEASE mode (detected from executable name).")
            return True

    # In all other cases (running as script, or a Dev build), it's DEV mode.
    print("INFO: Running in DEV mode.")
    return False


IS_RELEASE = is_release_mode()


# --- 兼容 PyInstaller 的路徑處理 ---
def resource_path(relative_path):
    """獲取資源的絕對路徑，兼容開發環境和 PyInstaller 打包環境"""
    try:
        # PyInstaller 創建一個臨時文件夾並將路徑存儲在 _MEIPASS 中
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)


"""回傳 config/rois.json 路徑"""


def get_roi_config_path():
    return Path(resource_path("config")) / "rois.json"


def get_pattern_map_path():
    return Path(resource_path("config")) / "pattern_name_mapping.json"


"""回傳 config/surgery_stage_rois.json 路徑"""


def get_surgery_stage_roi_config_path():
    return Path(resource_path("config")) / "surgery_stage_rois.json"


# PEDAL and STAGE always get a track so the timeline layout stays the same;
# the status regions get one only when the analysis has them (machine 1 has no AS).
TIMELINE_FIXED_REGIONS = ("PEDAL", "STAGE")
TIMELINE_OPTIONAL_REGIONS = ("AS", "STATUS")
# What each track shows, for the labels left of the timeline.
TIMELINE_TRACK_NAMES = {
    "FRAME": "幀軸 FRAME",
    "PEDAL": "踏板 PEDAL",
    "STAGE": "階段 STAGE",
    "AS": "AS 圖示",
    "STATUS": "Occlusion",
}


def timeline_regions(regions_data) -> list:
    """Track names to draw on the timeline for a stage_analysis 'regions' dict."""
    return list(TIMELINE_FIXED_REGIONS) + [
        r for r in TIMELINE_OPTIONAL_REGIONS if r in (regions_data or {})
    ]


frame_width = 80
content_width = 180
end_frame_width = 80
iop_width = 100
asp_width = 120
vac_width = 150


# -------------------- 主GUI --------------------
class VideoAnnotator(tk.Frame):
    VID_W, VID_H = 800, 450
    # ROI = (1640, 445, 1836, 525) # Wird aus roi_dict geladen
    OCR_CONF_TH = 0.5
    TRACK_LABEL_WIDTH = 92
    TIMELINE_IDLE_HEADING = "分析時間軸 · 實際時間    （點一下軌道即可用方向鍵瀏覽）"

    # Video player 相關屬性
    video_cap = None  # cv2.VideoCapture 實例
    video_path = None  # 當前影片路徑
    video_fps = 30.0  # 影片 FPS
    video_total_frames = 0  # 總幀數
    video_duration = 0.0  # 影片總時長(秒)
    video_playing = False  # 是否正在播放
    video_timer_id = None  # 播放定時器 ID

    def __init__(self, master: tk.Tk):
        super().__init__(master)
        self.master = master

        self.master.title("SurgeryOCR — 手術影像分析工作站")
        self.master.geometry("1440x900")
        self.master.minsize(1050, 720)
        self.ui_style = install_theme(master)
        self.configure(bg=UI["background"])
        self.master.protocol("WM_DELETE_WINDOW", self._on_closing)
        self.pack(fill="both", expand=True)

        self.video_file_path: Optional[Path] = None
        self.video_title = ""
        self.cap_ui: Optional[cv2.VideoCapture] = None
        self.cap_worker: Optional[cv2.VideoCapture] = None

        self.total_frames = 0
        self.fps = 30
        self.current_frame_idx = 0
        self._last_video_frame = None
        self._video_resize_after = None
        self._video_viewport_size = None
        self._readout_frame = None
        self.motion_enabled = tk.BooleanVar(value=True)
        self._shortcut_window = None
        self.playback_active = False
        self._play_loop_id = None

        # 影片原始解析度（載入影片後更新）
        self.original_vid_w = 0
        self.original_vid_h = 0

        # 資料模型
        self.annotations = {}
        self.change_cache = {}  # Stores {frame_idx: bool}
        self.roi_coords = None

        # OCR數據緩存，用於性能優化
        self.ocr_cache = {}  # {region_name: {frame: ocr_text}}
        self.ocr_data_cache = {}  # {region_name: [ocr_records]} 用於階段分析

        # 控制表格同步的標誌
        self._user_clicked_treeview = False  # 用戶是否手動點擊了表格
        self._programmatic_tree_selection = None
        self._tree_selection_generation = 0
        self.sub_roi_coords = None
        self.region_name = ""
        self.roi_dict = {}

        # 手術階段ROI相關變量
        self.surgery_stage_roi_dict = {}  # 手術階段ROI配置
        self.surgery_stage_mode = False  # 是否在手術階段ROI模式
        self.current_surgery_stage_region = ""  # 當前選中的手術階段區域

        # 手術階段ROI座標變量
        self.surgery_stage_x1_var = tk.IntVar(value=0)
        self.surgery_stage_y1_var = tk.IntVar(value=0)
        self.surgery_stage_x2_var = tk.IntVar(value=0)
        self.surgery_stage_y2_var = tk.IntVar(value=0)

        # 手術階段ROI預覽相關變量
        self.stage_roi_preview_label = None
        self.stage_roi_preview_image = None
        self.stage_roi_preview_size = (150, 50)  # 預覽區域大小
        self.roi_diff_label = None
        self.sub_roi_rect_id = None  # 用於在canvas上繪製sub ROI框
        self.diff_table = None  # 用於顯示差異表格
        self.diff_canvas = None

        # 階段分析與時間軸標籤（Stage Tags）
        self.stage_analysis = None  # 讀取 data/<video>/stage_analysis.json 後的資料

        # 同步控制變數
        self._sync_in_progress = False
        self._is_arrow_key_navigation = False
        self.stage_tag_panel = None
        self.stage_tag_canvas = None  # 將被替換為多軌道系統
        self.stage_tag_controls_frame = None
        self.stage_tag_meta = {}  # canvas_item_id -> {region, pattern, start, end, avg_rmse}
        self.stage_tag_roi_vars = {}  # region -> tk.BooleanVar
        self.stage_tag_visible = tk.BooleanVar(value=True)
        self.stage_tracks_mode = "tags"  # 保留擴展

        # 多軌道時間軸系統
        self.timeline_tracks = {}  # region_name -> {'canvas': canvas, 'meta': {}, 'frame': frame}
        self.timeline_track_labels = {}  # region_name -> label widget
        self._keyboard_panel = EVENTS  # which panel the arrow keys drive
        self._active_track = None  # timeline track the arrow keys move along
        self.timeline_container = None
        self.timeline_main_canvas = None
        self.timeline_tracks_frame = None
        self.timeline_v_scrollbar = None
        self.track_height = 22  # 每個軌道的高度
        self.track_spacing = 4  # 軌道間距
        self.show_alignment_grid = False  # 是否顯示對齊網格（測試用）
        self.roi_color_map = {
            "PEDAL": "#007bff",  # A modern, vibrant blue
            "STAGE": "#28a745",  # A clear, distinct green
            "AS": "#fd7e14",
            "STATUS": "#dc3545",
        }

        # 色彩生成方案 (HSV)
        self.color_variation_params = {
            "PEDAL": {"h_shift": 0.02, "s_factor": 0.9, "v_factor": 0.85},
            "STAGE": {"h_shift": 0.03, "s_factor": 0.95, "v_factor": 0.9},
        }

        # ROI圖像快取系統
        self._reference_checker = None
        # 各階段區域上一幀 ROI 快取
        self.previous_stage_roi_images = {}

        # 手術階段ROI進階分析窗口
        self.surgery_stage_roi_test_window = None
        self.surgery_stage_roi_test_active = False

        # 狀態標誌
        self.status_var = tk.StringVar(value="就緒")

        self.hsv_s_threshold_var = tk.IntVar(value=30)
        self.gray_threshold_var = tk.IntVar(value=150)

        if IS_RELEASE:
            pass
        else:
            self.ocr_test_window = None
            self.ocr_test_active = False
            import torch
            from models.OCR_interface import get_ocr_model

            self.ocr_iface = get_ocr_model(
                model_type="easyocr",
                gpu=torch.cuda.is_available(),
                lang_list=["en"],
                confidence_threshold=self.OCR_CONF_TH,
                debug_output=True,  # 啟用詳細調試輸出
            )

        # 載入 pattern ID 到名稱的對應
        self.pattern_name_map = load_pattern_name_mapping(get_pattern_map_path())

        self.roi_x1_var = tk.IntVar(value=0)
        self.roi_y1_var = tk.IntVar(value=0)
        self.roi_x2_var = tk.IntVar(value=0)
        self.roi_y2_var = tk.IntVar(value=0)

        self._create_widgets()

        # 預加載手術階段ROI配置
        self._load_surgery_stage_roi_config()

        # 預加載OCR ROI配置
        self._load_roi_config()

        for sequence, _, _, action in SHORTCUTS:
            master.bind(
                sequence, lambda event, action=action: self._on_shortcut(action, event)
            )
        # Handle before Treeview's native class bindings, avoiding a double event step.
        for sequence, _, _, action in SHORTCUTS:
            self.tree.bind(
                sequence, lambda event, action=action: self._on_shortcut(action, event)
            )

    def _on_shortcut(self, action, event=None):
        if event is not None:
            widget = event.widget
            # Keyboard events in text and selection controls belong to that control.
            navigation = {
                "play",
                "previous_frame",
                "next_frame",
                "previous_second",
                "next_second",
                "previous_event",
                "next_event",
                "first",
                "last",
                "edit",
            }
            if action in navigation and navigation_owned_by_widget(
                widget.winfo_class(), space=action == "play"
            ):
                return None
        action = route_action(self._keyboard_panel, action, self._active_track)
        if action in ("previous_track", "next_track"):
            self._stop_playback()
            target = step_track(
                self._timeline_axes(),
                self._active_track,
                -1 if action == "previous_track" else 1,
            )
            if target:
                self._set_active_track(target)
            return "break"
        if action in ("previous_segment", "next_segment"):
            self._jump_segment(-1 if action == "previous_segment" else 1)
            return "break"
        if action == "review" and self._keyboard_panel == TIMELINE:
            self._set_keyboard_panel(EVENTS)
            self.master.focus_set()
            return "break"
        if action == "open":
            self._load_video()
        elif action == "results":
            self._choose_analysis_root()
        elif action == "save":
            if not self.surgery_stage_mode:
                self._save_annotations(self.region_name, notify=False)
        elif action == "goto":
            self._stop_playback()
            self.goto_var.set(self.current_frame_idx)
            self.goto_entry.focus_set()
            self.goto_entry.selection_range(0, "end")
        elif action == "play":
            self._toggle_playback()
        elif action in (
            "previous_frame",
            "next_frame",
            "previous_second",
            "next_second",
            "first",
            "last",
        ):
            self._stop_playback()
            if self.video_total_frames > 0:
                delta = -1 if action.startswith("previous") else 1
                target = (
                    0
                    if action == "first"
                    else self.video_total_frames - 1
                    if action == "last"
                    else self._frame_at_time(
                        self._frame_time(self.current_frame_idx) + delta
                    )
                    if action.endswith("second")
                    else max(
                        0,
                        min(
                            self.video_total_frames - 1, self.current_frame_idx + delta
                        ),
                    )
                )
                self._is_arrow_key_navigation = True
                self._show_frame(target)
        elif action in ("previous_event", "next_event"):
            if self.tree.get_children():
                (self._on_up_key if action == "previous_event" else self._on_down_key)()
        elif action in ("ocr", "stage"):
            self.mode_notebook.select(
                self.ocr_mode_frame if action == "ocr" else self.surgery_mode_frame
            )
        elif action in ("previous_region", "next_region"):
            combo = (
                self.surgery_stage_combobox
                if self.surgery_stage_mode
                else self.region_combobox
            )
            values = list(combo["values"])
            if values:
                current = values.index(combo.get()) if combo.get() in values else 0
                combo.set(
                    values[
                        (current + (-1 if action == "previous_region" else 1))
                        % len(values)
                    ]
                )
                combo.event_generate("<<ComboboxSelected>>")
        elif action == "edit":
            if self.tree.selection():
                self._on_edit_annotation(event)
        elif action == "review":
            self.master.focus_set()
        elif action == "help":
            self._show_shortcuts()
        return "break"

    def _show_shortcuts(self):
        if self._shortcut_window is not None and self._shortcut_window.winfo_exists():
            self._shortcut_window.lift()
            self._shortcut_window.focus_force()
            return
        dialog = tk.Toplevel(self)
        self._shortcut_window = dialog
        dialog.title("SurgeryOCR — 鍵盤操作")
        dialog.transient(self.master)
        dialog.resizable(False, False)
        content = tk.Frame(dialog, padx=22, pady=16)
        content.pack(fill="both", expand=True)
        tk.Label(
            content,
            text="鍵盤操作",
            font=("Microsoft JhengHei UI", 16, "bold"),
            anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        tk.Label(
            content,
            text="方向鍵作用在最後用滑鼠點的區塊：右側事件紀錄（預設），或下方時間軸。\n"
            "時間軸第一列是整部影片的幀軸：點或拖曳即跳轉，之後 ← → 逐幀、Shift + ← → 約一秒。\n"
            "點分析軌道後：← → 跳到上一段／下一段，目前那段加白框；↑ ↓ 在幀軸與各軌道間切換。\n"
            "Esc 或點事件紀錄即交回；事件可雙擊或按 Enter 修正，右鍵刪除或看詳情。\n"
            "輸入框保留游標操作；Esc 返回影片操作。",
            fg=UI["muted"],
            anchor="w",
            justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 12))
        for row, (_, key, description, _) in enumerate(
            (s for s in SHORTCUTS if s[1]), start=2
        ):
            tk.Label(content, text=key, fg=UI["accent"], font=MONO, anchor="w").grid(
                row=row, column=0, sticky="w", padx=(0, 24), pady=4
            )
            tk.Label(content, text=description, anchor="w").grid(
                row=row, column=1, sticky="w", pady=4
            )
        tk.Checkbutton(
            content,
            text="啟用幀號／時間變動高亮",
            variable=self.motion_enabled,
            selectcolor=UI["raised"],
            command=self._readout_feedback.stop,
            anchor="w",
        ).grid(row=30, column=0, columnspan=2, sticky="w", pady=(14, 4))

        def close(event=None):
            dialog.destroy()
            self.master.focus_set()
            return "break"

        ui_button(content, "返回工作區  Esc", close).grid(
            row=31, column=0, columnspan=2, sticky="e", pady=(8, 0)
        )
        dialog.bind("<Escape>", close)
        dialog.update_idletasks()
        dialog.focus_force()

    def _update_frame_readout(self, frame_idx, timestamp_sec, *, animate=True):
        changed = self._readout_frame != frame_idx
        self._readout_frame = frame_idx
        self.lbl_frame_num.config(text=f"FRAME  {frame_idx:,}")
        self.lbl_timecode.config(
            text=f"{format_timecode(timestamp_sec)} / {format_timecode(self.video_duration)}"
        )
        if changed and animate and self.motion_enabled.get():
            self._readout_feedback.pulse()
        elif not animate or not self.motion_enabled.get():
            self._readout_feedback.stop()

    def _frame_time(self, frame_idx):
        if isinstance(self.video_cap, IndexedVideoCapture):
            return self.video_cap.frame_time(frame_idx)
        return frame_idx / (self.video_fps or 30)

    def _frame_at_time(self, seconds):
        if isinstance(self.video_cap, IndexedVideoCapture):
            return self.video_cap.frame_at_time(seconds)
        return max(0, min(self.video_total_frames - 1, int(seconds * self.video_fps)))

    def _on_left_key(self, event=None):
        """處理左鍵事件 - 前一幀"""
        self._stop_playback()
        print("左鍵按下 - 前一幀")
        self._is_arrow_key_navigation = True
        self._step_frame(-1)
        return "break"  # 阻止事件繼續傳播

    def _on_right_key(self, event=None):
        """處理右鍵事件 - 後一幀"""
        self._stop_playback()
        print("右鍵按下 - 後一幀")
        self._is_arrow_key_navigation = True
        self._step_frame(+1)
        return "break"  # 阻止事件繼續傳播

    def _on_up_key(self, event=None):
        """處理上鍵事件 - 在TreeView中選擇上一項並跳轉"""
        self._stop_playback()
        print("上鍵按下 - TreeView上一項")

        # 如果TreeView沒有內容，顯示提示
        if not self.tree.get_children():
            print("TreeView中沒有項目")
            messagebox.showinfo("提示", "沒有分析結果，請先進行分析")
            return "break"

        # 獲取目前選中的項目
        current_selection = self.tree.selection()
        all_items = list(self.tree.get_children())

        if not current_selection:
            # 如果沒有選中項目，選擇最後一項
            if all_items:
                self.tree.selection_set(all_items[-1])
                self.tree.focus(all_items[-1])
                self._reveal_treeview_item(all_items[-1])
                self._jump_to_selected_frame()
        else:
            # 找到當前項目的索引
            current_item = current_selection[0]
            try:
                current_index = all_items.index(current_item)
                # 選擇上一項（如果在第一項，循環到最後一項）
                if current_index > 0:
                    prev_item = all_items[current_index - 1]
                else:
                    prev_item = all_items[-1]  # 循環到最後一項

                self.tree.selection_set(prev_item)
                self.tree.focus(prev_item)
                self._reveal_treeview_item(prev_item)
                self._jump_to_selected_frame()

            except ValueError:
                print("找不到當前選中項目的索引")

        return "break"

    def _on_down_key(self, event=None):
        """處理下鍵事件 - 在TreeView中選擇下一項並跳轉"""
        self._stop_playback()
        print("下鍵按下 - TreeView下一項")

        # 如果TreeView沒有內容，顯示提示
        if not self.tree.get_children():
            print("TreeView中沒有項目")
            messagebox.showinfo("提示", "沒有分析結果，請先進行分析")
            return "break"

        # 獲取目前選中的項目
        current_selection = self.tree.selection()
        all_items = list(self.tree.get_children())

        if not current_selection:
            # 如果沒有選中項目，選擇第一項
            if all_items:
                self.tree.selection_set(all_items[0])
                self.tree.focus(all_items[0])
                self._reveal_treeview_item(all_items[0])
                self._jump_to_selected_frame()
        else:
            # 找到當前項目的索引
            current_item = current_selection[0]
            try:
                current_index = all_items.index(current_item)
                # 選擇下一項（如果在最後一項，循環到第一項）
                if current_index < len(all_items) - 1:
                    next_item = all_items[current_index + 1]
                else:
                    next_item = all_items[0]  # 循環到第一項

                self.tree.selection_set(next_item)
                self.tree.focus(next_item)
                self._reveal_treeview_item(next_item)
                self._jump_to_selected_frame()

            except ValueError:
                print("找不到當前選中項目的索引")

        return "break"

    def _jump_to_selected_frame(self):
        """跳轉到TreeView中選中項目對應的幀"""
        self._stop_playback()
        selected_items = self.tree.selection()
        if not selected_items:
            return

        selected_id = selected_items[0]

        try:
            # 從顯示文字中解析幀號
            frame_display = self.tree.set(selected_id, "frame")
            frame_idx = self._parse_frame_from_display(frame_display)
            content = self.tree.set(selected_id, "content")

            # 轉換為時間戳
            timestamp_sec = self._frame_time(frame_idx)

            print(f"跳轉到選中的時間: {timestamp_sec:.2f}s (幀: {frame_idx})")
            self._show_frame(frame_idx)

            # 更新狀態欄
            self._update_status_bar(
                f"已跳轉到時間 {timestamp_sec:.2f}s (幀 {frame_idx}): {content}"
            )

        except (ValueError, KeyError, TclError) as e:
            print(f"跳轉到選中幀時出錯: {e}")

    def _create_widgets(self):
        """Build the review workspace; existing commands own all analysis behavior."""
        # Compact identity strip: no simulated live/AI/medical measurements.
        brand = tk.Frame(self, bg=UI["background"])
        brand.pack(fill="x", padx=18, pady=(7, 6))
        tk.Label(
            brand, text="◉", fg=UI["accent"], bg=UI["background"], font=("Segoe UI", 18)
        ).pack(side="left", padx=(0, 10))
        tk.Label(
            brand, text="SurgeryOCR", bg=UI["background"], font=("Segoe UI", 17, "bold")
        ).pack(side="left")
        tk.Label(
            brand,
            text="手術影像分析工作站",
            fg=UI["muted"],
            bg=UI["background"],
            font=("Microsoft JhengHei UI", 10),
        ).pack(side="left", padx=18)
        ui_button(brand, "快捷鍵  F1", self._show_shortcuts, padx=9, pady=2).pack(
            side="right"
        )
        tk.Label(
            brand,
            text="SURGICAL REVIEW",
            fg=UI["muted"],
            padx=12,
            bg=UI["background"],
            font=("Consolas", 9),
        ).pack(side="right")

        # File operations and paths occupy separate rows so long names cannot hide buttons.
        # Top band: file actions and page tabs on the left; the ROI comparison
        # (last / current frame) on the right, above the event list and as wide
        # as it, so neither the previews nor the list are squeezed.
        top = tk.Frame(self, bg=UI["background"])
        top.pack(fill="x", padx=16, pady=(0, 8))
        compare = tk.Frame(
            top,
            width=320,
            height=1,
            highlightthickness=1,
            highlightbackground=UI["border"],
        )
        compare.pack(side="right", fill="y", padx=(10, 0))
        compare.pack_propagate(False)
        self.roi_compare_frame = compare
        compare_title = tk.Frame(compare)
        compare_title.pack(fill="x", padx=10, pady=(6, 2))
        tk.Label(
            compare_title,
            text="ROI 影格對比",
            fg=UI["muted"],
            font=("Microsoft JhengHei UI", 9, "bold"),
        ).pack(side="left")
        self.roi_diff_label = tk.Label(
            compare_title, text="Diff: -", fg=UI["accent"], font=MONO
        )
        self.roi_diff_label.pack(side="right")
        previews = tk.Frame(compare)
        previews.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        previews.columnconfigure((0, 1), weight=1, uniform="previews")
        previews.rowconfigure(1, weight=1)
        for column, text in enumerate(("上一影格", "目前影格")):
            tk.Label(
                previews, text=text, fg=UI["muted"], font=("Microsoft JhengHei UI", 8)
            ).grid(row=0, column=column, sticky="w", padx=(0, 6))
        self.stage_roi_preview_label = tk.Label(
            previews, bg=UI["video"], width=1, height=1
        )
        self.stage_roi_preview_label.grid(row=1, column=0, sticky="nsew", padx=(0, 4))
        self.current_roi_preview_label = tk.Label(
            previews, bg=UI["video"], width=1, height=1
        )
        self.current_roi_preview_label.grid(row=1, column=1, sticky="nsew", padx=(4, 0))
        top_left = tk.Frame(top, bg=UI["background"])
        top_left.pack(side="left", fill="both", expand=True)

        files = tk.Frame(
            top_left,
            bg=UI["panel"],
            highlightthickness=1,
            highlightbackground=UI["border"],
        )
        files.pack(fill="x", pady=(0, 8))
        actions = tk.Frame(files)
        actions.pack(fill="x", padx=12, pady=(8, 6))
        self.btn_load = ui_button(
            actions, "＋ 載入影片", self._load_video, primary=True
        )
        self.btn_load.pack(side="left", padx=(0, 8))
        self.btn_analysis_root = ui_button(
            actions, "分析資料夾…", self._choose_analysis_root
        )
        self.btn_analysis_root.pack(side="left")
        self.lbl_video_path = tk.Label(
            actions, text="選擇影片以開始檢視", fg=UI["muted"], anchor="w", width=1
        )
        self.lbl_video_path.pack(side="left", fill="x", expand=True, padx=16)
        self.btn_save = ui_button(
            actions, "儲存標註", lambda: self._save_annotations(self.region_name)
        )
        self.btn_save.pack(side="right")
        path_row = tk.Frame(files)
        path_row.pack(fill="x", padx=14, pady=(0, 7))
        tk.Label(
            path_row, text="RESULT SOURCE", fg=UI["accent"], font=("Consolas", 8)
        ).pack(side="left")
        self.lbl_analysis_dir = tk.Label(
            path_row,
            text="",
            fg=UI["muted"],
            anchor="w",
            width=1,
            font=("Microsoft JhengHei UI", 9),
        )
        self.lbl_analysis_dir.pack(side="left", fill="x", expand=True, padx=(12, 0))
        self._update_analysis_dir_label()

        # Page tabs: the value readings (OCR) and the pattern-matched states.
        header = tk.Frame(top_left, bg=UI["background"])
        header.pack(fill="x")
        self.mode_notebook = ttk.Notebook(header)
        self.mode_notebook.pack(side="left", fill="both", expand=True)
        self.ocr_mode_frame = ttk.Frame(self.mode_notebook)
        self.surgery_mode_frame = ttk.Frame(self.mode_notebook)
        self.mode_notebook.add(self.ocr_mode_frame, text="數值追蹤  Alt+1")
        self.mode_notebook.add(self.surgery_mode_frame, text="狀態追蹤  Alt+2")
        for parent, label in (
            (self.ocr_mode_frame, "OCR 監測區域"),
            (self.surgery_mode_frame, "狀態區域"),
        ):
            row = tk.Frame(parent)
            row.pack(fill="x", padx=14, pady=6)
            tk.Label(row, text=label, fg=UI["muted"]).pack(side="left", padx=(0, 12))
            if parent is self.ocr_mode_frame:
                self.region_var = tk.StringVar()
                self.region_combobox = ttk.Combobox(
                    row, textvariable=self.region_var, state="readonly", width=12
                )
                self.region_combobox.pack(side="left")
                self.region_combobox.bind(
                    "<<ComboboxSelected>>", self._on_region_select
                )
            else:
                self.surgery_stage_region_var = tk.StringVar()
                self.surgery_stage_combobox = ttk.Combobox(
                    row,
                    textvariable=self.surgery_stage_region_var,
                    state="readonly",
                    width=12,
                )
                self.surgery_stage_combobox.pack(side="left")
                self.surgery_stage_combobox.bind(
                    "<<ComboboxSelected>>", self._on_surgery_stage_region_select
                )
            tk.Label(
                row,
                text="Alt + ↑ ↓ 切換區域",
                fg=UI["muted"],
                font=("Microsoft JhengHei UI", 8),
            ).pack(side="left", padx=(12, 0))
        self.mode_notebook.bind("<<NotebookTabChanged>>", self._on_mode_tab_changed)
        self.mode_notebook.select(self.ocr_mode_frame)
        self._update_mode_specific_controls()

        # Reserve the footer and timeline before the expanding video body.
        footer = tk.Frame(self, bg=UI["background"])
        footer.pack(side="bottom", fill="x", padx=18, pady=(4, 9))
        self.footer_hint = KeyHintBar(footer)
        self.footer_hint.pack(side="right")
        self.footer_hint.show(*PANEL_HINTS[EVENTS])
        tk.Label(
            footer,
            textvariable=self.status_var,
            fg=UI["muted"],
            bg=UI["background"],
            font=("Microsoft JhengHei UI", 9),
            anchor="w",
            width=1,
        ).pack(side="left", fill="x", expand=True, padx=(0, 16))

        # Timeline card: transport and readouts on top, then one row per axis.
        # Every row has the same label column on the left, so the frame axis and
        # the analysis tracks share one x scale.
        timeline_frame = tk.Frame(
            self, highlightthickness=1, highlightbackground=UI["border"]
        )
        self.timeline_frame = timeline_frame
        timeline_frame.pack(side="bottom", fill="x", padx=16, pady=(0, 5))
        toolbar = tk.Frame(timeline_frame)
        toolbar.pack(fill="x", padx=12, pady=(8, 6))
        self.btn_play = ui_button(
            toolbar, "▶ 播放", self._toggle_playback, primary=True, width=7
        )
        self.btn_play.pack(side="left", padx=(0, 12))
        self.lbl_frame_num = tk.Label(
            toolbar,
            text="FRAME  —",
            fg=UI["text"],
            font=("Consolas", 13, "bold"),
            anchor="w",
        )
        self.lbl_frame_num.pack(side="left")
        self.lbl_timecode = tk.Label(
            toolbar,
            text="00:00:00.00 / 00:00:00.00",
            fg=UI["text"],
            font=("Consolas", 10),
            anchor="w",
        )
        self.lbl_timecode.pack(side="left", padx=(12, 16))
        self._readout_feedback = ReadoutFeedback(
            self, self.lbl_frame_num, self.lbl_timecode
        )
        self.goto_var = tk.IntVar(value=0)
        self.goto_entry = ttk.Entry(
            toolbar, textvariable=self.goto_var, width=8, font=MONO
        )
        self.goto_entry.pack(side="left")
        self.goto_entry.bind("<Return>", self._on_goto_frame)
        ui_button(toolbar, "跳幀", self._on_goto_frame, padx=7).pack(
            side="left", padx=(5, 0)
        )
        self.timeline_heading = tk.Label(
            toolbar,
            text=self.TIMELINE_IDLE_HEADING,
            fg=UI["muted"],
            anchor="e",
            width=1,
            font=("Microsoft JhengHei UI", 9, "bold"),
        )
        self.timeline_heading.pack(side="left", fill="x", expand=True, padx=(16, 0))

        tracks_container = tk.Frame(timeline_frame)
        tracks_container.pack(fill="x", padx=12, pady=(0, 8))
        ruler_row = tk.Frame(
            tracks_container, height=self.track_height + 2 + self.track_spacing
        )
        ruler_row.pack(fill="x")
        ruler_row.pack_propagate(False)
        ruler_label_box = tk.Frame(ruler_row, width=self.TRACK_LABEL_WIDTH)
        ruler_label_box.pack(side="left", fill="y")
        ruler_label_box.pack_propagate(False)
        self.frame_axis_label = tk.Label(
            ruler_label_box,
            text=TIMELINE_TRACK_NAMES[FRAME_TRACK],
            bg=UI["panel"],
            fg=UI["text"],
            anchor="w",
            padx=5,
            relief="solid",
            bd=1,
            cursor="hand2",
            font=("Microsoft JhengHei UI", 8, "bold"),
        )
        self.frame_axis_label.pack(
            fill="both", expand=True, pady=(0, self.track_spacing)
        )
        self.frame_axis_label.bind(
            "<Button-1>", lambda event: self._set_active_track(FRAME_TRACK)
        )
        self.slider_var = tk.DoubleVar()
        self.slider = TimeRuler(
            ruler_row,
            self.slider_var,
            command=self._on_slider_move,
            height=self.track_height,
        )
        self.slider.pack(
            side="left", fill="x", expand=True, pady=(0, self.track_spacing)
        )
        self.slider.bind("<Button-1>", self._on_frame_axis_press, add="+")
        self.slider.bind("<ButtonRelease-1>", self._on_slider_release)
        rows = tk.Frame(tracks_container)
        rows.pack(fill="x")
        self.timeline_labels_frame = tk.Frame(rows, width=self.TRACK_LABEL_WIDTH)
        self.timeline_labels_frame.pack(side="left", fill="y")
        self.timeline_tracks_frame = tk.Frame(rows)
        self.timeline_tracks_frame.pack(side="left", fill="both", expand=True)

        body = tk.Frame(self, bg=UI["background"])
        body.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        # The event list runs the full height of the video card.
        self.annotation_frame = tk.Frame(
            body, width=320, highlightthickness=1, highlightbackground=UI["border"]
        )
        self.annotation_frame.pack(side="right", fill="y")
        self.annotation_frame.pack_propagate(False)
        annotation_heading = tk.Frame(self.annotation_frame)
        annotation_heading.pack(fill="x", padx=12, pady=(11, 2))
        tk.Label(
            annotation_heading,
            text="事件紀錄",
            font=("Microsoft JhengHei UI", 11, "bold"),
        ).pack(side="left")
        self.lbl_event_count = tk.Label(
            annotation_heading,
            text="0 筆",
            fg=UI["accent"],
            font=("Microsoft JhengHei UI", 9),
        )
        self.lbl_event_count.pack(side="right")
        self.lbl_edit_hint = tk.Label(
            self.annotation_frame,
            text="雙擊或 Enter 修正標註 · 右鍵刪除或看詳情",
            fg=UI["muted"],
            anchor="w",
            font=("Microsoft JhengHei UI", 8),
        )
        self.lbl_edit_hint.pack(fill="x", padx=12, pady=(0, 8))
        tree_area = tk.Frame(self.annotation_frame)
        tree_area.pack(fill="both", expand=True)
        tree_yscroll = ttk.Scrollbar(tree_area, orient="vertical")
        tree_yscroll.pack(side="right", fill="y")
        tree_xscroll = ttk.Scrollbar(tree_area, orient="horizontal")
        tree_xscroll.pack(side="bottom", fill="x")
        self.tree = ttk.Treeview(
            tree_area,
            columns=("frame", "content"),
            show="headings",
            yscrollcommand=tree_yscroll.set,
            xscrollcommand=tree_xscroll.set,
        )
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.tag_configure("review_alternate", background=UI["raised"])
        self.empty_events_label = tk.Label(
            self.tree, text="載入影片後顯示分析事件", fg=UI["muted"]
        )
        self.tree.heading("frame", text="時間(幀號)")
        self.tree.heading("content", text="標註內容")
        self.tree.column("frame", width=frame_width + 30, anchor="center")
        self.tree.column("content", width=content_width, anchor="center")
        tree_yscroll.config(command=self.tree.yview)
        tree_xscroll.config(command=self.tree.xview)
        self.tree.bind("<Double-1>", self._on_edit_annotation)
        self.tree.bind("<Return>", self._on_edit_annotation)
        self.tree.bind("<<TreeviewSelect>>", self._on_treeview_select)
        self._setup_treeview_context_menu()

        video_card = tk.Frame(
            body, highlightthickness=1, highlightbackground=UI["border"]
        )
        video_card.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self.video_card = video_card
        video_heading = tk.Frame(video_card)
        video_heading.pack(fill="x", padx=12, pady=(9, 8))
        tk.Label(
            video_heading, text="手術影像", font=("Microsoft JhengHei UI", 11, "bold")
        ).pack(side="left")
        self.lbl_video_meta = tk.Label(
            video_heading,
            text="等比例檢視  /  ROI 疊圖",
            fg=UI["muted"],
            font=("Consolas", 9),
            width=1,
            anchor="e",
        )
        self.lbl_video_meta.pack(side="left", fill="x", expand=True, padx=(12, 0))
        video_frame = tk.Frame(
            video_card, width=self.VID_W, height=self.VID_H, bg=UI["video"]
        )
        video_frame.pack(fill="both", expand=True, padx=1, pady=(0, 1))
        video_frame.pack_propagate(False)
        self.lbl_video = tk.Label(
            video_frame,
            bg=UI["video"],
            fg=UI["muted"],
            bd=0,
            highlightthickness=0,
            padx=0,
            pady=0,
            text="手術影像工作區\n\n載入影片，檢視 OCR 數值與手術階段",
            font=("Microsoft JhengHei UI", 13),
            justify="center",
        )
        self.lbl_video.pack(fill="both", expand=True)
        self.lbl_video.bind("<Configure>", self._on_video_resize)
        self.roi_rect_id = None
        self._update_roi_fields()
        self._update_roi_ui()
        self._ui_hints = [
            WidgetHint(self.btn_load, "載入影片 · Ctrl+O"),
            WidgetHint(self.btn_analysis_root, "選擇分析資料夾 · Ctrl+Shift+O"),
            WidgetHint(self.btn_save, "儲存 OCR 標註 · Ctrl+S"),
            WidgetHint(self.btn_play, "播放／暫停 · Space"),
            WidgetHint(
                self.goto_entry, "輸入 0 起算的幀號 · Enter 跳轉 · Esc 返回影片"
            ),
            WidgetHint(
                self.lbl_video_path,
                lambda: (
                    str(self.video_path) if self.video_path else "載入影片以開始檢視"
                ),
            ),
            WidgetHint(
                self.lbl_analysis_dir, lambda: self.lbl_analysis_dir.cget("text")
            ),
        ]
        self.tree.bind("<<ReviewSelectionSettled>>", self._finish_tree_selection)
        self.tree.bind(
            "<ButtonPress-1>", self._clear_programmatic_tree_selection, add="+"
        )
        self.tree.bind(
            "<ButtonPress-1>", lambda event: self._set_keyboard_panel(EVENTS), add="+"
        )
        self._update_event_summary()

    def _format_frame_display(self, frame_idx: int) -> str:
        """將幀號格式化為時間顯示: "12.34s(371)" """
        if self.video_fps > 0:
            timestamp_sec = self._frame_time(frame_idx)
            return f"{timestamp_sec:.2f}s({frame_idx})"
        else:
            return str(frame_idx)

    def _parse_frame_from_display(self, display_text: str) -> int:
        """從時間顯示文字中解析出幀號: "12.34s(371)" -> 371"""
        try:
            display_str = str(display_text)
            # 查找括號中的幀號
            start = display_str.find("(")
            if start != -1:
                end = display_str.find(")", start)
                if end != -1:
                    frame_str = display_str[start + 1 : end]
                    return int(frame_str)
            # 如果找不到括號，嘗試直接解析為數字
            return int(display_str)
        except (ValueError, IndexError):
            return 0

    def _get_current_display_image(self):
        """獲取當前應該顯示的圖像（原始或處理後）"""
        if self.is_processed_mode and self.roi_image_processed is not None:
            return self.roi_image_processed
        else:
            return self.roi_image_original

    def _update_roi_display(self):
        """更新ROI圖像顯示 - 支援原始/處理圖像切換"""
        try:
            # 計算新的顯示尺寸
            self._calculate_display_size()

            # 更新Canvas尺寸
            self.roi_canvas.config(scrollregion=(0, 0, self.display_w, self.display_h))

            # 獲取當前應該顯示的圖像
            current_image = self._get_current_display_image()

            # 創建放大的圖像 - 使用最近鄰插值保持像素邊界清晰
            display_image = current_image.resize(
                (self.display_w, self.display_h),
                Image.Resampling.NEAREST,  # 使用NEAREST保持像素邊界清晰
            )

            border_size = 2
            width, height = display_image.size
            bordered_image = Image.new(
                "RGB", (width + 2 * border_size, height + 2 * border_size), "white"
            )
            bordered_image.paste(display_image, (border_size, border_size))
            display_image = bordered_image

            # 更新PhotoImage
            self.roi_photo = ImageTk.PhotoImage(display_image)

            # 清除舊圖像和矩形
            self.roi_canvas.delete("image")
            self.roi_canvas.delete("sub_rect")

            # 在Canvas上顯示新圖像
            self.roi_canvas.create_image(
                0, 0, anchor="nw", image=self.roi_photo, tags="image"
            )

            # 重新繪製已選擇的子區域 (OCR模式)
            if hasattr(self, "sub_regions") and self.sub_regions:
                self._redraw_sub_regions()

            # 在手術階段分析模式下，繪製精細分析框
            if (
                hasattr(self, "surgery_stage_roi_test_active")
                and self.surgery_stage_roi_test_active
            ):
                self._draw_sub_roi_rect_on_canvas()

        except Exception as e:
            print(f"更新ROI顯示時出錯: {e}")

    def _draw_sub_roi_rect_on_canvas(self):
        """在Canvas上繪製紅色精細分析框"""
        if not self.surgery_stage_roi_test_active or not hasattr(self, "roi_canvas"):
            return

        # 清除舊的矩形框
        if hasattr(self, "sub_roi_rect_id") and self.sub_roi_rect_id:
            self.roi_canvas.delete(self.sub_roi_rect_id)
            self.sub_roi_rect_id = None

        try:
            # 精細區域的相對座標
            sub_roi_coords = (37, 35, 42, 55)  # x=37~41, y=35~54
            x1, y1, x2, y2 = sub_roi_coords

            # 根據當前縮放比例計算Canvas上的座標
            scale = self.zoom_level.get()
            border_size = 2  # 與_update_roi_display中的border_size保持一致

            canvas_x1 = x1 * scale + border_size
            canvas_y1 = y1 * scale + border_size
            canvas_x2 = x2 * scale + border_size
            canvas_y2 = y2 * scale + border_size

            print(
                f"繪製紅色框: 原始座標({x1},{y1},{x2},{y2}), 縮放({scale}), Canvas座標({canvas_x1},{canvas_y1},{canvas_x2},{canvas_y2})"
            )

            # 繪製紅色矩形框
            self.sub_roi_rect_id = self.roi_canvas.create_rectangle(
                canvas_x1,
                canvas_y1,
                canvas_x2,
                canvas_y2,
                outline="red",
                width=3,
                tags="sub_roi_rect",
            )
            print(f"紅色框ID: {self.sub_roi_rect_id}")

        except Exception as e:
            print(f"繪製 sub ROI 框時出錯: {e}")
            import traceback

            traceback.print_exc()

    def _calculate_display_size(self):
        """計算顯示尺寸"""
        zoom = self.zoom_level.get()
        self.roi_display_scale = zoom
        self.display_w = int(self.roi_image_original.size[0] * zoom)
        self.display_h = int(self.roi_image_original.size[1] * zoom)

    def _refresh_surgery_stage_test_window(self, full_frame_pil: Image.Image):
        """刷新手術階段ROI分析視窗的內容"""
        if (
            not self.surgery_stage_roi_test_active
            or not self.current_surgery_stage_region
        ):
            return

        try:
            # 更新視窗標題
            self.surgery_stage_roi_test_window.title(
                f"手術階段ROI分析 - {self.current_surgery_stage_region} (幀 {self.current_frame_idx})"
            )

            # 重新裁剪ROI
            coords = self.surgery_stage_roi_dict.get(self.current_surgery_stage_region)
            if not coords or len(coords) < 4:
                return
            self.roi_image_original = full_frame_pil.crop(tuple(coords))

            # 刷新顯示
            self._update_roi_display()  # 這會重繪放大圖和紅色框

        except Exception as e:
            print(f"刷新手術階段分析視窗時出錯: {e}")
            traceback.print_exc()

    def _load_video(self):
        """載入影片檔案"""
        self._stop_playback()
        filepath = filedialog.askopenfilename(
            title="選擇影片檔案",
            filetypes=[("影片檔案", "*.mp4 *.avi *.mov *.mkv"), ("所有檔案", "*.*")],
        )
        if not filepath:
            return
        self._open_video(filepath)

    def _choose_analysis_root(self):
        """選擇分析資料根目錄（例如從雲端拉回的 runs/cloud），並以它重新載入目前影片"""
        current, _ = get_analysis_root()
        folder = filedialog.askdirectory(
            title="選擇分析資料根目錄（其下為 <影片檔名>/ 資料夾；取消則不變）",
            initialdir=str(current.resolve()) if current.exists() else str(Path.cwd()),
        )
        if not folder:
            return
        set_analysis_root(Path(folder))
        self._update_analysis_dir_label()
        if getattr(self, "video_path", None):
            self._stop_playback()
            self._open_video(str(self.video_path))

    def _update_analysis_dir_label(self):
        """顯示目前影片實際使用的分析資料夾，未載入影片時顯示根目錄"""
        if not hasattr(self, "lbl_analysis_dir"):
            return
        root_dir, overridden = get_analysis_root()
        if getattr(self, "video_path", None):
            text = f"分析資料: {resolve_video_analysis_dir(self.video_path)}"
        else:
            text = f"分析資料根目錄: {root_dir}" + ("" if overridden else "（預設）")
        self.lbl_analysis_dir.config(text=text)

    def _open_video(self, filepath):
        """開啟影片並載入其分析資料"""
        self._clear_previous_video_data()

        try:
            # 初始化 video player 的 VideoCapture
            self._update_status_bar("正在建立／載入影片時間戳索引…")
            self.master.configure(cursor="watch")
            self.master.update_idletasks()
            self.video_cap = IndexedVideoCapture(filepath)
            if not self.video_cap.isOpened():
                messagebox.showerror("錯誤", "無法開啟影片檔案")
                self.video_path = None
                return

            # 取得影片資訊
            self.video_fps = self.video_cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.video_total_frames = int(
                self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            )
            self.video_duration = self.video_cap.duration
            self.original_vid_w = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.original_vid_h = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # 設定向後兼容的屬性
            self.cap_ui = self.video_cap
            self.total_frames = self.video_total_frames
            self.fps = self.video_fps

            self.video_path = Path(filepath)
            self.video_title = self.video_path.stem
            self.video_file_path = self.video_path  # 保持向後兼容
            self.lbl_video_meta.config(
                text=f"{self.original_vid_w}×{self.original_vid_h}  ·  {self.video_fps:.2f} fps"
            )

            if hasattr(self.lbl_video_path, "config"):
                self.lbl_video_path.config(text=str(self.video_path.name))
            self._update_analysis_dir_label()

            self._load_roi_config()
            self._load_surgery_stage_roi_config()  # 加載手術階段ROI配置
            self._load_existing_data()

            # 確保UI已正確更新
            if hasattr(self, "region_combobox"):
                self._update_roi_ui()
            if hasattr(self, "surgery_stage_combobox"):
                self._update_surgery_stage_roi_ui()

            # The slider and both tracks share source PTS seconds, not FPS estimates.
            if hasattr(self, "slider"):
                self.slider.config(
                    to=self.video_duration,
                    state=tk.NORMAL if self.video_duration > 0 else tk.DISABLED,
                )

            self.current_frame_idx = 0
            if self.video_total_frames > 0:
                self._show_frame(0)
            else:
                self._update_frame_readout(0, 0, animate=False)
                if hasattr(self, "lbl_video"):
                    self.lbl_video.config(image="")

            self._update_status_bar(
                f"已載入: {self.video_title} ({self.video_duration:.1f}秒, {self.video_fps:.1f} FPS)"
            )
            print(
                f"影片載入成功: {self.video_total_frames} 幀, 解析度: {self.original_vid_w}x{self.original_vid_h}"
            )

            # 載入階段分析（若存在）並渲染標籤
            self._load_stage_analysis()
            self._refresh_stage_tag_ui()

            # 預載入OCR數據以優化性能
            self._preload_ocr_data()
            if self.surgery_stage_mode:
                self._refresh_treeview()

        except Exception as e:
            messagebox.showerror("錯誤", f"載入影片失敗: {e}")
            print(f"載入影片失敗: {e}")
            traceback.print_exc()
            self.video_file_path = None
        finally:
            self.master.configure(cursor="")

    def _toggle_playback(self, event=None):
        """切換播放/暫停狀態"""
        if not self.video_cap or not self.video_cap.isOpened():
            return

        if self.video_playing:
            self._stop_playback()
        else:
            self.video_playing = True
            if hasattr(self, "btn_play"):
                self.btn_play.config(text="⏸ 暫停")

            # 初始化播放計時
            self._next_target_time = time.time()
            self._play_video_loop()

    def _stop_playback(self):
        """停止播放"""
        self.video_playing = False
        if self.video_timer_id:
            self.after_cancel(self.video_timer_id)
            self.video_timer_id = None
        if hasattr(self, "btn_play"):
            self.btn_play.config(text="▶ 播放")

    def _play_video_loop(self):
        """播放循環 - 使用順序讀取避免頻繁 seek"""
        if not self.video_playing:
            return

        try:
            # 嘗試讀取下一幀 (順序讀取，比 seek 快得多)
            ret, frame_bgr = self.video_cap.read()

            if not ret or frame_bgr is None:
                # 到達影片結尾
                self._stop_playback()
                return

            # 轉換色彩空間
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)

            # 更新當前幀索引
            self.current_frame_idx += 1

            # 計算當前時間戳
            current_timestamp = self._frame_time(self.current_frame_idx)

            # 更新 UI (但不重新讀取，避免無限循環)
            self.slider_var.set(current_timestamp)
            self._update_frame_readout(
                self.current_frame_idx, current_timestamp, animate=False
            )

            # 顯示幀 (使用已經讀取的圖像)
            self._display_frame_from_image(frame_pil)
            self._update_stage_roi_preview(frame_pil)
            if self.surgery_stage_mode:
                self._perform_cache_comparison(frame_pil)
            self._update_track_position_indicators()

            # 計算下一幀的目標時間
            target_interval = max(
                0.001, self._frame_time(self.current_frame_idx + 1) - current_timestamp
            )

            now = time.time()
            # 如果落後太多 (> 500ms)，重置目標時間
            if self._next_target_time < now - 0.5:
                self._next_target_time = now

            self._next_target_time += target_interval

            # 計算剩餘等待時間 (秒 -> 毫秒)
            wait_seconds = self._next_target_time - time.time()
            delay = max(1, int(wait_seconds * 1000))

            self.video_timer_id = self.after(delay, self._play_video_loop)

        except Exception as e:
            print(f"播放循環出錯: {e}")
            self._stop_playback()

    def _on_video_resize(self, event):
        size = (event.width, event.height)
        if size == self._video_viewport_size:
            return
        self._video_viewport_size = size
        if self._video_resize_after is not None:
            self.after_cancel(self._video_resize_after)
        self._video_resize_after = self.after(60, self._redraw_video_viewport)

    def _redraw_video_viewport(self):
        self._video_resize_after = None
        if self._last_video_frame is not None:
            # Resizing must not seek, advance playback, or change the selected frame.
            self._display_frame_from_image(self._last_video_frame, focus=False)

    def _display_frame_from_image(self, frame_pil: Image.Image, *, focus=True):
        """直接顯示已經讀取的 PIL 圖像，避免重新讀取"""
        self._last_video_frame = frame_pil
        display_w, display_h = fit_video_size(
            frame_pil.size,
            (
                max(1, self.lbl_video.winfo_width()),
                max(1, self.lbl_video.winfo_height()),
            ),
        )
        display_image = None

        # 預設模式: 顯示完整幀與ROI框
        disp_pil = frame_pil.resize((display_w, display_h), Image.Resampling.BILINEAR)

        # 繪製ROI框
        if self.original_vid_w > 0 and self.original_vid_h > 0:
            draw = ImageDraw.Draw(disp_pil)
            scale_x = display_w / frame_pil.width
            scale_y = display_h / frame_pil.height

            if self.surgery_stage_mode:
                for region_name, coords in self.surgery_stage_roi_dict.items():
                    if coords and len(coords) >= 4:
                        x1, y1, x2, y2 = coords
                        color = (
                            "blue"
                            if region_name == self.current_surgery_stage_region
                            else "green"
                        )
                        width = (
                            3 if region_name == self.current_surgery_stage_region else 2
                        )
                        draw.rectangle(
                            [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
                            outline=color,
                            width=width,
                        )
                        text_x = x1 * scale_x + 5
                        text_y = (
                            y1 * scale_y - 15 if y1 * scale_y > 15 else y1 * scale_y + 5
                        )
                        draw.text((text_x, text_y), region_name, fill=color)
            else:
                if self.roi_coords:
                    x1, y1, x2, y2 = self.roi_coords
                    draw.rectangle(
                        [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
                        outline="red",
                        width=2,
                    )
                    if self.region_name:
                        text_x = x1 * scale_x + 5
                        text_y = (
                            y1 * scale_y - 15 if y1 * scale_y > 15 else y1 * scale_y + 5
                        )
                        draw.text(
                            (text_x, text_y), f"OCR-{self.region_name}", fill="red"
                        )

        display_image = disp_pil

        if display_image:
            self.current_display_image = ImageTk.PhotoImage(display_image)
            self.lbl_video.config(image=self.current_display_image)

        # 控制提示圖示與焦點
        if hasattr(self, "control_hint_frame") and self.control_hint_frame:
            try:
                self.control_hint_frame.lift()
            except Exception:
                pass
        if focus:
            self.master.focus_set()

    def _jump_to_timestamp(self, timestamp_sec: float):
        """跳轉到指定的時間戳"""
        if not self.video_cap or not self.video_cap.isOpened():
            return

        # 限制在有效範圍內
        timestamp_sec = max(0, min(timestamp_sec, self.video_duration))

        frame_idx = self._frame_at_time(timestamp_sec)
        # Commit the slider/readout only after the target frame was decoded.
        self._show_frame(frame_idx)

    def _get_frame_at_timestamp(self, timestamp_sec: float) -> Optional[np.ndarray]:
        """根據時間戳取得對應的幀

        OpenCV VideoCapture 的關鍵控制屬性：
        - CAP_PROP_POS_FRAMES: 設定/獲取當前幀位置 (0-based)
        - CAP_PROP_POS_MSEC: 設定/獲取當前時間位置 (毫秒)
        - CAP_PROP_FRAME_COUNT: 總幀數
        - CAP_PROP_FPS: 每秒幀數
        """
        if not self.video_cap or not self.video_cap.isOpened():
            return None

        return self._get_frame_by_index(self._frame_at_time(timestamp_sec))

    def _get_frame_by_index(self, frame_idx: int) -> Optional[np.ndarray]:
        """直接根據幀索引取得 RGB 幀（不依賴硬碟快取）

        這是最簡潔的取幀方式，直接使用 OpenCV VideoCapture。
        """
        if not self.video_cap or not self.video_cap.isOpened():
            return None

        if not (0 <= frame_idx < self.video_total_frames):
            return None

        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        try:
            ret, frame = self.video_cap.read()
        except VideoIndexError as error:
            self._stop_playback()
            self._last_video_frame = None
            self.lbl_video.config(image="", text="影格定位失敗，請查看下方狀態訊息。")
            self._update_status_bar(str(error))
            return None
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    def _get_frame_pil_by_index(self, frame_idx: int) -> Optional[Image.Image]:
        """根據幀索引取得 PIL Image（不依賴硬碟快取）"""
        if not self.video_cap or not self.video_cap.isOpened():
            return None
        position = self.video_cap.get(cv2.CAP_PROP_POS_FRAMES)
        try:
            frame_rgb = self._get_frame_by_index(frame_idx)
            return Image.fromarray(frame_rgb) if frame_rgb is not None else None
        finally:
            # Auxiliary ROI previews must not move the playback decoder's cursor.
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, position)

    def _show_frame(self, frame_idx: int):
        """
        顯示指定幀，使用內建 video player。
        - 預設模式：顯示整個frame並畫ROI紅框
        - 二值化模式：只顯示ROI區域的二值化圖
        """
        if not (0 <= frame_idx < self.video_total_frames):
            print(
                f"警告：請求的幀 {frame_idx} 超出範圍 (0-{self.video_total_frames - 1})"
            )
            return

        # 從 video player 獲取幀
        frame_rgb = self._get_frame_by_index(frame_idx)
        if frame_rgb is None:
            print(f"錯誤：無法為幀 {frame_idx} 獲取圖像。")
            self._last_video_frame = None
            self.lbl_video.config(image="")  # Clear rather than retain a stale image.
            return

        frame_pil = Image.fromarray(frame_rgb)

        # 計算對應的時間戳
        timestamp_sec = self._frame_time(frame_idx)

        # --- 更新 Slider/Label 顯示 (提前更新，確保UI同步) ---
        self.slider_var.set(timestamp_sec)
        self._update_frame_readout(
            frame_idx, timestamp_sec, animate=not self.video_playing
        )
        self.current_frame_idx = frame_idx
        self.goto_var.set(frame_idx)

        # --- 如果手術階段分析視窗已開啟，則更新它 ---
        if self.surgery_stage_roi_test_active and self.surgery_stage_roi_test_window:
            self._refresh_surgery_stage_test_window(frame_pil)

        # --- 手術階段模式下進行快取比對 ---
        if self.surgery_stage_mode and self.current_surgery_stage_region:
            self._perform_cache_comparison(frame_pil)

        self._display_frame_from_image(frame_pil)

        self._update_stage_roi_preview(frame_pil)

        # 更新多軌道時間軸上的位置指示器
        self._update_track_position_indicators()

        # 智能同步表格選擇（避免arrow key導航時的干擾）
        self._auto_sync_treeview(frame_idx)

    def _auto_sync_treeview(self, frame_idx: int):
        """智能自動同步表格選擇"""
        # 如果是arrow key導航，跳過同步
        if self._is_arrow_key_navigation:
            self._is_arrow_key_navigation = False  # 重置標記
            return

        # 如果用戶手動點擊了表格，跳過同步並重置標誌
        if self._user_clicked_treeview:
            self._user_clicked_treeview = False
            return

        # 只在手術階段模式下自動同步
        if not self.surgery_stage_mode:
            return

        # 避免在同步進行中觸發
        if self._sync_in_progress:
            return

        # 執行同步
        self._sync_treeview_selection_to_frame(frame_idx)

    def _update_stage_roi_preview(self, full_frame_pil: Image.Image):
        """更新右側 Prev/Current ROI 對比視圖。

        - 手術階段模式：使用當前選中的手術階段 ROI
        - OCR 模式：使用當前 OCR ROI (self.roi_coords)
        """
        if (
            not self.surgery_stage_roi_dict
            or "PEDAL" not in self.surgery_stage_roi_dict
        ):
            # 允許在 OCR 模式下仍然顯示對比
            pass

        try:
            # 決定當前要處理的區域和座標
            if self.surgery_stage_mode:
                region_name = self.current_surgery_stage_region or "PEDAL"
                if region_name not in self.surgery_stage_roi_dict:
                    return
                coords = self.surgery_stage_roi_dict[region_name]
            else:
                if not self.roi_coords:
                    return
                region_name = "OCR"
                coords = self.roi_coords

            x1, y1, x2, y2 = coords

            # 裁剪當前幀 ROI
            curr_roi = full_frame_pil.crop((x1, y1, x2, y2))

            # 獲取上一幀 ROI（直接用 OpenCV 從影片讀取，不依賴硬碟快取）
            prev_roi = None
            if self.current_frame_idx > 0:
                prev_frame_pil = self._get_frame_pil_by_index(
                    self.current_frame_idx - 1
                )
                if prev_frame_pil is not None:
                    prev_roi = prev_frame_pil.crop((x1, y1, x2, y2))

            # 計算 Diff
            diff_value = 0.0
            if prev_roi is not None:
                if self.surgery_stage_mode and region_name == "PEDAL":
                    result = self._calculate_pedal_roi_diff(prev_roi, curr_roi)
                    if result is not None:
                        diff_value, _ = result
                else:
                    diff_value = self._calculate_general_roi_diff(prev_roi, curr_roi)

            # 更新 diff 標籤
            if hasattr(self, "roi_diff_label") and self.roi_diff_label:
                if prev_roi is not None:
                    if self.surgery_stage_mode and region_name == "PEDAL":
                        self.roi_diff_label.config(
                            text=f"{region_name} Diff: {diff_value:.2f}"
                        )
                    else:
                        self.roi_diff_label.config(
                            text=f"{region_name} Diff: {diff_value:.4f} ({diff_value * 100:.2f}%)"
                        )
                else:
                    self.roi_diff_label.config(text=f"{region_name} (首幀)")

            # 更新上一幀 ROI 預覽
            if (
                prev_roi is not None
                and hasattr(self, "stage_roi_preview_label")
                and self.stage_roi_preview_label
            ):
                try:
                    prev_resized = resize_keep_aspect(
                        prev_roi,
                        max_size=self._preview_size(self.stage_roi_preview_label),
                    )
                    if prev_resized.mode != "RGB":
                        prev_resized = prev_resized.convert("RGB")
                    prev_photo = ImageTk.PhotoImage(prev_resized)
                    self.stage_roi_preview_label.config(image=prev_photo)
                    self.stage_roi_preview_label.image = prev_photo
                except Exception as e:
                    print(f"更新上一幀 ROI 預覽時出錯: {e}")
            elif self.stage_roi_preview_label:
                self.stage_roi_preview_label.config(image="")
                self.stage_roi_preview_label.image = None

            # 更新當前幀 ROI 預覽
            if (
                hasattr(self, "current_roi_preview_label")
                and self.current_roi_preview_label
            ):
                try:
                    curr_resized = resize_keep_aspect(
                        curr_roi,
                        max_size=self._preview_size(self.current_roi_preview_label),
                    )
                    if curr_resized.mode != "RGB":
                        curr_resized = curr_resized.convert("RGB")
                    curr_photo = ImageTk.PhotoImage(curr_resized)
                    self.current_roi_preview_label.config(image=curr_photo)
                    self.current_roi_preview_label.image = curr_photo
                except Exception as e:
                    print(f"更新當前幀 ROI 預覽時出錯: {e}")

            # 保存當前圖像作為下一次比較基準（僅手術階段模式）
            if self.surgery_stage_mode:
                self.previous_stage_roi_images[region_name] = curr_roi.copy()

        except Exception as e:
            print(f"更新 ROI 預覽時出錯: {e}")
            traceback.print_exc()

    @staticmethod
    def _preview_size(label):
        """Largest image that fits the preview slot without being cut off."""
        return max(40, label.winfo_width() - 4), max(20, label.winfo_height() - 4)

    def _calculate_general_roi_diff(
        self, prev_img: Image.Image, curr_img: Image.Image
    ) -> float:
        """計算兩張ROI圖像的二值化像素差異比例（委派至 utils.cv_processing）。"""
        try:
            prev_bin = self._apply_core_binarization(prev_img)
            curr_bin = self._apply_core_binarization(curr_img)
            if prev_bin is None or curr_bin is None:
                return 0.0
            prev_arr = (
                prev_bin if isinstance(prev_bin, np.ndarray) else np.array(prev_bin)
            )
            curr_arr = (
                curr_bin if isinstance(curr_bin, np.ndarray) else np.array(curr_bin)
            )
            return calculate_average_binary_diff(prev_arr, curr_arr)
        except Exception as e:
            print(f"計算通用ROI diff時發生錯誤: {e}")
            return 0.0

    def _apply_core_binarization(self, image: Image.Image) -> Optional[np.ndarray]:
        """應用與cv_processing.py完全一致的二值化處理"""
        try:
            binary = binarize_pil(image)
            return binary

        except Exception as e:
            print(f"binarize_pil二值化處理失敗: {e}")
            return None

    def _calculate_pedal_roi_diff(
        self, prev_img: Image.Image, curr_img: Image.Image
    ) -> tuple[float, np.ndarray | None]:
        """計算兩張 PEDAL ROI 圖像在指定精細區域內的平均RGB顏色差異"""
        return calculate_roi_diff(prev_img, curr_img, [20, 13, 26, 19])

    def _step_frame(self, delta: int):
        """切換到相對當前幀的指定偏移幀 - 單純的幀切換"""
        if self.video_total_frames == 0:
            print("無影片載入，無法切換幀")
            return

        old_idx = self.current_frame_idx
        new_idx = max(
            0, min(self.video_total_frames - 1, self.current_frame_idx + delta)
        )

        # 添加調試信息
        print(f"單純幀切換: {old_idx} -> {new_idx} (delta: {delta})")

        if new_idx != old_idx:
            self._show_frame(new_idx)
            print(f"已切換到幀 {new_idx}")
        else:
            if delta > 0 and new_idx == self.video_total_frames - 1:
                print("已到達最後一幀")
            elif delta < 0 and new_idx == 0:
                print("已到達第一幀")

    def _on_slider_move(self, value):
        """
        Scale 拖曳期間只顯示目標預覽，已提交的幀號/時間仍對應畫面。
        `value` 由 Tk 傳入，字串或浮點皆有可能。
        """
        try:
            target = float(value)
        except (ValueError, TypeError):
            return
        if self.video_duration > 0:
            frame_idx = self._frame_at_time(target)
            self._update_status_bar(
                f"定位預覽 {format_timecode(target)}（幀 {frame_idx:,}）；放開滑桿跳轉。"
            )

    def _on_slider_release(self, event=None):
        """
        使用者放開滑鼠按鍵 (或完成鍵盤調整) 後呼叫。
        此時才真正載入並顯示指定時間戳的幀。
        """
        self._stop_playback()
        if self.video_duration == 0:
            return
        frame_idx = self._frame_at_time(self.slider_var.get())
        self._show_frame(frame_idx)
        if self.current_frame_idx == frame_idx and self._last_video_frame is not None:
            self._update_status_bar(
                f"已定位 {format_timecode(self._frame_time(frame_idx))}（幀 {frame_idx:,}）"
            )
        # slider 更新後，標籤不需要重繪，位置與時間軸一致

    def _configure_treeview_columns(self, mode: str, region: str = None):
        """動態配置TreeView的欄位"""
        try:
            if mode == "ocr":
                # OCR模式：只需要幀號和標註內容
                columns = ("frame", "content")
                self.tree.config(columns=columns)
                self.tree.heading("frame", text="時間(幀號)")
                self.tree.heading("content", text="標註內容")
                self.tree.column("frame", width=frame_width + 30, anchor="center")
                self.tree.column("content", width=content_width, anchor="center")
                # 動態調整 annotation_frame 寬度
                self._set_annotation_frame_width(320)

            elif mode == "surgery_stage":
                if region == "STAGE":
                    # STAGE區域：變化幀、事件描述、階段結束幀、IOP設定值、Asp設定值、Vac設定值
                    columns = ("frame", "content", "end_frame", "iop", "asp", "vac")
                    self.tree.config(columns=columns)
                    self.tree.heading("frame", text="變化時間(幀)")
                    self.tree.heading("content", text="事件描述")
                    self.tree.heading("end_frame", text="結束時間(幀)")
                    self.tree.heading("iop", text="IOP設定值")
                    self.tree.heading("asp", text="Asp設定值")
                    self.tree.heading("vac", text="Vac設定值")
                    self.tree.column("frame", width=frame_width + 30, anchor="center")
                    self.tree.column("content", width=content_width, anchor="center")
                    self.tree.column(
                        "end_frame", width=end_frame_width + 30, anchor="center"
                    )
                    self.tree.column("iop", width=iop_width, anchor="center")
                    self.tree.column("asp", width=asp_width, anchor="center")
                    self.tree.column("vac", width=vac_width, anchor="center")
                    # 動態調整 annotation_frame 寬度
                    self._set_annotation_frame_width(700)
                else:
                    # PEDAL或其他區域：起始幀、模式類型、結束幀
                    columns = ("frame", "content", "end_frame")
                    self.tree.config(columns=columns)
                    self.tree.heading("frame", text="起始時間(幀)")
                    self.tree.heading("content", text="模式類型")
                    self.tree.heading("end_frame", text="結束時間(幀)")
                    self.tree.column("frame", width=frame_width + 30, anchor="center")
                    self.tree.column("content", width=content_width, anchor="center")
                    self.tree.column(
                        "end_frame", width=end_frame_width + 30, anchor="center"
                    )
                    # 動態調整 annotation_frame 寬度
                    self._set_annotation_frame_width(400)

        except Exception as e:
            print(f"配置TreeView欄位時出錯: {e}")

    def _set_annotation_frame_width(self, width: int):
        """動態調整 annotation_frame 的寬度"""
        try:
            if hasattr(self, "annotation_frame") and self.annotation_frame:
                self.annotation_frame.config(width=width)
                # The ROI comparison above stays exactly as wide as the list.
                self.roi_compare_frame.config(width=width)
                # 強制更新佈局
                self.annotation_frame.update_idletasks()
        except Exception as e:
            print(f"調整 annotation_frame 寬度時出錯: {e}")

    def _refresh_treeview(self):
        """根據當前模式重新載入表格內容"""
        # 清空現有表格
        for item in self.tree.get_children():
            self.tree.delete(item)

        if self.surgery_stage_mode:
            # 手術階段分析模式
            current_region = getattr(self, "current_surgery_stage_region", None)
            self._configure_treeview_columns("surgery_stage", current_region)
            self._load_stage_analysis_to_treeview()
        else:
            # OCR標註模式
            self._configure_treeview_columns("ocr")
            self._load_ocr_annotations_to_treeview()
        self._update_event_summary()

    def _update_event_summary(self):
        items = self.tree.get_children()
        self.lbl_event_count.config(text=f"{len(items):,} 筆")
        for index, item in enumerate(items):
            tags = [
                tag for tag in self.tree.item(item, "tags") if tag != "review_alternate"
            ]
            if index % 2:
                tags.append("review_alternate")
            self.tree.item(item, tags=tags)
        if items:
            self.empty_events_label.place_forget()
        else:
            self.empty_events_label.config(
                text="此區域尚無分析事件"
                if self.video_path
                else "載入影片後顯示分析事件"
            )
            self.empty_events_label.place(relx=0.5, rely=0.45, anchor="center")

    def _load_ocr_annotations_to_treeview(self):
        """載入OCR標註到表格"""
        if not (self.video_file_path and self.region_name):
            return

        # 載入標註檔案
        self._load_change_frames(self.region_name)

        # 如果變化幀為空但標註存在，從標註推導變化幀
        if not any(self.change_cache.values()) and self.annotations:
            print("變化幀檔案為空，從標註檔案推導變化幀...")
            for frame_idx in self.annotations.keys():
                self.change_cache[frame_idx] = True

        # 根據 change_cache 建立表格項目
        change_frames = [
            idx for idx, has_change in self.change_cache.items() if has_change
        ]

        for frame_idx in change_frames:
            # 取得標註內容
            ocr_value = self.annotations.get(frame_idx, "")

            item_id_str = f"F{frame_idx}"
            time_display = self._format_frame_display(frame_idx)
            self.tree.insert(
                "", "end", iid=item_id_str, values=(time_display, ocr_value)
            )

    def _get_stage_setting_changes(
        self, region_name: str, start_frame: int, end_frame: int
    ) -> list:
        """
        取得階段範圍內所有設定值變化的frame ID列表

        Args:
            region_name: 區域名稱 (region1, region2, region3)
            start_frame: 階段開始幀
            end_frame: 階段結束幀

        Returns:
            list: 包含設定值變化資訊的列表
            [{"frame": frame_id, "text": ocr_text, "confidence": conf}, ...]
        """
        if region_name not in self.ocr_data_cache:
            return []

        ocr_data = self.ocr_data_cache[region_name]
        if str(getattr(self, "analysis_machine_id", None)) == "3":
            return scene_stage_changes(ocr_data, start_frame, end_frame)
        setting_changes = []

        for record in ocr_data:
            record_type = record.get("type", "")
            ocr_text = record.get("ocr_text", "")
            is_setting = record.get("setting", False)
            confidence = record.get("confidence", 0.0)

            # 只處理設定值
            if record_type == "multi_digit_group":
                # multi_digit_group 總是設定值
                matched_frames = record.get("matched_frames", [])
                for frame in matched_frames:
                    if start_frame <= frame <= end_frame:
                        setting_changes.append(
                            {
                                "frame": frame,
                                "text": ocr_text,
                                "confidence": confidence,
                                "type": "multi_digit",
                            }
                        )

            elif record_type == "single_digit" and is_setting:
                # 只有標記為設定值的single_digit
                frame = record.get("frame")
                if frame and start_frame <= frame <= end_frame:
                    setting_changes.append(
                        {
                            "frame": frame,
                            "text": ocr_text,
                            "confidence": confidence,
                            "type": "single_digit",
                        }
                    )

        # 按frame排序並去重
        setting_changes.sort(key=lambda x: x["frame"])

        # 去除連續相同數值的重複項（保留第一次變化）
        filtered_changes = []
        last_text = None

        for change in setting_changes:
            if change["text"] != last_text:
                filtered_changes.append(change)
                last_text = change["text"]

        return filtered_changes

    def _insert_stage_setting_rows(
        self,
        stage_start: int,
        stage_end: int,
        stage_name: str,
        iop_changes: list,
        asp_changes: list,
        vac_changes: list,
    ):
        """
        為階段內的設定值變化創建詳細的表格行項

        Args:
            stage_start: 階段開始幀
            stage_end: 階段結束幀
            stage_name: 階段名稱
            iop_changes: IOP設定值變化列表
            asp_changes: Asp設定值變化列表
            vac_changes: Vac設定值變化列表
        """
        # 收集所有設定值變化點，按frame排序
        all_changes = []

        # 添加階段開始點
        all_changes.append(
            {
                "frame": stage_start,
                "type": "stage_start",
                "stage_name": stage_name,
                "iop_value": "",
                "asp_value": "",
                "vac_value": "",
            }
        )

        # 為每個設定值變化創建變化點記錄
        for change in iop_changes:
            change_record = {
                "frame": change["frame"],
                "type": "setting_change",
                "stage_name": f"{stage_name} - IOP變化",
                "iop_value": f"{change['text']}",
                "asp_value": "",
                "vac_value": "",
            }
            all_changes.append(change_record)

        for change in asp_changes:
            change_record = {
                "frame": change["frame"],
                "type": "setting_change",
                "stage_name": f"{stage_name} - Asp變化",
                "iop_value": "",
                "asp_value": f"{change['text']}",
                "vac_value": "",
            }
            all_changes.append(change_record)

        for change in vac_changes:
            change_record = {
                "frame": change["frame"],
                "type": "setting_change",
                "stage_name": f"{stage_name} - Vac變化",
                "iop_value": "",
                "asp_value": "",
                "vac_value": f"{change['text']}",
            }
            all_changes.append(change_record)

        # 按frame排序並去重（同一frame可能有多個區域變化）
        all_changes.sort(key=lambda x: x["frame"])

        # 合併同一frame的多個變化
        merged_changes = []
        current_frame = None
        current_record = None

        for change in all_changes:
            if change["frame"] != current_frame:
                # 新的frame，保存前一個記錄並開始新記錄
                if current_record:
                    merged_changes.append(current_record)

                current_frame = change["frame"]
                current_record = {
                    "frame": change["frame"],
                    "type": change["type"],
                    "stage_name": change["stage_name"],
                    "iop_value": change["iop_value"],
                    "asp_value": change["asp_value"],
                    "vac_value": change["vac_value"],
                }
            else:
                # 同一frame，合併變化
                if change["iop_value"]:
                    current_record["iop_value"] = change["iop_value"]
                if change["asp_value"]:
                    current_record["asp_value"] = change["asp_value"]
                if change["vac_value"]:
                    current_record["vac_value"] = change["vac_value"]

                # 更新stage_name以反映多重變化
                if (
                    current_record["type"] == "setting_change"
                    and change["type"] == "setting_change"
                ):
                    current_record["stage_name"] = f"{stage_name} - 多項變化"

        # 添加最後一個記錄
        if current_record:
            merged_changes.append(current_record)

        # 插入到TreeView中
        for i, change in enumerate(merged_changes):
            item_id = f"S{change['frame']}_{i}"

            # 設定顯示內容
            if change["type"] == "stage_start":
                display_content = f"📍 {change['stage_name']} 開始"
            else:
                display_content = change["stage_name"]

            # 插入行項
            time_display = self._format_frame_display(change["frame"])
            end_time_display = self._format_frame_display(stage_end)
            self.tree.insert(
                "",
                "end",
                iid=item_id,
                values=(
                    time_display,
                    display_content,
                    end_time_display,
                    change["iop_value"],
                    change["asp_value"],
                    change["vac_value"],
                ),
            )

            print(f"    添加設定值變化行: Frame {change['frame']} - {display_content}")

    def _is_stage_start_frame(self, target_frame: int, pedal_segments: list) -> bool:
        """判斷指定frame是否為STAGE開始（PEDAL為pattern 1）"""
        try:
            # 查找包含target_frame的PEDAL段落
            for segment in pedal_segments:
                start_frame = segment.get("start_frame", 0)
                end_frame = segment.get("end_frame", start_frame)
                pattern = segment.get("pattern")

                # 如果target_frame在這個PEDAL段落範圍內，且pattern為1
                if start_frame <= target_frame <= end_frame and pattern == 1:
                    # 進一步檢查：target_frame應該正好是這個pattern 1段落的開始
                    # 或者是在pattern 1段落內的STAGE開始點
                    return True

            return False

        except Exception as e:
            print(f"判斷STAGE開始frame時出錯: {e}")
            return False

    def _preload_ocr_data(self):
        """Preload numeric records for every field in the selected machine layout."""
        self.ocr_cache.clear()
        self.ocr_data_cache.clear()
        try:
            if not self.video_file_path:
                return

            print("開始預載入OCR數據...")
            regions_to_load = list(self.roi_dict)

            # 使用統一的路徑解析邏輯
            analysis_dir = resolve_video_analysis_dir(self.video_file_path)

            for region_name in regions_to_load:
                ocr_path = analysis_dir / f"{region_name}_ocr_testing.jsonl"
                if not ocr_path.exists():
                    print(f"OCR檔案不存在，跳過: {ocr_path}")
                    continue

                # 讀取OCR數據並建立兩種cache
                frame_to_ocr = {}  # 用於快速frame查找
                ocr_records = []  # 用於階段分析，保留完整記錄

                with open(ocr_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict):
                                ocr_text = obj.get("ocr_text", obj.get("text", ""))

                                # 添加到完整記錄列表
                                ocr_records.append(obj)

                                # 處理單個frame的OCR映射
                                if "frame" in obj:
                                    frame_idx = int(obj["frame"])
                                    frame_to_ocr[frame_idx] = ocr_text

                                # 處理multi_digit_group的matched_frames映射
                                if (
                                    obj.get("type") == "multi_digit_group"
                                    and "matched_frames" in obj
                                ):
                                    for matched_frame in obj["matched_frames"]:
                                        frame_to_ocr[matched_frame] = ocr_text
                        except json.JSONDecodeError:
                            continue

                # 填充兩個cache
                self.ocr_cache[region_name] = frame_to_ocr
                self.ocr_data_cache[region_name] = ocr_records
                print(
                    f"已載入 {region_name} 的 {len(frame_to_ocr)} 筆OCR映射和 {len(ocr_records)} 筆完整記錄"
                )

            print("OCR數據預載入完成")

        except Exception as e:
            print(f"預載入OCR數據時出錯: {e}")

    def _load_stage_analysis_to_treeview(self):
        """載入手術階段分析結果到表格"""
        if not hasattr(self, "stage_analysis") or not self.stage_analysis:
            print("沒有手術階段分析數據")
            return

        # 確保OCR數據已載入
        if not hasattr(self, "ocr_data_cache") or not self.ocr_data_cache:
            print("OCR數據未載入，開始載入...")
            self._preload_ocr_data()

        # 檢查數據結構
        regions_data = self.stage_analysis.get("regions", {})
        if not regions_data:
            print("stage_analysis中沒有regions數據")
            return

        current_region = getattr(self, "current_surgery_stage_region", None)
        if not current_region:
            print("沒有選擇當前手術階段區域")
            return

        if current_region not in regions_data:
            print(f"當前手術階段區域 '{current_region}' 沒有分析數據")
            print(f"可用區域: {list(regions_data.keys())}")
            return

        segments = region_segments(self.stage_analysis, current_region)
        print(f"載入 {current_region} 區域的 {len(segments)} 個段落")

        if not segments:
            print(f"警告：{current_region} 區域沒有段落數據")
            return

        # 取得PEDAL區域的數據，用於識別STAGE開始
        pedal_segments = region_segments(self.stage_analysis, "PEDAL")

        for i, segment in enumerate(segments):
            start_frame = segment.get("start_frame", 0)
            end_frame = segment.get("end_frame", start_frame)
            pattern = segment.get("pattern", f"未知模式_{i}")

            # 格式化內容顯示
            if isinstance(pattern, int):
                content = self.pattern_name_map.get(current_region, {}).get(
                    str(pattern), f"模式 {pattern}"
                )
            else:
                content = str(pattern)

            # 初始化OCR值

            # 只有在當前選擇的是STAGE區域時，才讀取OCR數據
            if current_region == "STAGE":
                # 檢查該frame是否為STAGE開始（PEDAL為pattern 1）
                is_stage_start = self._is_stage_start_frame(start_frame, pedal_segments)

                if is_stage_start:
                    print(f"識別到STAGE開始frame: {start_frame}（PEDAL為pattern 1）")

                    # 讀取整個階段範圍內region1~3的設定值變化
                    iop_region, asp_region, vac_region = numeric_summary_regions(
                        self.analysis_machine_id
                    )
                    iop_changes = self._get_stage_setting_changes(
                        iop_region, start_frame, end_frame
                    )
                    asp_changes = self._get_stage_setting_changes(
                        asp_region, start_frame, end_frame
                    )
                    vac_changes = self._get_stage_setting_changes(
                        vac_region, start_frame, end_frame
                    )

                    print(f"  IOP設定值變化: {len(iop_changes)} 次")
                    print(f"  Asp設定值變化: {len(asp_changes)} 次")
                    print(f"  Vac設定值變化: {len(vac_changes)} 次")

                    # 為這個階段創建設定值變化的詳細行項
                    self._insert_stage_setting_rows(
                        start_frame,
                        end_frame,
                        content,
                        iop_changes,
                        asp_changes,
                        vac_changes,
                    )
                    continue  # 跳過原本的單行插入邏輯

            item_id_str = f"S{start_frame}"
            # 根據當前區域決定插入的欄位數量
            time_display = self._format_frame_display(start_frame)
            end_time_display = self._format_frame_display(end_frame)
            if current_region == "STAGE":
                # STAGE區域：6個欄位（包含OCR數據）
                self.tree.insert(
                    "",
                    "end",
                    iid=item_id_str,
                    values=(time_display, content, end_time_display, "", "", ""),
                )
            else:
                # PEDAL或其他區域：3個欄位
                self.tree.insert(
                    "",
                    "end",
                    iid=item_id_str,
                    values=(time_display, content, end_time_display),
                )

            print(f"  添加段落 {i + 1}: 幀 {start_frame}-{end_frame}, 模式 {pattern}")

        print(f"表格載入完成，共添加 {len(segments)} 個項目")

    def _clear_programmatic_tree_selection(self, event=None):
        self._tree_selection_generation += 1
        self._programmatic_tree_selection = None

    def _finish_tree_selection(self, event):
        if event.time == self._tree_selection_generation:
            self._programmatic_tree_selection = None

    def _select_tree_item_without_seeking(self, item):
        if self.tree.selection() == (item,):
            return
        self._tree_selection_generation += 1
        self._programmatic_tree_selection = (item,)
        self.tree.selection_set(item)
        self.tree.focus(item)
        # TreeviewSelect is queued, so rebinding or an immediate bool reset is too
        # early. A tail event retires only this generation after its selection event.
        self.tree.event_generate(
            "<<ReviewSelectionSettled>>",
            when="tail",
            time=self._tree_selection_generation,
        )

    def _sync_treeview_selection_to_frame(self, target_frame: int, force: bool = False):
        """將表格選擇同步到指定幀"""
        if self._sync_in_progress and not force:
            return

        self._sync_in_progress = True
        try:
            print(f"同步表格選擇到幀 {target_frame}, force={force}")

            best_item = None
            best_diff = float("inf")

            # 遍歷表格項目找到最接近的幀
            for item in self.tree.get_children():
                values = self.tree.item(item, "values")
                if not values:
                    continue

                try:
                    # 解析時間顯示格式
                    item_frame = self._parse_frame_from_display(str(values[0]))
                    diff = abs(item_frame - target_frame)

                    if self.surgery_stage_mode:
                        # 手術階段模式：檢查目標幀是否在段落範圍內
                        end_frame = (
                            self._parse_frame_from_display(str(values[2]))
                            if len(values) > 2 and values[2]
                            else item_frame
                        )
                        if item_frame <= target_frame <= end_frame and diff < best_diff:
                            best_item = item
                            best_diff = diff
                    else:
                        # OCR模式：找最接近的幀
                        if diff < best_diff:
                            best_item = item
                            best_diff = diff

                except (ValueError, IndexError):
                    continue

            if best_item:
                self._select_tree_item_without_seeking(best_item)
                self._reveal_treeview_item(best_item)
                print(f"同步完成：選中項目 {best_item}")
            else:
                print("沒有找到匹配的表格項目")

        finally:
            self._sync_in_progress = False

    def _reveal_treeview_item(self, item_id: str):
        """Scroll the event list only when the row is outside the visible window,
        and only as far as needed, so stepping through rows never makes it jump."""
        if not self.tree.exists(item_id):
            return
        self.tree.see(item_id)
        # see() accepts a row cut off at the bottom edge; finish the scroll so the
        # selected row is always fully readable.
        self.tree.update_idletasks()
        for _ in range(2):
            box = self.tree.bbox(item_id)
            if not box or box[1] + box[3] <= self.tree.winfo_height():
                break
            self.tree.yview_scroll(1, "units")

    def _on_goto_frame(self, event=None):
        self._stop_playback()
        try:
            idx = int(self.goto_entry.get().strip())
        except (ValueError, TypeError, TclError):
            self.goto_entry.state(["invalid"])
            self._update_status_bar("請輸入有效的整數幀號。")
            return "break"
        if not 0 <= idx < self.video_total_frames:
            self.goto_entry.state(["invalid"])
            self._update_status_bar(
                f"可跳轉的幀號範圍：0–{max(0, self.video_total_frames - 1):,}"
            )
            return "break"
        self.goto_entry.state(["!invalid"])
        self._show_frame(idx)
        return "break"

    def _update_status_bar(self, message: str):
        """更新狀態列訊息"""
        if hasattr(self, "status_var"):
            self.status_var.set(message)
        print(f"狀態: {message}")

    def _clear_previous_video_data(self):
        """清除所有與當前影片相關的數據和UI狀態"""
        self._clear_programmatic_tree_selection()
        self._reference_checker = None
        for label in (self.stage_roi_preview_label, self.current_roi_preview_label):
            label.config(image="")
            label.image = None
        self.roi_diff_label.config(text="Diff: —")
        self.goto_entry.state(["!invalid"])
        self._last_video_frame = None
        self._stop_playback()
        self.lbl_video.config(
            image="", text="手術影像工作區\n\n載入影片，檢視 OCR 數值與手術階段"
        )
        self.playback_active = False
        self.video_playing = False  # 新增 video player 狀態清理
        if hasattr(self, "after_id") and self.after_id:
            self.master.after_cancel(self.after_id)
            self.after_id = None
        if self.video_timer_id:  # 新增 video player timer 清理
            self.after_cancel(self.video_timer_id)
            self.video_timer_id = None

        self.current_frame_idx = 0
        self.annotations.clear()
        self.change_cache.clear()
        self.ocr_cache.clear()  # 清除OCR緩存

        self.last_known_change_pos = -1
        self.last_search_direction = "next"
        self.last_loaded_roi_frame = -1
        self.last_loaded_roi_image = None
        self.frame_cache_dir = None

        if hasattr(self, "tree"):
            for item in self.tree.get_children():
                self.tree.delete(item)

        # Video player 相關狀態清理
        if self.video_cap and self.video_cap.isOpened():
            self.video_cap.release()
        self.video_cap = None
        self.video_path = None
        self.lbl_video_meta.config(text="等比例檢視  /  ROI 疊圖")
        self.video_fps = 30.0
        self.video_total_frames = 0
        self.video_duration = 0.0
        self._readout_frame = None
        self._readout_feedback.stop()
        self.lbl_frame_num.config(text="FRAME  —")
        self.lbl_timecode.config(text="00:00:00.00 / 00:00:00.00")

        # 保持向後兼容的屬性
        self.video_file_path = None
        self.video_title = ""
        self.total_frames = 0
        self.roi_coords = None
        self.region_name = ""
        self.unsaved_changes = False

        # 清除階段標籤
        self.stage_analysis = None
        self.stage_tag_meta.clear()
        if self.stage_tag_canvas:
            try:
                self.stage_tag_canvas.delete("all")
            except Exception:
                pass

        if self.cap_ui and self.cap_ui.isOpened():
            self.cap_ui.release()
        self.cap_ui = None

        if hasattr(self, "status_var"):
            self.status_var.set("就緒")
        if hasattr(self, "slider"):
            self.slider.set(0)
            self.slider.config(to=0)
        if hasattr(self, "frame_label"):
            self.frame_label.config(text="幀: 0 / 0")
        if hasattr(self, "time_label"):
            self.time_label.config(text="00:00.000 / 00:00.000")

        # 清除畫布
        if hasattr(self, "canvas"):
            self.canvas.delete("all")
        self._update_event_summary()

    # 新增處理 TreeView 選擇事件的方法
    def _on_treeview_select(self, event=None):
        """當用戶點擊 TreeView 中的項目時，跳轉到對應的幀"""
        selected_items = self.tree.selection()
        if not selected_items:
            return
        if selected_items == self._programmatic_tree_selection:
            return
        self._clear_programmatic_tree_selection()
        selected_id = selected_items[0]

        try:
            # 從顯示文字中解析幀號
            frame_display = self.tree.set(selected_id, "frame")
            frame_idx = self._parse_frame_from_display(frame_display)

            # 如果當前已經在該幀，則不需要重新載入
            if frame_idx == self.current_frame_idx:
                return

            # 設置標誌，表示用戶手動點擊了表格
            self._user_clicked_treeview = True

            # 跳轉到該幀
            self._show_frame(frame_idx)

            # 更新狀態欄
            content = self.tree.set(selected_id, "content")
            self._update_status_bar(f"已跳轉到幀 {frame_idx}: {content}")
            print(f"TreeView點擊跳轉到幀 {frame_idx}")

        except (ValueError, KeyError, TclError) as e:
            print(f"跳轉到所選幀時出錯: {e}")

    def _on_edit_annotation(self, event=None):
        """打開編輯當前選中項目的標註內容的對話框，並將其定位在適當位置"""
        try:
            # 獲取選中的項目
            selected_items = self.tree.selection()
            if not selected_items:
                print("沒有選中任何項目，無法編輯")
                messagebox.showinfo("提示", "請先選擇要編輯的項目")
                return

            selected_id = selected_items[0]

            # 獲取當前項目的值
            try:
                frame_display = self.tree.item(selected_id)["values"][0]
                frame_idx = self._parse_frame_from_display(str(frame_display))
                current_response = self.tree.item(selected_id)["values"][1]
                if not current_response:
                    current_response = ""  # 確保是字串，避免 None 值
                print(f"正在編輯幀 {frame_idx} 的標註，當前內容：{current_response}")
            except (IndexError, ValueError) as e:
                print(f"獲取項目值時出錯: {e}")
                current_response = ""
                try:
                    frame_display = self.tree.set(selected_id, "frame")
                    frame_idx = self._parse_frame_from_display(frame_display)
                    current_response = self.tree.set(selected_id, "content") or ""
                    print(
                        f"透過 set 方法獲取值：幀 {frame_idx}, 內容: {current_response}"
                    )
                except Exception as e2:
                    print(f"透過 set 方法獲取值也失敗: {e2}")
                    messagebox.showerror("錯誤", f"無法獲取所選項目的內容: {e2}")
                    return

            # 創建編輯對話框
            edit_dialog = tk.Toplevel(self)
            edit_dialog.title(f"編輯幀 {frame_idx} 的標註")
            edit_dialog.geometry("440x210")
            edit_dialog.minsize(420, 190)
            edit_dialog.resizable(True, True)

            # 確保對話框在主窗口之上
            edit_dialog.transient(self.master)
            edit_dialog.grab_set()

            # 添加文本輸入框
            lbl = tk.Label(edit_dialog, text=f"幀 {frame_idx} 的標註內容:")
            lbl.pack(pady=(10, 5), padx=10, anchor="w")

            # 使用 Entry 而不是 Text（因為我們主要處理單行數字）
            txt_var = tk.StringVar(value=current_response)
            txt_edit = ttk.Entry(
                edit_dialog, textvariable=txt_var, width=20, font=("Consolas", 14)
            )
            txt_edit.pack(fill=tk.X, expand=True, padx=10, pady=5)

            # 添加按鈕框架
            btn_frame = tk.Frame(edit_dialog)
            btn_frame.pack(fill=tk.X, padx=10, pady=10)

            # 定義保存函數
            def save_edit():
                try:
                    new_text = txt_var.get().strip()
                    print(f"保存編輯，新內容: {new_text}")

                    # 更新 TreeView
                    try:
                        self.tree.set(selected_id, "content", new_text)
                        print("成功更新 TreeView 項目")
                    except Exception as e:
                        print(f"更新 TreeView 項目失敗: {e}")
                        # 備選方法
                        try:
                            self.tree.set(selected_id, "content", new_text)
                            print("通過 set 方法更新 TreeView 成功")
                        except Exception as e2:
                            print(f"通過 set 方法更新 TreeView 也失敗: {e2}")
                            raise

                    # 同時更新記憶體中的標註
                    self.annotations[frame_idx] = new_text
                    print("已更新記憶體中的標註數據")

                    # 關閉對話框
                    edit_dialog.destroy()

                    # 保持表格焦點，便於繼續用方向鍵導航
                    self.tree.focus_set()

                    # 可選：自動選擇下一項，方便連續編輯
                    try:
                        next_item = self._get_next_item(selected_id)
                        if next_item:
                            self.tree.selection_set(next_item)
                            self.tree.see(next_item)  # 確保下一項可見
                    except Exception as e:
                        print(f"自動選擇下一項失敗: {e}")
                        # 保持當前選擇
                        self.tree.selection_set(selected_id)

                except Exception as e:
                    print(f"保存編輯時出錯: {e}")
                    messagebox.showerror("錯誤", f"保存編輯時出錯: {e}")
                    # 確保對話框關閉，避免卡住界面
                    edit_dialog.destroy()

            # 綁定按鈕
            btn_save = ui_button(btn_frame, "保存", save_edit, primary=True)
            btn_save.pack(side=tk.RIGHT, padx=5)

            # 取消按鈕
            btn_cancel = ui_button(btn_frame, "取消", edit_dialog.destroy)
            btn_cancel.pack(side=tk.RIGHT, padx=5)

            # 綁定 Enter 鍵到保存動作
            txt_edit.bind("<Return>", lambda e: save_edit())
            edit_dialog.bind(
                "<Escape>",
                lambda e: (edit_dialog.destroy(), self.tree.focus_set(), "break")[-1],
            )

            # 設置焦點
            txt_edit.focus_set()
            # 游標定位到文字末尾
            txt_edit.icursor(tk.END)
            txt_edit.selection_range(0, "end")

            # 將對話框定位到適當位置
            if event and getattr(event, "type", None) in (
                tk.EventType.ButtonPress,
                tk.EventType.ButtonRelease,
            ):
                # 如果有滑鼠事件，定位到滑鼠位置
                x = event.x_root
                y = event.y_root

                # 確保不會超出螢幕
                dialog_width = 440
                dialog_height = 210
                screen_width = edit_dialog.winfo_screenwidth()
                screen_height = edit_dialog.winfo_screenheight()

                # 調整 x 坐標，確保對話框不會超出右側螢幕邊緣
                if x + dialog_width > screen_width:
                    x = screen_width - dialog_width

                # 調整 y 坐標，確保對話框不會超出底部螢幕邊緣
                if y + dialog_height > screen_height:
                    y = screen_height - dialog_height

                edit_dialog.geometry(f"+{x}+{y}")
            else:
                # 如果是鍵盤事件或其他方式觸發，將對話框定位到表格項目附近
                try:
                    # 獲取當前選中項目的坐標
                    item_id = selected_id
                    tree_x, tree_y, _, _ = self.tree.bbox(item_id, "content")

                    # 將對話框定位到項目右側
                    abs_x = self.tree.winfo_rootx() + tree_x + 50  # 偏移一點，避免遮擋
                    abs_y = self.tree.winfo_rooty() + tree_y

                    edit_dialog.geometry(f"+{abs_x}+{abs_y}")
                except Exception as e:
                    print(f"定位對話框到項目位置失敗: {e}")
                    # 使用默認位置 - TreeView 中心
                    tree_x = self.tree.winfo_rootx() + self.tree.winfo_width() // 2
                    tree_y = self.tree.winfo_rooty() + self.tree.winfo_height() // 2
                    edit_dialog.geometry(f"+{tree_x - 200}+{tree_y - 75}")
            edit_dialog.update_idletasks()
            x = max(
                0,
                min(
                    edit_dialog.winfo_x(),
                    edit_dialog.winfo_screenwidth() - edit_dialog.winfo_width(),
                ),
            )
            y = max(
                0,
                min(
                    edit_dialog.winfo_y(),
                    edit_dialog.winfo_screenheight() - edit_dialog.winfo_height(),
                ),
            )
            edit_dialog.geometry(f"+{x}+{y}")

        except Exception as e:
            print(f"創建編輯對話框時發生未知錯誤: {e}")
            messagebox.showerror("錯誤", f"編輯標註時發生錯誤: {e}")

    # 在 TreeView 上添加右鍵選單功能
    def _setup_treeview_context_menu(self):
        """為 TreeView 設置右鍵選單"""
        # 創建右鍵選單
        self.treeview_menu = tk.Menu(self.tree, tearoff=0)
        self.treeview_menu.add_command(
            label="編輯標註", command=self._on_edit_annotation
        )
        self.treeview_menu.add_command(
            label="跳轉到此幀", command=lambda: self._on_treeview_select(None)
        )
        self.treeview_menu.add_separator()
        self.treeview_menu.add_command(
            label="查看設定值變化詳情", command=self._show_stage_setting_details
        )
        self.treeview_menu.add_command(
            label="刪除標註", command=self._on_delete_annotation
        )

        # 綁定右鍵事件
        self.tree.bind("<Button-3>", self._show_treeview_context_menu)

    def _show_treeview_context_menu(self, event):
        """顯示 TreeView 的右鍵選單"""
        # 獲取點擊位置對應的項目
        item = self.tree.identify_row(event.y)
        if item:
            # 先選中點擊的項目
            self.tree.selection_set(item)
            # 在點擊位置顯示選單
            self.treeview_menu.post(event.x_root, event.y_root)

    def _on_delete_annotation(self):
        """刪除當前選中的標註項目"""
        selected_items = self.tree.selection()
        if not selected_items:
            return

        if messagebox.askyesno("確認", "確定要刪除所選標註嗎？這個操作無法撤銷。"):
            for item_id in selected_items:
                try:
                    frame_display = self.tree.set(item_id, "frame")
                    frame_idx = self._parse_frame_from_display(frame_display)
                    # 從標註字典中刪除
                    if frame_idx in self.annotations:
                        del self.annotations[frame_idx]
                    # 從 TreeView 中刪除
                    self.tree.delete(item_id)
                except (ValueError, KeyError, TclError) as e:
                    print(f"刪除標註時出錯: {e}")
            self._update_status_bar("已刪除所選標註")
            self._update_event_summary()

    def _show_stage_setting_details(self):
        """顯示階段設定值變化的詳細資訊"""
        selection = self.tree.selection()
        if not selection:
            messagebox.showwarning("警告", "請先選擇一個階段項目")
            return

        item_id = selection[0]
        if not item_id.startswith("S"):
            messagebox.showwarning("警告", "請選擇一個STAGE階段項目")
            return

        # 取得階段資訊
        current_region = self.region_var.get()
        if current_region != "STAGE":
            messagebox.showwarning("警告", "此功能只在STAGE模式下可用")
            return

        try:
            # 從TreeView取得階段資訊
            values = self.tree.item(item_id, "values")
            if len(values) < 3:
                messagebox.showerror("錯誤", "無法取得階段資訊")
                return

            start_frame = self._parse_frame_from_display(str(values[0]))
            end_frame = self._parse_frame_from_display(
                str(values[2])
            )  # end_frame 現在也是時間格式
            stage_name = values[1]

            # 取得三個區域的設定值變化
            iop_region, asp_region, vac_region = numeric_summary_regions(
                self.analysis_machine_id
            )
            iop_changes = self._get_stage_setting_changes(
                iop_region, start_frame, end_frame
            )
            asp_changes = self._get_stage_setting_changes(
                asp_region, start_frame, end_frame
            )
            vac_changes = self._get_stage_setting_changes(
                vac_region, start_frame, end_frame
            )

            # 創建詳情視窗
            detail_window = tk.Toplevel(self.root)
            detail_window.title(f"階段設定值變化詳情 - {stage_name}")
            detail_window.geometry("800x600")
            detail_window.resizable(True, True)

            # 創建主框架
            main_frame = ttk.Frame(detail_window)
            main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

            # 標題
            title_label = ttk.Label(
                main_frame,
                text=f"階段: {stage_name} (Frame {start_frame}-{end_frame})",
                font=("Arial", 12, "bold"),
            )
            title_label.pack(pady=(0, 10))

            # 創建Notebook來分頁顯示三個區域
            notebook = ttk.Notebook(main_frame)
            notebook.pack(fill=tk.BOTH, expand=True)

            regions_data = [
                (f"IOP ({iop_region})", iop_changes),
                (f"Asp ({asp_region})", asp_changes),
                (f"Vac ({vac_region})", vac_changes),
            ]

            for region_name, changes in regions_data:
                # 創建頁面框架
                page_frame = ttk.Frame(notebook)
                notebook.add(page_frame, text=region_name)

                if not changes:
                    no_data_label = ttk.Label(
                        page_frame, text="此階段內沒有設定值變化", font=("Arial", 11)
                    )
                    no_data_label.pack(expand=True)
                    continue

                # 創建Treeview來顯示變化列表
                columns = ("Frame", "Value", "Type", "Confidence")
                tree = ttk.Treeview(
                    page_frame, columns=columns, show="headings", height=15
                )

                # 設置欄位標題
                tree.heading("Frame", text="Frame ID")
                tree.heading("Value", text="設定值")
                tree.heading("Type", text="類型")
                tree.heading("Confidence", text="信心度")

                # 設置欄位寬度
                tree.column("Frame", width=100)
                tree.column("Value", width=150)
                tree.column("Type", width=120)
                tree.column("Confidence", width=100)

                # 添加滾動條
                scrollbar = ttk.Scrollbar(
                    page_frame, orient=tk.VERTICAL, command=tree.yview
                )
                tree.configure(yscrollcommand=scrollbar.set)

                # 填入數據
                for change in changes:
                    tree.insert(
                        "",
                        "end",
                        values=(
                            change["frame"],
                            change["text"],
                            "階段起始值" if change.get("carried") else change["type"],
                            f"{change['confidence']:.3f}",
                        ),
                    )

                # 佈局
                tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
                scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

                # 添加統計資訊
                stats_frame = ttk.Frame(page_frame)
                stats_frame.pack(fill=tk.X, pady=(5, 0))

                stats_text = f"共 {len(changes)} 次設定值變化"
                if changes:
                    unique_values = len(set(c["text"] for c in changes))
                    stats_text += f"，{unique_values} 個不同數值"

                stats_label = ttk.Label(stats_frame, text=stats_text)
                stats_label.pack()

            # 添加關閉按鈕
            close_button = ttk.Button(
                main_frame, text="關閉", command=detail_window.destroy
            )
            close_button.pack(pady=(10, 0))

        except Exception as e:
            messagebox.showerror("錯誤", f"顯示詳情時發生錯誤: {e}")

    def _load_existing_data(self):
        """載入現有的標註和變化幀資料"""
        if not self.video_file_path:
            print("錯誤：影片路徑未設定，無法載入現有數據。")
            return

        self.video_title = self.video_file_path.stem
        print(f"正在載入區域 '{self.region_name}' 的現有數據: {self.video_title}")

        try:
            # 載入變化幀資料
            self._load_change_frames(self.region_name)

            # 刷新 TreeView 顯示
            self._refresh_treeview()

            # 如果有資料，預設選中第一項
            if self.tree.get_children():
                first_item = self.tree.get_children()[0]
                self._select_tree_item_without_seeking(first_item)
                # 但不自動跳轉，讓用戶可以用鍵盤導航
                print("已選中第一個項目")

            print(f"已載入 {len(self.annotations)} 個標註記錄")
            print(
                f"已載入 {len([f for f, c in self.change_cache.items() if c])} 個變化幀記錄"
            )

        except Exception as e:
            print(f"載入現有數據時出錯: {e}")
            traceback.print_exc()

    def _get_next_item(self, current_item):
        """獲取表格中的下一個項目"""
        try:
            # 獲取所有項目
            all_items = self.tree.get_children()
            if not all_items:
                return None

            # 找到當前項目的索引
            current_index = all_items.index(current_item)

            # 如果不是最後一項，返回下一項
            if current_index < len(all_items) - 1:
                return all_items[current_index + 1]
            else:
                # 如果是最後一項，返回第一項或 None
                # return all_items[0]  # 循環到第一項
                return None  # 保持在最後一項
        except (ValueError, IndexError) as e:
            print(f"獲取下一個項目時出錯: {e}")
            return None

    def _on_region_select(self, event=None):
        """切換 ROI 區域 - 不自動儲存標註內容"""
        new_region = self.region_var.get()
        if new_region == self.region_name:
            return

        # 切換到新區域
        old_region = self.region_name
        self.region_name = new_region
        self.roi_coords = tuple(self.roi_dict[new_region])

        # 清空快取 (重要：避免新舊 region 資料混合)
        self.change_cache.clear()
        self.annotations.clear()

        # 載入新區域的資料
        self._load_existing_data()

        # 更新 ROI 顯示
        self._update_roi_fields()

        # 重新顯示當前幀（使用新的 ROI）
        self._show_frame(self.current_frame_idx)

        print(f"已切換區域: {old_region} -> {new_region}")
        self._update_status_bar(f"已切換到區域: {new_region}")

    def _save_roi_config(self):
        """儲存 ROI 設定到檔案，使用統一的 API 保留原有結構"""
        roi_file = get_roi_config_path()
        if not roi_file:
            return

        try:
            # 獲取當前視頻名稱與機型（如果有）
            video_name = getattr(self, "video_title", None)
            roi_header_dict = getattr(self, "roi_header_dict", {})

            # 使用統一的 save_roi_config API，保留 video_machine_mapping 和其他機型設定
            success = save_roi_config(
                roi_dict=self.roi_dict,
                roi_header_dict=roi_header_dict if roi_header_dict else None,
                video_name=video_name,
                machine_id=getattr(self, "analysis_machine_id", None),
                path=roi_file,
            )

            if success:
                print(f"ROI 設定已儲存至 {roi_file}")
                if roi_header_dict:
                    print(f"包含 header 配置的區域: {list(roi_header_dict.keys())}")
            else:
                print("儲存 ROI 設定失敗")
        except Exception as e:
            print(f"儲存 ROI 設定失敗: {e}")
            traceback.print_exc()

    def _load_roi_config(self):
        """載入全域 ROI 設定"""
        roi_file = get_roi_config_path()

        # 獲取當前視頻名稱（如果有）
        video_name = getattr(self, "video_title", None)
        self.analysis_machine_id = None

        try:
            if roi_file.exists():
                analysis_dir = (
                    resolve_video_analysis_dir(self.video_path)
                    if self.video_path
                    else Path("__no_video__")
                )
                self.analysis_machine_id, self.analysis_machine_source = (
                    analysis_machine(analysis_dir, video_name, roi_file)
                )
                self.master.title(
                    f"SurgeryOCR — 機型 {self.analysis_machine_id}（{self.analysis_machine_source}）"
                )
                self.pattern_name_map = load_pattern_name_mapping(
                    machine_config(
                        Path(resource_path("config")),
                        "pattern_name_mapping.json",
                        self.analysis_machine_id,
                    )
                )
                # 使用統一的配置加載函數，自動處理新舊格式並根據視頻選擇對應機型
                self.roi_dict = load_roi_config(
                    roi_file, video_name=video_name, machine_id=self.analysis_machine_id
                )
                self.roi_dict = analysis_rois(
                    analysis_dir,
                    self.roi_dict,
                    self.analysis_machine_id,
                    Path(resource_path("config/ocr_profiles.json")),
                )

                # 同時載入header配置（如果存在）
                try:
                    self.roi_header_dict = load_roi_header_config(
                        roi_file,
                        video_name=video_name,
                        machine_id=self.analysis_machine_id,
                    )
                    if self.roi_header_dict:
                        print(f"已載入 ROI header 設定: {self.roi_header_dict}")
                except Exception as e:
                    print(f"載入 ROI header 設定失敗: {e}")
                    self.roi_header_dict = {}

                if video_name:
                    print(f"已載入視頻 '{video_name}' 的 ROI 設定: {self.roi_dict}")
                else:
                    print(f"已載入全域 ROI 設定: {self.roi_dict}")
            else:
                print("全域 ROI 設定檔不存在，將建立預設配置")
                # 如果檔案不存在，建立一個預設配置
                self.roi_dict = {"region2": [1640, 445, 1836, 525]}
                self.roi_header_dict = {}
        except Exception as e:
            print(f"載入全域 ROI 設定失敗: {e}")
            # Do not draw plausible but incorrect rectangles after an evidence/config error.
            self.roi_dict = {}
            self.roi_header_dict = {}
            self.master.title("SurgeryOCR — ROI 設定載入失敗")

        # 更新 UI（如果已建立）
        if hasattr(self, "region_combobox"):
            self._update_roi_ui()

        print(f"最終 ROI 字典: {self.roi_dict}")
        print(f"最終 ROI header 字典: {getattr(self, 'roi_header_dict', {})}")

    def _apply_roi_from_fields(self):
        """把 Spinbox 數值寫回 ROI，並立即生效/儲存"""
        x1 = self.roi_x1_var.get()
        y1 = self.roi_y1_var.get()
        x2 = self.roi_x2_var.get()
        y2 = self.roi_y2_var.get()

        if x1 >= x2 or y1 >= y2:
            messagebox.showwarning("座標錯誤", "x1,y1 必須小於 x2,y2")
            return

        self.roi_coords = (x1, y1, x2, y2)
        self.roi_dict[self.region_name] = list(self.roi_coords)
        self._show_frame(self.current_frame_idx)
        self._update_status_bar(f"ROI 已套用: {self.roi_coords}")

    def _update_roi_fields(self):
        """將 self.roi_coords 反映到 4 個 Spinbox"""
        if not self.roi_coords:
            return
        x1, y1, x2, y2 = map(int, self.roi_coords)
        self.roi_x1_var.set(x1)
        self.roi_y1_var.set(y1)
        self.roi_x2_var.set(x2)
        self.roi_y2_var.set(y2)

    def _on_add_region(self):
        """新增一個 region 名稱，預設沿用目前 ROI 座標"""
        name = simpledialog.askstring("新增區域", "輸入區域名稱:", parent=self)
        if not name:
            return
        if name in self.roi_dict:
            messagebox.showinfo("提示", "區域名稱已存在！")
            return
        self.roi_dict[name] = (
            list(self.roi_coords) if self.roi_coords else [0, 0, 100, 100]
        )
        self.region_combobox["values"] = list(self.roi_dict.keys())
        self.region_var.set(name)
        self.region_name = name
        self._update_status_bar(f"已新增區域 {name}")
        # 新增完成後，把 ROI 座標同步到 Spinbox 方便微調
        self._update_roi_fields()

    def _update_roi_ui(self):
        """更新OCR ROI UI"""
        if not hasattr(self, "region_combobox"):
            return

        # 更新下拉選單選項
        regions = list(self.roi_dict.keys())
        self.region_combobox["values"] = regions

        # 設定當前選中項目
        if self.region_name in regions:
            self.region_combobox.set(self.region_name)
        elif regions:
            # 如果當前區域不在列表中，設定第一個區域為當前區域
            self.region_name = regions[0]
            self.region_combobox.set(regions[0])
            # 設定對應的ROI座標
            if self.region_name in self.roi_dict:
                self.roi_coords = tuple(self.roi_dict[self.region_name])
                self._update_roi_fields()

        print(f"OCR ROI UI已更新，當前區域: {self.region_name}")

    def _save_annotations(self, region_name: str, *, notify=True):
        """儲存標註結果 - 手動儲存時處理當前分析結果"""

        # 儲存正式的標註內容
        if not self.annotations:
            print("無標註內容需要儲存。")
            self._update_status_bar("沒有需要儲存的標註內容。")
            if notify:
                messagebox.showinfo("提示", "沒有標註內容需要儲存")
            return

        try:
            if not self.video_file_path:
                messagebox.showerror("錯誤", "無法儲存標註，影片路徑未設定。")
                return

            # 使用統一的路徑解析邏輯
            video_data_dir = resolve_video_analysis_dir(self.video_file_path)
            video_data_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = video_data_dir / f"{region_name}.jsonl"

            with open(jsonl_path, "w", encoding="utf-8") as f:
                for frame_idx in sorted(self.annotations.keys()):
                    ocr_text = self.annotations[frame_idx]
                    record = {"frame": frame_idx, "ocr_text": ocr_text}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"✅ 標註已儲存至: {jsonl_path}")
            if notify:
                messagebox.showinfo("儲存成功", f"標註已儲存至:\n{jsonl_path.name}")
            self._update_status_bar(f"標註已儲存: {jsonl_path.name}")

        except Exception as e:
            messagebox.showerror(
                "儲存標註失敗", f"儲存標註 (region: {region_name}) 時出錯: {e}"
            )
            print(f"❌ 儲存標註 (region: {region_name}) 時出錯: {e}")
            traceback.print_exc()

    def _load_change_frames(self, region_name: str):
        """載入OCR分析結果 - 支援 JSONL 格式（單行陣列）"""
        try:
            if not self.video_file_path:
                print(
                    f"錯誤: _load_change_frames 無法獲取有效的 video_file_path for region {region_name}."
                )
                return

            # 使用統一的路徑解析邏輯
            video_data_dir = resolve_video_analysis_dir(self.video_file_path)
            # video_data_dir = Path("test_profile8") / self.video_file_path.stem
            change_frames = None

            # 嘗試 .jsonl 格式
            change_path = video_data_dir / f"{region_name}_ocr_testing.jsonl"
            if change_path.exists():
                print(f"載入變化幀檔案: {change_path}")
                change_frames = []
                # 使用buffer來高效處理matched_frames的順序插入
                pending_matched_frames = []  # buffer: [(frame_idx, ocr_text, annotation_text)]

                with open(change_path, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict):
                                ocr_text_val = obj.get("ocr_text", obj.get("text", ""))
                                current_frame = None

                                # 確定當前frame（統一處理）
                                if "frame" in obj:
                                    # single_digit 類型
                                    current_frame = int(obj["frame"])
                                elif (
                                    obj.get("type") == "multi_digit_group"
                                    and "source_frame" in obj
                                ):
                                    # multi_digit_group 類型
                                    current_frame = int(obj["source_frame"])

                                # 如果有當前frame，進行統一的處理流程
                                if current_frame is not None:
                                    # 先處理buffer中比當前frame更早的matched_frames
                                    self._flush_pending_frames_before(
                                        pending_matched_frames,
                                        current_frame,
                                        change_frames,
                                    )

                                    # 添加當前frame到change_frames
                                    change_frames.append(current_frame)

                                    # 根據類型設置不同的標註
                                    if ocr_text_val is not None:
                                        self.annotations[current_frame] = ocr_text_val
                                        # if "frame" in obj:
                                        #     # single_digit: 直接使用OCR文字
                                        #     self.annotations[current_frame] = ocr_text_val
                                        # else:
                                        #     # multi_digit_group: 標記為群組
                                        #     self.annotations[current_frame] = f"[G] {ocr_text_val}"

                                # multi_digit_group的額外處理：將matched_frames添加到buffer
                                if (
                                    obj.get("type") == "multi_digit_group"
                                    and "matched_frames" in obj
                                    and isinstance(obj["matched_frames"], list)
                                ):
                                    for matched_frame in obj["matched_frames"]:
                                        annotation_text = (
                                            f"{ocr_text_val}"
                                            if ocr_text_val is not None
                                            else None
                                        )
                                        pending_matched_frames.append(
                                            (
                                                matched_frame,
                                                ocr_text_val,
                                                annotation_text,
                                            )
                                        )

                        except json.JSONDecodeError as e:
                            print(f"第 {line_num} 行解析失敗: {e}")
                        except (ValueError, KeyError) as e:
                            print(f"第 {line_num} 行數據格式錯誤: {e}")

                    # 處理剩餘的buffer內容
                    self._flush_all_pending_frames(
                        pending_matched_frames, change_frames
                    )

                if change_frames:
                    self._rebuild_change_cache(change_frames)
                    print(
                        f"已載入 {len(change_frames)} 個變化幀 (JSONL 格式) for region {region_name}"
                    )
                else:
                    print(f"檔案存在但未解析到任何變化幀: {change_path}")
            else:
                print(f"變化幀檔案不存在: {change_path}")
                self._rebuild_change_cache([])

        except Exception as e:
            print(f"載入區域 {region_name} 的變化幀時出錯: {e}")
            traceback.print_exc()
            self._rebuild_change_cache([])

    def _flush_pending_frames_before(
        self, pending_matched_frames: list, current_frame: int, change_frames: list
    ):
        """
        處理buffer中比current_frame更早的matched_frames，並按順序插入到change_frames中
        """
        # 找出所有比current_frame早的frames
        to_process = []
        remaining = []

        for frame_data in pending_matched_frames:
            frame_idx, ocr_text, annotation_text = frame_data
            if frame_idx < current_frame:
                to_process.append(frame_data)
            else:
                remaining.append(frame_data)

        # 按frame_idx排序並處理
        to_process.sort(key=lambda x: x[0])
        for frame_idx, ocr_text, annotation_text in to_process:
            change_frames.append(frame_idx)
            if annotation_text is not None:
                self.annotations[frame_idx] = annotation_text

        # 更新buffer，只保留未處理的
        pending_matched_frames.clear()
        pending_matched_frames.extend(remaining)

    def _flush_all_pending_frames(
        self, pending_matched_frames: list, change_frames: list
    ):
        """
        處理buffer中剩餘的所有matched_frames
        """
        # 按frame_idx排序並處理所有剩餘的frames
        pending_matched_frames.sort(
            key=lambda x: x[0]
        )  # FIXME: 這可能不需要 如果資料源沒問題的話理論上都是照順序的
        for frame_idx, ocr_text, annotation_text in pending_matched_frames:
            change_frames.append(frame_idx)
            if annotation_text is not None:
                self.annotations[frame_idx] = annotation_text

        pending_matched_frames.clear()

    def _rebuild_change_cache(self, change_frames: list):
        """重建變化幀快取"""
        self.change_cache.clear()
        for i in range(self.total_frames):
            self.change_cache[i] = False
        for frame_idx in change_frames:
            if 0 <= frame_idx < self.total_frames:
                self.change_cache[frame_idx] = True

    def _on_closing(self):
        """應用程式關閉時的處理 - 不自動儲存當前分析結果"""
        print("關閉應用程式...")
        self._readout_feedback.stop()

        # 只儲存已確認的標註內容和變化幀資料，不包含當前分析快取
        if self.video_file_path and self.region_name:
            try:
                if self.annotations:
                    self._save_confirmed_annotations_only(self.region_name)
                    print("已確認的標註資料已儲存")

            except Exception as e:
                print(f"關閉時儲存資料出錯: {e}")
        else:
            print("無需儲存資料 (未載入影片或無已確認的標註內容)")

        print("應用程式已關閉。")
        self.master.destroy()

    def _save_confirmed_annotations_only(self, region_name: str):
        """只儲存已確認的標註內容，不處理當前分析快取"""
        if not self.annotations:
            print("無已確認的標註內容需要儲存。")
            return

        try:
            if not self.video_file_path:
                print("錯誤：無法儲存標註，影片路徑未設定。")
                return

            # 使用統一的路徑解析邏輯
            video_data_dir = resolve_video_analysis_dir(self.video_file_path)
            video_data_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = video_data_dir / f"{region_name}.jsonl"

            with open(jsonl_path, "w", encoding="utf-8") as f:
                for frame_idx in sorted(self.annotations.keys()):
                    ocr_text = self.annotations[frame_idx]
                    record = {"frame": frame_idx, "ocr_text": ocr_text}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"已確認的標註已儲存至: {jsonl_path}")

        except Exception as e:
            print(f"儲存已確認標註 (region: {region_name}) 時出錯: {e}")
            traceback.print_exc()

    # -------------------------
    # Multi-track timeline UI
    # -------------------------
    def _create_timeline_track(self, region_name: str) -> dict:
        """為指定ROI區域創建一個獨立的時間軸軌道"""
        try:
            if not hasattr(self, "timeline_tracks_frame"):
                return {}

            timeline_canvas = tk.Canvas(
                self.timeline_tracks_frame,
                height=self.track_height,
                bg=UI["track"],
                highlightthickness=1,  # Add border for visual separation
                highlightbackground=UI["border"],
            )

            timeline_canvas.pack(
                fill="x", expand=True, pady=(0, self.track_spacing), padx=0
            )

            timeline_canvas.bind(
                "<Configure>",
                lambda e, rn=region_name: self._on_track_canvas_resize(e, rn),
            )
            timeline_canvas.bind(
                "<Motion>", lambda e: self._on_track_motion(e, region_name)
            )
            timeline_canvas.bind("<Leave>", lambda e: self._hide_stage_tooltip())
            timeline_canvas.bind(
                "<Button-1>", lambda e: self._on_track_click(e, region_name)
            )

            track_data = {
                "canvas": timeline_canvas,
                "meta": {},
                "region_name": region_name,
                "segments": [],  # Initialize segments list
            }

            self.timeline_tracks[region_name] = track_data
            return track_data

        except Exception as e:
            print(f"創建軌道 {region_name} 失敗: {e}")
            return {}

    def _clear_all_tracks(self):
        """清除所有軌道"""
        try:
            for track_data in self.timeline_tracks.values():
                if "canvas" in track_data and track_data["canvas"]:
                    track_data["canvas"].destroy()

            self.timeline_tracks.clear()

        except Exception as e:
            print(f"清除軌道失敗: {e}")

    def _build_timeline_labels(self, regions: list[str]):
        # 清空舊標籤
        if not self.timeline_labels_frame:
            print("錯誤: timeline_labels_frame 未初始化。")
            return

        for widget in self.timeline_labels_frame.winfo_children():
            widget.destroy()

        print(f"--- 正在建立時間軸標籤: {regions} ---")
        try:
            track_height_with_spacing = self.track_height + self.track_spacing

            self.timeline_track_labels = {}
            for region in regions:
                # Fixed width: with pack_propagate off, a container without one
                # collapses to zero width and the label disappears.
                label_container = tk.Frame(
                    self.timeline_labels_frame,
                    height=track_height_with_spacing,
                    width=self.TRACK_LABEL_WIDTH,
                )
                label_container.pack(fill="x")
                label_container.pack_propagate(False)

                region_color = self.roi_color_map.get(region, "#666666")
                name_label = tk.Label(
                    label_container,
                    text=TIMELINE_TRACK_NAMES.get(region, region),
                    bg=UI["panel"],
                    fg=region_color,
                    font=("Microsoft JhengHei UI", 8, "bold"),
                    anchor="w",
                    padx=5,
                    relief="solid",
                    bd=1,
                    cursor="hand2",
                )
                name_label.pack(fill="both", expand=True, pady=(0, self.track_spacing))
                name_label.bind(
                    "<Button-1>", lambda e, rn=region: self._set_active_track(rn)
                )
                self.timeline_track_labels[region] = name_label
            self._update_track_highlight()
            print("--- 時間軸標籤建立完畢 ---")

        except Exception as e:
            print(f"建立時間軸標籤失敗: {e}")
            import traceback

            traceback.print_exc()

    def _generate_pattern_color(
        self, base_color: str, pattern_id: int, avg_rmse: float, region_name: str
    ) -> str:
        """根據pattern ID和RMSE值生成漸變顏色"""
        try:
            # [修復] 確保 avg_rmse 不是 None
            if avg_rmse is None:
                avg_rmse = 0.0

            if region_name == "PEDAL":
                # PEDAL區域使用預定義的高對比度顏色
                pedal_colors = [
                    "#FF4444",  # 紅色
                    "#44FF44",  # 綠色
                    "#4444FF",  # 藍色
                    "#FFAA00",  # 橙色
                    "#AA44FF",  # 紫色
                    "#44FFFF",  # 青色
                    "#FF44AA",  # 粉紅色
                    "#AAFF44",  # 黃綠色
                    "#FF8844",  # 橘紅色
                    "#4488FF",  # 天藍色
                ]

                base_color = pedal_colors[pattern_id % len(pedal_colors)]

                # 根據RMSE調整亮度（RMSE越高越暗）
                r, g, b = ImageColor.getrgb(base_color)
                brightness_factor = max(0.4, 1.0 - min(avg_rmse / 100.0, 0.6))

                r = int(r * brightness_factor)
                g = int(g * brightness_factor)
                b = int(b * brightness_factor)

                return f"#{r:02x}{g:02x}{b:02x}"
            else:
                # 其他區域使用原有邏輯
                r, g, b = ImageColor.getrgb(base_color)
                h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)

                params = self.color_variation_params.get(
                    region_name, {"h_shift": 0.02, "s_factor": 0.9, "v_factor": 0.9}
                )

                # Use pattern_id for a cyclical hue shift
                hue_offset = (pattern_id % 10) * params["h_shift"]
                new_h = (h + hue_offset) % 1.0

                # Use RMSE for brightness variation (higher RMSE -> darker)
                brightness_factor = 1.0 - min(
                    avg_rmse / 150.0, 0.5
                )  # Clamp max darkening
                new_v = v * brightness_factor * params["v_factor"]

                # Ensure saturation and value are within bounds
                new_s = max(0.2, s * params["s_factor"])
                new_v = max(0.1, new_v)

                r_new, g_new, b_new = colorsys.hsv_to_rgb(new_h, new_s, new_v)
                return f"#{int(r_new * 255):02x}{int(g_new * 255):02x}{int(b_new * 255):02x}"

        except Exception as e:
            print(f"生成pattern顏色失敗: {e}")
            return base_color

    def _is_dark_color(self, hex_color: str) -> bool:
        """判斷顏色是否為深色"""
        try:
            hex_color = hex_color.lstrip("#")
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)

            # 使用亮度公式
            brightness = (r * 299 + g * 587 + b * 114) / 1000
            return brightness < 128

        except Exception:
            return False

    def _load_stage_analysis(self):
        try:
            analysis_file_path = None
            if not self.video_file_path:
                print("錯誤：尚未載入影片，無法尋找 stage analysis 檔案。")
                return

            # 1. 優先嘗試自動尋找檔案（使用統一的路徑解析邏輯）
            analysis_dir = resolve_video_analysis_dir(self.video_file_path)
            expected_path = analysis_dir / "stage_analysis.json"

            if expected_path.exists():
                print(f"自動找到 stage analysis 檔案: {expected_path}")
                analysis_file_path = expected_path
            else:
                # 2. 自動尋找失敗，才彈出視窗讓使用者手動選擇
                print(f"在預設路徑 {expected_path} 未找到檔案，請手動選擇。")
                manual_path = filedialog.askopenfilename(
                    title="自動尋找失敗，請手動選擇 stage_analysis.json 檔案",
                    filetypes=[("JSON files", "*.json")],
                    initialdir=self.video_file_path.parent
                    if self.video_file_path
                    else Path.cwd(),
                )
                if manual_path:
                    analysis_file_path = Path(manual_path)
                else:
                    print("未選擇檔案，操作取消。")
                    return

            if not analysis_file_path or not analysis_file_path.exists():
                print("錯誤：分析檔案不存在或未選擇。")
                return

            self.stage_analysis = json.loads(
                analysis_file_path.read_text(encoding="utf-8")
            )
            print("階段分析檔載入成功。")

            # 調試信息：顯示載入的數據結構
            if "regions" in self.stage_analysis:
                regions = list(self.stage_analysis["regions"].keys())
                print(f"載入的區域: {regions}")
                for region in regions:
                    segments_count = len(self.stage_analysis["regions"][region])
                    print(f"  {region}: {segments_count} 個段落")
            else:
                print("警告：stage_analysis中沒有找到regions數據")

            # --- UI 更新 ---
            if self.timeline_labels_frame and self.timeline_tracks_frame:
                self._refresh_stage_tag_ui()
            else:
                print("警告: 時間軸UI元件尚未初始化，無法刷新。")

        except json.JSONDecodeError as e:
            print(f"載入階段分析檔失敗: JSON 格式錯誤 - {e}")
        except Exception as e:
            print(f"載入階段分析檔時發生未預期錯誤: {e}")
            import traceback

            traceback.print_exc()

    def _refresh_stage_tag_ui(self):
        self._clear_all_tracks()

        if not self.stage_analysis or "regions" not in self.stage_analysis:
            print("Stage analysis 資料未載入或格式不正確，無法刷新時間軸。")
            return

        print("\n--- 開始刷新多軌道時間軸 UI ---")
        regions_data = self.stage_analysis.get("regions", {})

        regions_to_display = timeline_regions(regions_data)
        print(f"計畫顯示的軌道: {regions_to_display}")

        self._build_timeline_labels(regions_to_display)

        # 即使某些 ROI 被取消選取，我們仍然為它們創建軌道以保持垂直對齊
        for region_name in regions_to_display:
            track_data = self._create_timeline_track(region_name)

            # 渲染標籤
            if region_name in regions_data:
                region_content = regions_data[region_name]
                segments = []
                # 兼容處理兩種可能的資料結構: dict (新) 或 list (舊)
                if isinstance(region_content, dict):
                    segments = region_content.get("patterns", [])
                elif isinstance(region_content, list):
                    segments = region_content

                track_data["segments"] = segments  # 儲存 segment 資料以供後續渲染
                print(f"為 '{region_name}' 找到 {len(segments)} 個區段。")
            else:
                track_data["segments"] = []
                print(f"警告: 在 stage_analysis 中未找到 '{region_name}' 的資料。")

        # 短暫延遲後對齊標籤和軌道的高度
        self.master.after(50, self._align_labels_to_tracks)
        print("--- 多軌道時間軸 UI 刷新結束 ---")

    def _align_labels_to_tracks(self):
        try:
            if hasattr(self, "timeline_labels_frame") and hasattr(
                self, "timeline_tracks_frame"
            ):
                self.timeline_tracks_frame.update_idletasks()
                tracks_height = self.timeline_tracks_frame.winfo_height()
                self.timeline_labels_frame.configure(height=tracks_height)
        except Exception as e:
            print(f"Failed to align label heights: {e}")

    def _on_track_canvas_resize(self, event, region_name):
        """Redraw the track when the canvas is resized to ensure correct scaling."""
        try:
            track_data = self.timeline_tracks.get(region_name)
            if not track_data or "segments" not in track_data:
                return

            # This is the main entry point for rendering.
            self._render_track_tags(region_name, track_data, track_data["segments"])
            self._draw_position_indicator(track_data["canvas"], self.current_frame_idx)
            if region_name == self._active_track:
                self._draw_segment_cursor()
        except Exception as e:
            print(f"Error during track canvas resize for {region_name}: {e}")

    def _render_track_tags(self, region_name: str, track_data: dict, segments: list):
        """Renders the colored segments on a specific track canvas."""
        try:
            if not segments:
                # Still draw the background even if there are no segments
                canvas = track_data["canvas"]
                canvas.update_idletasks()
                canvas_width = canvas.winfo_width()
                canvas_height = canvas.winfo_height()
                if canvas_width > 1:
                    canvas.create_rectangle(
                        0, 0, canvas_width, canvas_height, fill=UI["track"], outline=""
                    )
                return

            canvas = track_data["canvas"]
            meta_dict = track_data["meta"]

            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

            canvas.delete("all")
            canvas.create_rectangle(
                0, 0, canvas_width, canvas_height, fill=UI["track"], outline=""
            )

            if canvas_width <= 1 or not segments:
                return

            total_frames = max(1, self.total_frames - 1) if self.total_frames > 0 else 1
            base_color = self.roi_color_map.get(region_name, "#666666")

            if self.show_alignment_grid:
                self._draw_alignment_grid(canvas, canvas_width, canvas_height)

            self._draw_track_time_marks(
                canvas, canvas_width, canvas_height, total_frames
            )

            min_dx = 4
            x_positions = []
            prev_x_end = None

            for i, seg in enumerate(segments):
                # 安全地解析段落欄位，避免 None 或非數字導致渲染中斷
                try:
                    raw_s = seg.get("start_frame", 0)
                    raw_e = seg.get("end_frame", raw_s)
                    raw_pid = seg.get("pattern", -1)
                    raw_rmse = seg.get("avg_rmse", 0.0)

                    s = (
                        int(raw_s)
                        if isinstance(raw_s, (int, float))
                        else int(str(raw_s))
                        if str(raw_s).isdigit()
                        else 0
                    )
                    e = (
                        int(raw_e)
                        if isinstance(raw_e, (int, float))
                        else int(str(raw_e))
                        if str(raw_e).isdigit()
                        else s
                    )

                    # pattern 允許 -1 作為未知
                    if raw_pid is None:
                        pid = -1
                    elif isinstance(raw_pid, (int, float)):
                        pid = int(raw_pid)
                    else:
                        pid = (
                            int(str(raw_pid))
                            if str(raw_pid).lstrip("-").isdigit()
                            else -1
                        )

                    # rmse 若缺失或非數字，一律使用 0.0
                    if raw_rmse is None:
                        rmse = 0.0
                    elif isinstance(raw_rmse, (int, float)):
                        rmse = float(raw_rmse)
                    else:
                        try:
                            rmse = float(str(raw_rmse))
                        except Exception:
                            rmse = 0.0
                except Exception:
                    # 無法解析該段落，跳過
                    continue

                # 計算精確的像素位置，確保end_frame被包含
                extent = max(1, canvas_width - 1)
                duration = self.video_duration or 1
                x_start = (self._frame_time(s) / duration) * extent
                x_end = (self._frame_time(e + 1) / duration) * extent

                # 檢查是否與前一個段落連續
                is_continuous = False
                if i > 0:
                    prev_seg = segments[i - 1]
                    prev_end = int(prev_seg.get("end_frame", 0))
                    if prev_end + 1 == s:  # 連續段落
                        is_continuous = True
                        x_start = prev_x_end  # 精確銜接

                # 對於連續段落，不添加間隙；對於非連續段落，添加小間隙
                if not is_continuous:
                    x_start += 0.5
                    x_end -= 0.5
                else:
                    x_end -= 0.5  # 只在右側留小間隙

                if x_start >= x_end:
                    continue

                # 確保最小可見寬度
                tag_width = x_end - x_start
                if tag_width < 2:
                    center = (x_start + x_end) / 2
                    x_start = center - 1
                    x_end = center + 1

                x_center = (x_start + x_end) / 2

                # 只對非連續段落應用最小距離檢查
                if not is_continuous and any(
                    abs(x_center - xi) < min_dx for xi in x_positions
                ):
                    continue

                x_positions.append(x_center)
                prev_x_end = x_end

                pattern_color = self._generate_pattern_color(
                    base_color, pid, rmse, region_name
                )

                tag_height = canvas_height - 8
                y_top = 4
                y_bottom = y_top + tag_height

                item_id = canvas.create_rectangle(
                    x_start,
                    y_top,
                    x_end,
                    y_bottom,
                    fill=pattern_color,
                    outline="",
                    width=0,
                )

                meta_dict[item_id] = {
                    "region": region_name,
                    "pattern": pid,
                    "start": s,
                    "end": e,
                    "avg_rmse": rmse,
                    "color": pattern_color,
                }

                if (x_end - x_start) >= 12:
                    text_x = (x_start + x_end) / 2
                    text_y = (y_top + y_bottom) / 2
                    text_color = (
                        "#ffffff" if self._is_dark_color(pattern_color) else "#000000"
                    )

                    canvas.create_text(
                        text_x,
                        text_y,
                        text=str(pid),
                        fill=text_color,
                        font=("Arial", 7, "bold"),
                        anchor="center",
                    )
        except Exception as e:
            print(f"渲染軌道 {region_name} 標籤失敗: {e}")

    def _draw_alignment_grid(self, canvas, width: int, height: int):
        """繪製對齊網格（用於測試和調試）"""
        try:
            # 繪製邊框
            canvas.create_rectangle(
                0, 0, width - 1, height - 1, outline="blue", width=1
            )

            # 繪製十字線標示中心
            canvas.create_line(
                width // 2, 0, width // 2, height, fill="lightblue", width=1
            )
            canvas.create_line(
                0, height // 2, width, height // 2, fill="lightblue", width=1
            )

            # 在四個角落標示尺寸
            canvas.create_text(
                5, 5, text="0,0", fill="blue", font=("Arial", 6), anchor="nw"
            )
            canvas.create_text(
                width - 5,
                5,
                text=f"{width},0",
                fill="blue",
                font=("Arial", 6),
                anchor="ne",
            )
            canvas.create_text(
                5,
                height - 5,
                text=f"0,{height}",
                fill="blue",
                font=("Arial", 6),
                anchor="sw",
            )
            canvas.create_text(
                width - 5,
                height - 5,
                text=f"{width},{height}",
                fill="blue",
                font=("Arial", 6),
                anchor="se",
            )

        except Exception as e:
            print(f"繪製對齊網格失敗: {e}")

    def _draw_track_time_marks(
        self, canvas, width: int, height: int, total_frames: int
    ):
        """在軌道上繪製時間刻度標記"""
        try:
            if total_frames <= 0 or width <= 0:
                return

            # 繪製刻度線（與主slider對齊）
            num_marks = min(10, total_frames)  # 最多10個刻度
            if num_marks <= 1:
                return

            for i in range(num_marks + 1):
                frame_pos = (i * total_frames) // num_marks
                x = (
                    int((frame_pos / total_frames) * (width - 1))
                    if total_frames > 0
                    else 0
                )

                # 繪製小刻度線
                canvas.create_line(x, height - 2, x, height, fill="#cccccc", width=1)

        except Exception as e:
            print(f"繪製時間刻度失敗: {e}")

    def _update_track_position_indicators(self):
        """在所有軌道上更新當前frame位置指示器"""
        try:
            if not self.timeline_tracks or self.total_frames <= 0:
                return

            for region_name, track_data in self.timeline_tracks.items():
                canvas = track_data["canvas"]
                self._draw_position_indicator(canvas, self.current_frame_idx)
            self._draw_segment_cursor()

        except Exception as e:
            print(f"更新軌道位置指示器失敗: {e}")

    def _draw_position_indicator(self, canvas, current_frame: int):
        """在軌道上繪製當前frame位置指示器，使用Canvas完整寬度"""
        try:
            canvas.delete("position_indicator")

            if self.total_frames <= 0:
                return

            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

            if canvas_width <= 1:
                return

            indicator_x = (
                int(
                    (self._frame_time(current_frame) / self.video_duration)
                    * (canvas_width - 1)
                )
                if self.video_duration > 0
                else 0
            )
            indicator_x = max(0, min(indicator_x, canvas_width - 1))

            canvas.create_line(
                indicator_x,
                2,
                indicator_x,
                canvas_height - 2,
                fill="#ff0000",
                width=3,
                tags="position_indicator",
            )

            triangle_size = 5
            canvas.create_polygon(
                indicator_x - triangle_size,
                2,
                indicator_x + triangle_size,
                2,
                indicator_x,
                2 + triangle_size,
                fill="#ff0000",
                outline="",
                tags="position_indicator",
            )

            canvas.create_polygon(
                indicator_x - triangle_size,
                canvas_height - 2,
                indicator_x + triangle_size,
                canvas_height - 2,
                indicator_x,
                canvas_height - 2 - triangle_size,
                fill="#ff0000",
                outline="",
                tags="position_indicator",
            )

        except Exception as e:
            print(f"繪製位置指示器失敗: {e}")

    def _on_track_motion(self, event, region_name: str):
        """處理軌道滑鼠移動事件"""
        try:
            if region_name not in self.timeline_tracks:
                return

            track_data = self.timeline_tracks[region_name]
            canvas = track_data["canvas"]
            meta_dict = track_data["meta"]

            # 使用改進的碰撞檢測（3x3像素範圍）
            x, y = event.x, event.y
            overlapping_items = canvas.find_overlapping(x - 1, y - 1, x + 1, y + 1)

            meta = None
            for item_id in overlapping_items:
                meta = meta_dict.get(item_id)
                if meta:
                    break

            if not meta:
                self._hide_stage_tooltip()
                return

            # 構建tooltip文字
            s, e = meta["start"], meta["end"]
            dur_frames = e - s + 1
            dur_sec = self._frame_time(e + 1) - self._frame_time(s)

            text = (
                f"{meta['region']} Pattern #{meta['pattern']}\n"
                f"幀範圍: {s} → {e} ({dur_frames} 幀)\n"
                f"時長: {dur_sec:.2f} 秒\n"
                f"RMSE: {meta['avg_rmse']:.2f}"
            )

            self._show_stage_tooltip(event.x_root, event.y_root, text)

        except Exception as e:
            print(f"處理軌道 {region_name} 滑鼠移動事件失敗: {e}")

    def _on_track_click(self, event, region_name: str):
        """處理軌道點擊事件"""
        self._stop_playback()
        # A click anywhere on a track hands the arrow keys to the timeline.
        self._keyboard_panel = TIMELINE
        self._active_track = region_name
        self.master.focus_set()
        try:
            if region_name not in self.timeline_tracks:
                return

            track_data = self.timeline_tracks[region_name]
            canvas = track_data["canvas"]
            meta_dict = track_data["meta"]

            # 使用改進的碰撞檢測
            x, y = event.x, event.y
            overlapping_items = canvas.find_overlapping(x - 1, y - 1, x + 1, y + 1)

            for item_id in overlapping_items:
                meta = meta_dict.get(item_id)
                if meta:
                    frame_to_show = int(meta["start"])
                    timestamp_sec = self._frame_time(frame_to_show)
                    self.mode_notebook.select(self.surgery_mode_frame)
                    self.current_surgery_stage_region = region_name
                    self.surgery_stage_combobox.set(region_name)
                    if self.surgery_stage_mode:
                        self._refresh_treeview()
                    self._show_frame(frame_to_show)
                    print(
                        f"點擊軌道 {region_name} 標籤 #{meta['pattern']}，跳轉到時間 {timestamp_sec:.2f}s (幀 {frame_to_show})"
                    )

                    # 延遲同步表格選擇，確保幀已經更新
                    if self.surgery_stage_mode:
                        self._sync_treeview_selection_to_frame(
                            frame_to_show, force=True
                        )
                    break

        except Exception as e:
            print(f"處理軌道 {region_name} 點擊事件失敗: {e}")
        self._set_keyboard_panel(TIMELINE)

    # --- keyboard focus between the event list and the timeline -------------

    def _set_keyboard_panel(self, panel):
        """Show which panel the arrow keys drive: accent border, heading and footer hint."""
        self._keyboard_panel = panel
        on_timeline = panel == TIMELINE
        if on_timeline and self._active_track not in self._timeline_axes():
            self._active_track = FRAME_TRACK
        self.timeline_frame.configure(
            highlightbackground=UI["accent"] if on_timeline else UI["border"],
            highlightthickness=2 if on_timeline else 1,
        )
        self.annotation_frame.configure(
            highlightbackground=UI["border"] if on_timeline else UI["accent"]
        )
        track = TIMELINE_TRACK_NAMES.get(self._active_track, self._active_track or "")
        self.timeline_heading.configure(
            text=f"方向鍵操作：{track}" if on_timeline else self.TIMELINE_IDLE_HEADING,
            fg=UI["accent"] if on_timeline else UI["muted"],
        )
        self.footer_hint.show(*PANEL_HINTS[hint_context(panel, self._active_track)])
        self._update_track_highlight()
        self._draw_segment_cursor()

    def _timeline_axes(self):
        """Rows the up / down keys move through: the frame axis, then each track."""
        return [FRAME_TRACK] + list(self.timeline_tracks)

    def _on_frame_axis_press(self, event=None):
        """Clicking or dragging the frame axis hands left / right to single frames."""
        self._active_track = FRAME_TRACK
        self.master.focus_set()
        self._set_keyboard_panel(TIMELINE)

    def _update_track_highlight(self):
        on_timeline = self._keyboard_panel == TIMELINE
        on_frames = on_timeline and self._active_track == FRAME_TRACK
        name = TIMELINE_TRACK_NAMES[FRAME_TRACK]
        self.frame_axis_label.configure(
            text=f"▸ {name}" if on_frames else name,
            bg=UI["selection"] if on_frames else UI["panel"],
        )
        self.slider.configure(
            highlightbackground=UI["accent"] if on_frames else UI["border"]
        )
        for region, label in self.timeline_track_labels.items():
            active = on_timeline and region == self._active_track
            name = TIMELINE_TRACK_NAMES.get(region, region)
            label.configure(
                text=f"▸ {name}" if active else name,
                bg=UI["selection"] if active else UI["panel"],
            )

    def _set_active_track(self, region_name):
        """Move the arrow keys to another track and list its events on the right."""
        if region_name == FRAME_TRACK:
            self._active_track = FRAME_TRACK
            self._set_keyboard_panel(TIMELINE)
            return
        if region_name not in self.timeline_tracks:
            return
        self._active_track = region_name
        if region_name in self.surgery_stage_combobox["values"] and (
            not self.surgery_stage_mode
            or self.surgery_stage_combobox.get() != region_name
        ):
            self.mode_notebook.select(self.surgery_mode_frame)
            self.update_idletasks()
            self.current_surgery_stage_region = region_name
            self.surgery_stage_combobox.set(region_name)
            self._refresh_treeview()
            self._sync_treeview_selection_to_frame(self.current_frame_idx, force=True)
        self._set_keyboard_panel(TIMELINE)

    def _jump_segment(self, step):
        """Jump to the previous / next segment of the active track."""
        self._stop_playback()
        track = self.timeline_tracks.get(self._active_track)
        if not track:
            return
        segments = track.get("segments") or []
        target = adjacent_segment(segments, self.current_frame_idx, step)
        name = TIMELINE_TRACK_NAMES.get(self._active_track, self._active_track)
        if target is None:
            self._update_status_bar(
                f"{name}：已經是{'第一' if step < 0 else '最後'}一段"
            )
            return
        start = int(target["start_frame"])
        end = int(target.get("end_frame", start))
        starts = sorted(int(seg["start_frame"]) for seg in segments)
        self._is_arrow_key_navigation = True
        self._show_frame(start)
        if self.surgery_stage_mode:
            self._sync_treeview_selection_to_frame(start, force=True)
        pattern = self.pattern_name_map.get(self._active_track, {}).get(
            str(target.get("pattern")),
            target.get("pattern_name", target.get("pattern")),
        )
        self._update_status_bar(
            f"{name} 第 {starts.index(start) + 1}/{len(starts)} 段 · {pattern} · "
            f"{self._frame_time(start):.2f}s – {self._frame_time(end + 1):.2f}s（幀 {start}–{end}）"
        )
        self._draw_segment_cursor()

    def _draw_segment_cursor(self):
        """White frame around the active track's segment under the playhead."""
        for track in self.timeline_tracks.values():
            track["canvas"].delete("segment_cursor")
        if (
            self._keyboard_panel != TIMELINE
            or self._active_track not in self.timeline_tracks
        ):
            return
        track = self.timeline_tracks[self._active_track]
        canvas = track["canvas"]
        width, height = canvas.winfo_width(), canvas.winfo_height()
        duration = self.video_duration or 0
        if width <= 1 or duration <= 0:
            return
        segment = segment_at(track.get("segments") or [], self.current_frame_idx)
        if segment is None:
            return
        start = int(segment["start_frame"])
        end = int(segment.get("end_frame", start))
        extent = width - 1
        x1 = self._frame_time(start) / duration * extent
        x2 = max(x1 + 4, self._frame_time(end + 1) / duration * extent)
        canvas.create_rectangle(
            x1 - 2,
            1,
            x2 + 2,
            height - 1,
            outline="#ffffff",
            width=2,
            tags="segment_cursor",
        )

    # 簡易 tooltip（用 Toplevel）
    def _show_stage_tooltip(self, x_root: int, y_root: int, text: str):
        try:
            if hasattr(self, "_stage_tip") and self._stage_tip:
                self._stage_tip.destroy()
        except Exception:
            pass
        try:
            tip = tk.Toplevel(self)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{x_root + 12}+{y_root + 12}")
            lbl = tk.Label(
                tip,
                text=text,
                bg="#333",
                fg="#fff",
                font=("Arial", 9),
                padx=6,
                pady=4,
                justify="left",
            )
            lbl.pack()
            self._stage_tip = tip
        except Exception:
            pass

    def _hide_stage_tooltip(self):
        try:
            if hasattr(self, "_stage_tip") and self._stage_tip:
                self._stage_tip.destroy()
                self._stage_tip = None
        except Exception:
            pass

    def _on_mode_tab_changed(self, event=None):
        """處理模式標籤頁切換事件"""
        try:
            selected_tab = self.mode_notebook.nametowidget(self.mode_notebook.select())

            if selected_tab == self.ocr_mode_frame:
                self.surgery_stage_mode = False
                print("切換到 OCR 標註模式")
                self._update_status_bar("已切換到數值追蹤")
            elif selected_tab == self.surgery_mode_frame:
                self.surgery_stage_mode = True
                print("切換到手術階段分析模式")
                self._update_status_bar("已切換到狀態追蹤")

                # 載入手術階段相關配置
                self._load_surgery_stage_roi_config()
                self._update_surgery_stage_roi_ui()

                # 確保有選中的手術階段區域
                if not self.current_surgery_stage_region:
                    regions = list(self.surgery_stage_roi_dict.keys())
                    if regions:
                        self.current_surgery_stage_region = regions[0]
                        self.surgery_stage_combobox.set(regions[0])
                        print(
                            f"自動選擇手術階段區域: {self.current_surgery_stage_region}"
                        )

                # 重新載入階段分析數據和時間軸標籤
                if self.video_file_path:
                    self._load_stage_analysis()
                    self._refresh_stage_tag_ui()

            # 更新模式相關的UI控制項顯示
            self._update_mode_specific_controls()

            # 更新相關UI和數據
            self._refresh_treeview()

            # 重新顯示當前幀以更新ROI顯示
            if hasattr(self, "current_frame_idx"):
                self._show_frame(self.current_frame_idx)

        except Exception as e:
            print(f"模式切換錯誤: {e}")
            traceback.print_exc()

    def _update_mode_specific_controls(self):
        """根據當前模式顯示/隱藏相關的UI控制項"""
        if not hasattr(self, "btn_save"):
            return

        if self.surgery_stage_mode:
            # 手術階段分析模式：隱藏OCR專用功能
            self.btn_save.pack_forget()

        else:
            # OCR標註模式：顯示OCR專用功能
            self.btn_save.pack(side="right", padx=(0, 10))
            print("顯示OCR專用控制項：二值化顯示、儲存標註")

    def _on_surgery_stage_region_select(self, event=None):
        """選擇手術階段區域"""
        new_region = self.surgery_stage_region_var.get()
        if not new_region:
            return

        self.current_surgery_stage_region = new_region

        # 如果在手術階段模式，重新配置表格欄位並重載數據
        if self.surgery_stage_mode:
            self._refresh_treeview()

        # 更新當前手術階段ROI座標
        if new_region in self.surgery_stage_roi_dict:
            coords = self.surgery_stage_roi_dict[new_region]
            print(f"切換到手術階段區域: {new_region}, ROI: {coords}")
        else:
            print(f"手術階段區域 {new_region} 尚未設定ROI")

        # 更新手術階段ROI座標顯示
        self._update_surgery_stage_roi_fields()

        # 如果在手術階段模式，重新載入表格以顯示新區域的斷點
        if self.surgery_stage_mode:
            self._refresh_treeview()

        # 重新顯示當前幀
        if hasattr(self, "current_frame_idx"):
            self._show_frame(self.current_frame_idx)

        self._update_status_bar(f"已切換到手術階段區域: {new_region}")

    def _on_add_surgery_stage_region(self):
        """添加新的手術階段區域"""
        new_region = simpledialog.askstring(
            "新增手術階段區域", "請輸入手術階段區域名稱:"
        )
        if not new_region:
            return

        if new_region in self.surgery_stage_roi_dict:
            messagebox.showwarning("重複名稱", f"手術階段區域 '{new_region}' 已存在")
            return

        # 添加新區域，使用預設ROI
        self.surgery_stage_roi_dict[new_region] = [100, 100, 300, 200]
        self.current_surgery_stage_region = new_region

        # 更新UI
        self._update_surgery_stage_roi_ui()
        self._update_status_bar(f"已新增手術階段區域: {new_region}")

    def _save_surgery_stage_roi_config(self):
        """儲存手術階段ROI設定到檔案"""
        roi_file = machine_config(
            Path(resource_path("config")),
            "surgery_stage_rois.json",
            getattr(self, "analysis_machine_id", None),
        )
        if not roi_file:
            return

        # 確保目錄存在
        roi_file.parent.mkdir(parents=True, exist_ok=True)

        # 寫回原始結構：依機型的區域（例如 AS）只更新目前機型那一筆
        raw = getattr(self, "_surgery_stage_roi_raw", None)
        raw = dict(raw) if isinstance(raw, dict) else {}
        machine_id = getattr(self, "analysis_machine_id", None)
        try:
            for region, box in self.surgery_stage_roi_dict.items():
                update_stage_roi(raw, region, box, machine_id)
            self._surgery_stage_roi_raw = raw
            with open(roi_file, "w", encoding="utf-8") as f:
                json.dump(raw, f, indent=2, ensure_ascii=False)
            print(f"手術階段ROI設定已儲存至 {roi_file}")
            self._update_status_bar("手術階段ROI設定已儲存")
        except Exception as e:
            print(f"儲存手術階段ROI設定失敗: {e}")
            self._update_status_bar(f"儲存手術階段ROI設定失敗: {e}")

    def _load_surgery_stage_roi_config(self):
        """載入手術階段ROI設定"""
        roi_file = machine_config(
            Path(resource_path("config")),
            "surgery_stage_rois.json",
            getattr(self, "analysis_machine_id", None),
        )

        try:
            if roi_file.exists():
                with open(roi_file, "r", encoding="utf-8") as f:
                    self._surgery_stage_roi_raw = json.load(f)
                # 依機型的區域只顯示目前影片機型的框
                self.surgery_stage_roi_dict = resolve_stage_rois(
                    self._surgery_stage_roi_raw,
                    getattr(self, "analysis_machine_id", None),
                )
                print(f"已載入手術階段ROI設定: {self.surgery_stage_roi_dict}")
            else:
                print("手術階段ROI設定檔不存在，將建立預設配置")
                # 如果檔案不存在，建立一個預設配置
                self.surgery_stage_roi_dict = {
                    "手術開始": [100, 100, 300, 200],
                    "切口階段": [400, 100, 600, 200],
                    "縫合階段": [700, 100, 900, 200],
                }
        except Exception as e:
            print(f"載入手術階段ROI設定失敗: {e}")
            # 載入失敗時使用預設配置
            self.surgery_stage_roi_dict = {
                "手術開始": [100, 100, 300, 200],
                "切口階段": [400, 100, 600, 200],
                "縫合階段": [700, 100, 900, 200],
            }

        # 更新UI（如果已建立）
        if hasattr(self, "surgery_stage_combobox"):
            self._update_surgery_stage_roi_ui()

        print(f"最終手術階段ROI字典: {self.surgery_stage_roi_dict}")

    def _update_surgery_stage_roi_ui(self):
        """更新手術階段ROI UI"""
        if not hasattr(self, "surgery_stage_combobox"):
            return

        # 更新下拉選單選項
        regions = list(self.surgery_stage_roi_dict.keys())
        self.surgery_stage_combobox["values"] = regions

        # 設定當前選中項目
        if self.current_surgery_stage_region in regions:
            self.surgery_stage_combobox.set(self.current_surgery_stage_region)
        elif regions:
            self.current_surgery_stage_region = regions[0]
            self.surgery_stage_combobox.set(regions[0])

        # 更新手術階段ROI座標顯示
        self._update_surgery_stage_roi_fields()

    def _apply_surgery_stage_roi_from_fields(self):
        """把手術階段ROI Spinbox 數值寫回，並立即生效/儲存"""
        if not self.current_surgery_stage_region:
            messagebox.showwarning("警告", "請先選擇手術階段區域")
            return

        x1 = self.surgery_stage_x1_var.get()
        y1 = self.surgery_stage_y1_var.get()
        x2 = self.surgery_stage_x2_var.get()
        y2 = self.surgery_stage_y2_var.get()

        if x1 >= x2 or y1 >= y2:
            messagebox.showwarning("座標錯誤", "x1,y1 必須小於 x2,y2")
            return

        # 更新手術階段ROI座標
        self.surgery_stage_roi_dict[self.current_surgery_stage_region] = [
            x1,
            y1,
            x2,
            y2,
        ]

        # 詢問是否儲存配置
        result = messagebox.askyesno(
            "儲存設定", "手術階段ROI座標已更新，是否儲存到配置檔案？"
        )
        if result:
            self._save_surgery_stage_roi_config()

        # 重新顯示當前幀
        if hasattr(self, "current_frame_idx"):
            self._show_frame(self.current_frame_idx)

        status_msg = f"{self.current_surgery_stage_region} 手術階段ROI 已套用: ({x1},{y1},{x2},{y2})"
        if result:
            status_msg += " (已儲存)"
        else:
            status_msg += " (未儲存)"
        self._update_status_bar(status_msg)

    def _update_surgery_stage_roi_fields(self):
        """將當前選中的手術階段ROI座標反映到4個Spinbox"""
        if (
            not self.current_surgery_stage_region
            or self.current_surgery_stage_region not in self.surgery_stage_roi_dict
        ):
            # 如果沒有選中區域或區域不存在，清空座標
            self.surgery_stage_x1_var.set(0)
            self.surgery_stage_y1_var.set(0)
            self.surgery_stage_x2_var.set(0)
            self.surgery_stage_y2_var.set(0)
            return

        coords = self.surgery_stage_roi_dict[self.current_surgery_stage_region]
        if coords and len(coords) >= 4:
            x1, y1, x2, y2 = map(int, coords)
            self.surgery_stage_x1_var.set(x1)
            self.surgery_stage_y1_var.set(y1)
            self.surgery_stage_x2_var.set(x2)
            self.surgery_stage_y2_var.set(y2)

    def _perform_cache_comparison(self, full_frame_image: Image.Image):
        """Compare only with this frame's recorded template, never the largest ID."""
        region = self.current_surgery_stage_region
        segment = recorded_segment(self.stage_analysis, region, self.current_frame_idx)
        if segment is None:
            message = f"{region} | 此幀沒有此區域分析紀錄"
        else:
            pattern = segment.get("pattern")
            name = segment.get("pattern_name") or self.pattern_name_map.get(
                region, {}
            ).get(str(pattern), str(pattern))
            message = f"{region} | {name}（分析紀錄）"
            if not self.video_playing:
                try:
                    if self._reference_checker is None:
                        cache_root = Path("data/roi_img_caches")
                        if not cache_root.is_dir():
                            cache_root = Path(resource_path("data/roi_img_caches"))
                        self._reference_checker = ReferenceChecker(
                            Path(resource_path("config")), cache_root
                        )
                    roi = full_frame_image.crop(
                        tuple(self.surgery_stage_roi_dict[region])
                    )
                    result = self._reference_checker.inspect(
                        roi, self.analysis_machine_id, region, pattern
                    )
                    if result["state"] == "match":
                        message += f" | 參照一致 ({result['rmse']:.2f})"
                    elif result["state"] == "different":
                        message += f" | 與參照圖不同 ({result['rmse']:.2f})"
                    else:
                        message += " | 未提供相容參照圖，未比對"
                except (OSError, ValueError, KeyError, TypeError):
                    message += " | 參照圖無法讀取，未比對"
        if self.status_var.get() != message:
            self._update_status_bar(message)


if __name__ == "__main__":
    root = tk.Tk()
    app = VideoAnnotator(root)
    root.mainloop()
