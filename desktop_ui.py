import tkinter as tk
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from main import (
    ABS_SCREENSHOT_DIR,
    NUMBER_WORDS,
    draw_notice,
    draw_word_banner,
    fallback_screenshot,
    get_hand_color,
    open_camera,
    push_history,
    reset_hold,
    reset_stable_label,
    set_notice,
    track_hold,
    update_stable_label,
    wait_for_camera_frame,
)
from modules.face_analyzer import FaceAnalyzer
from modules.face_detector import FaceDetector
from modules.face_liveness import FaceLivenessTracker
from modules.finger_counter import FingerCounter
from modules.gesture_classifier import GestureClassifier
from modules.hand_detector import HandDetector
from modules.system_controller import SystemController
from modules.voice import VoiceSpeaker
from utils.config import (
    ACTION_HOLD_SECONDS,
    CAMERA_RETRY_DELAY,
    CONTROL_DISTANCE_MAX,
    CONTROL_DISTANCE_MIN,
    DETECTION_CONFIDENCE,
    EYE_OPEN_RATIO_THRESHOLD,
    FACE_DETECTION_CONFIDENCE,
    FACE_DIRECTION_OFFSET_THRESHOLD,
    FACE_MESH_DETECTION_CONFIDENCE,
    FACE_MESH_TRACKING_CONFIDENCE,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    GESTURE_HISTORY_SIZE,
    GLASSES_DARK_GAIN_THRESHOLD,
    GLASSES_BRIDGE_EDGE_DENSITY_THRESHOLD,
    GLASSES_DARK_RATIO_THRESHOLD,
    GLASSES_EDGE_GAIN_THRESHOLD,
    GLASSES_EYE_EDGE_DENSITY_THRESHOLD,
    GLASSES_MIN_SCORE,
    LABEL_STABLE_FRAMES,
    LIVE_EYE_DELTA_THRESHOLD,
    LIVE_MATCH_DISTANCE_RATIO,
    LIVE_MAX_MISSING_FRAMES,
    LIVE_MIN_FRAMES,
    LIVE_MOTION_THRESHOLD,
    LIVE_MOUTH_DELTA_THRESHOLD,
    MAX_FACES,
    MAX_FRAME_READ_FAILURES,
    MAX_HANDS,
    MODE_SWITCH_HOLD_SECONDS,
    MOUSE_CLICK_COOLDOWN,
    MOUSE_SCROLL_SCALE,
    MOUSE_SMOOTHING,
    TEETH_BRIGHT_RATIO_THRESHOLD,
    TEETH_OPEN_RATIO_THRESHOLD,
    TRACKING_CONFIDENCE,
)

APP_BG = "#0A1222"
SURFACE_BG = "#101A2D"
CARD_BG = "#15233A"
CARD_BORDER = "#28425F"
PREVIEW_BG = "#050B16"
TEXT_PRIMARY = "#E6F3FF"
TEXT_SECONDARY = "#99AFC7"
ACCENT = "#7DD3FC"
ACCENT_SOFT = "#38BDF8"
SUCCESS = "#86EFAC"
WARNING = "#FDE047"
DANGER = "#FCA5A5"


@dataclass
class VisionSettings:
    hand_detection: bool = True
    face_detection: bool = True
    face_mesh: bool = True
    live_face_filter: bool = True
    voice_feedback: bool = True
    left_hand_shortcuts: bool = True


class DesktopVisionEngine:
    def __init__(self):
        self.controller = SystemController(ABS_SCREENSHOT_DIR)
        self.hand_detector = HandDetector(
            max_hands=MAX_HANDS,
            detection_confidence=DETECTION_CONFIDENCE,
            tracking_confidence=TRACKING_CONFIDENCE,
        )
        self.face_detector = FaceDetector(
            detection_confidence=FACE_DETECTION_CONFIDENCE,
            max_faces=MAX_FACES,
        )
        self.face_analyzer = FaceAnalyzer(
            max_faces=MAX_FACES,
            detection_confidence=FACE_MESH_DETECTION_CONFIDENCE,
            tracking_confidence=FACE_MESH_TRACKING_CONFIDENCE,
            eye_open_ratio_threshold=EYE_OPEN_RATIO_THRESHOLD,
            face_direction_offset_threshold=FACE_DIRECTION_OFFSET_THRESHOLD,
            teeth_open_ratio_threshold=TEETH_OPEN_RATIO_THRESHOLD,
            teeth_bright_ratio_threshold=TEETH_BRIGHT_RATIO_THRESHOLD,
            glasses_eye_edge_density_threshold=GLASSES_EYE_EDGE_DENSITY_THRESHOLD,
            glasses_bridge_edge_density_threshold=GLASSES_BRIDGE_EDGE_DENSITY_THRESHOLD,
            glasses_dark_ratio_threshold=GLASSES_DARK_RATIO_THRESHOLD,
            glasses_edge_gain_threshold=GLASSES_EDGE_GAIN_THRESHOLD,
            glasses_dark_gain_threshold=GLASSES_DARK_GAIN_THRESHOLD,
            glasses_min_score=GLASSES_MIN_SCORE,
        )
        self.face_liveness = FaceLivenessTracker(
            min_frames=LIVE_MIN_FRAMES,
            max_missing_frames=LIVE_MAX_MISSING_FRAMES,
            match_distance_ratio=LIVE_MATCH_DISTANCE_RATIO,
            motion_threshold=LIVE_MOTION_THRESHOLD,
            eye_delta_threshold=LIVE_EYE_DELTA_THRESHOLD,
            mouth_delta_threshold=LIVE_MOUTH_DELTA_THRESHOLD,
        )

        self.history = deque(maxlen=GESTURE_HISTORY_SIZE)
        self.notice_state = {"text": "", "until": 0.0}
        self.mode_hold = {"candidate": None, "start": None}
        self.action_hold = {"candidate": None, "start": None}
        self.stable_labels = {
            "count": {"candidate": None, "frames": 0, "stable": None},
            "gesture": {"candidate": None, "frames": 0, "stable": None},
            "word": {"candidate": None, "frames": 0, "stable": None},
        }
        self.feature_flags = {
            "volume": True,
            "brightness": True,
            "mouse": True,
            "screenshot": True,
        }
        self.last_announced = {"count": None, "word": None}
        self.current_mode = "gesture"
        self.draw_canvas = None
        self.previous_draw_point = None
        self.mouse_scroll_anchor = None
        self.last_click_time = 0.0
        self.screenshot_armed = True
        self.voice_enabled = True
        self.voice_error = None
        self.speaker = None
        self._init_voice()

    def _init_voice(self):
        try:
            self.speaker = VoiceSpeaker()
            self.voice_error = None
        except Exception as error:
            self.speaker = None
            self.voice_error = str(error)
            self.voice_enabled = False

    def set_voice_enabled(self, enabled):
        self.voice_enabled = bool(enabled)
        if self.voice_enabled and self.speaker is None:
            self._init_voice()

        if self.voice_enabled and self.speaker is None:
            self.voice_enabled = False
            return self.voice_error or "Voice backend is unavailable."

        return None

    def _speak(self, text, interrupt=True):
        if self.voice_enabled and self.speaker is not None:
            self.speaker.speak(text, interrupt=interrupt)

    def _reset_mode_state(self):
        self.previous_draw_point = None
        self.mouse_scroll_anchor = None
        self.screenshot_armed = True
        self.last_announced["count"] = None
        self.last_announced["word"] = None
        reset_stable_label(self.stable_labels["count"])
        reset_stable_label(self.stable_labels["gesture"])
        reset_stable_label(self.stable_labels["word"])
        reset_hold(self.mode_hold)
        reset_hold(self.action_hold)

    def set_mode(self, mode_key, source="Mode"):
        if mode_key not in GestureClassifier.MODE_LABELS:
            return

        if self.current_mode == mode_key:
            set_notice(self.notice_state, f"{GestureClassifier.MODE_LABELS[mode_key]} ready")
            return

        self.current_mode = mode_key
        self._reset_mode_state()
        label = GestureClassifier.MODE_LABELS[mode_key]
        push_history(self.history, f"{source}: {label}")
        set_notice(self.notice_state, f"Mode: {label}")
        self._speak(label, interrupt=True)

    def clear_canvas(self):
        if self.draw_canvas is not None and np.count_nonzero(self.draw_canvas) > 0:
            self.draw_canvas[:] = 0
            push_history(self.history, "Canvas cleared")
            set_notice(self.notice_state, "Canvas cleared")

    def save_snapshot(self, frame):
        if frame is None:
            raise RuntimeError("No preview frame is available yet.")

        file_path = fallback_screenshot(frame)
        file_name = file_path.split("/")[-1]
        push_history(self.history, f"Snapshot {file_name}")
        set_notice(self.notice_state, f"Saved {file_name}", duration=4.0)
        return file_path

    def _face_summary_lines(self, faces):
        lines = []
        for index, face in enumerate(faces, start=1):
            if face.get("analyzed"):
                prefix = face.get("live_status", "Face")
                lines.append(f"{prefix} {index}: {face['glasses_status']} | {face['eye_status']}")
                lines.append(f"{prefix} {index}: {face['direction_status']} | {face['teeth_status']}")
            else:
                lines.append(f"Face {index}: Analyzing details...")
        return lines

    def _draw_face_overlays(self, frame, faces, show_mesh):
        if show_mesh and faces:
            self.face_analyzer.draw_face_meshes(frame, faces)

        for index, face in enumerate(faces, start=1):
            x1, y1, x2, y2 = face["bbox"]
            color = (150, 225, 255) if face.get("live_confirmed", True) else (180, 180, 180)
            if not show_mesh:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            title = f"{face.get('live_status', 'Face')} {index}"
            score = face.get("score")
            if score is not None:
                title = f"{title} | {int(score * 100)}%"

            cv2.putText(
                frame,
                title,
                (x1, max(26, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
            )

    def _draw_preview_badges(self, frame, action_text, control_info, hold_items):
        overlay = frame.copy()
        left = 18
        top = 18
        width = min(420, frame.shape[1] - 36)
        height = 70 + (22 if control_info else 0) + (22 * len(hold_items))

        cv2.rectangle(overlay, (left, top), (left + width, top + height), (10, 20, 34), cv2.FILLED)
        cv2.addWeighted(overlay, 0.38, frame, 0.62, 0, frame)
        cv2.rectangle(frame, (left, top), (left + width, top + height), (60, 90, 120), 1)

        cv2.putText(
            frame,
            f"Mode: {GestureClassifier.MODE_LABELS[self.current_mode]}",
            (left + 14, top + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            action_text[:52],
            (left + 14, top + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (120, 220, 255),
            1,
        )

        row_y = top + 78
        if control_info:
            cv2.putText(
                frame,
                control_info,
                (left + 14, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (140, 255, 180),
                1,
            )
            row_y += 22

        for hold_line in hold_items:
            cv2.putText(
                frame,
                hold_line,
                (left + 14, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 210, 110),
                1,
            )
            row_y += 22

    def process_frame(self, frame, settings):
        self.voice_enabled = settings.voice_feedback and self.speaker is not None

        frame = cv2.flip(frame, 1)
        if self.draw_canvas is None or self.draw_canvas.shape != frame.shape:
            self.draw_canvas = np.zeros_like(frame)

        display_faces = []
        pending_faces = []
        face_summaries = []
        if settings.face_detection:
            _, faces = self.face_detector.find_faces(frame, draw=False)
            analyzed_faces = self.face_analyzer.analyze_faces(frame, detected_faces=faces)
            tracked_faces = self.face_liveness.update(analyzed_faces)

            if settings.live_face_filter:
                display_faces = [face for face in tracked_faces if face.get("live_confirmed")]
                pending_faces = [face for face in tracked_faces if not face.get("live_confirmed")]
            else:
                for face in tracked_faces:
                    shown_face = dict(face)
                    shown_face["live_confirmed"] = True
                    shown_face["live_status"] = "Face"
                    display_faces.append(shown_face)

            self._draw_face_overlays(frame, display_faces, settings.face_mesh)
            face_summaries = self._face_summary_lines(display_faces)
        else:
            self.face_liveness.update([])

        hands = []
        if settings.hand_detection:
            frame, hands = self.hand_detector.find_hands(frame, draw=True)

        analyses = [FingerCounter.analyze_hand(hand) for hand in hands]
        analyses.sort(key=lambda item: item["bbox"][0])
        for analysis in analyses:
            analysis["gesture"] = GestureClassifier.classify_gesture(analysis)

        hand_summaries = []
        for analysis in analyses:
            hand_summaries.append(
                f"{analysis['label']}: {analysis['count']} | {analysis['gesture']}"
            )
            x1, y1, _, _ = analysis["bbox"]
            cv2.putText(
                frame,
                f"{analysis['label']} Hand: {analysis['count']} | {analysis['gesture']}",
                (x1, max(30, y1 - 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                get_hand_color(analysis["label"]),
                2,
            )

        left_hand = next((hand for hand in analyses if hand["label"] == "Left"), None)
        right_hand = next((hand for hand in analyses if hand["label"] == "Right"), None)
        active_hand = right_hand or left_hand

        action_text = "Show a hand to start"
        if not settings.hand_detection:
            action_text = "Enable hand detection from the sidebar"
        if pending_faces and not display_faces and settings.face_detection and settings.live_face_filter:
            action_text = "Blink or move face for live detection"

        hold_items = []
        control_text = ""
        sign_banner = None

        candidate_mode = None
        if settings.hand_detection and settings.left_hand_shortcuts and left_hand:
            candidate_mode = GestureClassifier.mode_from_left_hand(left_hand)

        if candidate_mode and candidate_mode != self.current_mode:
            progress, triggered = track_hold(self.mode_hold, candidate_mode, MODE_SWITCH_HOLD_SECONDS)
            hold_items.append(
                f"Switch -> {GestureClassifier.MODE_LABELS[candidate_mode]} ({int(progress * 100)}%)"
            )
            if triggered:
                self.set_mode(candidate_mode, source="Gesture")
        else:
            reset_hold(self.mode_hold)

        if candidate_mode and candidate_mode != self.current_mode and right_hand is None:
            active_hand = None

        if self.current_mode != "screenshot":
            reset_hold(self.action_hold)

        if self.current_mode != "draw":
            self.previous_draw_point = None

        if self.current_mode != "sign":
            reset_stable_label(self.stable_labels["word"])

        if active_hand:
            gesture_name = active_hand["gesture"]

            if self.current_mode == "gesture":
                stable_gesture = update_stable_label(
                    self.stable_labels["gesture"],
                    gesture_name,
                    stable_frames=LABEL_STABLE_FRAMES,
                )
                stable_count = update_stable_label(
                    self.stable_labels["count"],
                    active_hand["count"],
                    stable_frames=LABEL_STABLE_FRAMES,
                )
                display_gesture = stable_gesture or gesture_name
                display_count = stable_count if stable_count is not None else active_hand["count"]
                action_text = f"Count: {display_count} | Gesture: {display_gesture}"

                if stable_count is not None and stable_count != self.last_announced["count"]:
                    push_history(self.history, f"Count {stable_count}")
                    self.last_announced["count"] = stable_count
                    self._speak(NUMBER_WORDS.get(stable_count, str(stable_count)), interrupt=True)

            elif self.current_mode == "sign":
                word_candidate = GestureClassifier.classify_word_gesture(active_hand)
                stable_word = update_stable_label(
                    self.stable_labels["word"],
                    word_candidate,
                    stable_frames=LABEL_STABLE_FRAMES,
                )
                sign_banner = stable_word or word_candidate
                action_text = f"Word: {sign_banner or 'No word matched'}"

                if stable_word and stable_word != self.last_announced["word"]:
                    push_history(self.history, f"Word {stable_word}")
                    self.last_announced["word"] = stable_word
                elif word_candidate is None:
                    self.last_announced["word"] = None

            elif self.current_mode == "volume":
                action_text = "Pinch thumb + index to control volume"
                if self.feature_flags["volume"]:
                    try:
                        distance_ratio = active_hand["pinch_distance"] / active_hand["palm_width"]
                        control_ratio = self.controller.ratio_from_distance(
                            distance_ratio,
                            CONTROL_DISTANCE_MIN,
                            CONTROL_DISTANCE_MAX,
                        )
                        volume = self.controller.set_volume(control_ratio)
                        if volume is not None:
                            control_text = f"Volume: {volume}%"
                            action_text = f"Volume set to {volume}%"
                    except Exception as error:
                        self.feature_flags["volume"] = False
                        set_notice(self.notice_state, f"Volume blocked: {error}", duration=4.0)

            elif self.current_mode == "brightness":
                action_text = "Spread thumb + middle finger to set brightness"
                if self.feature_flags["brightness"]:
                    try:
                        distance_ratio = active_hand["thumb_middle_distance"] / active_hand["palm_width"]
                        control_ratio = self.controller.ratio_from_distance(
                            distance_ratio,
                            CONTROL_DISTANCE_MIN,
                            CONTROL_DISTANCE_MAX,
                        )
                        brightness = self.controller.set_brightness(control_ratio)
                        if brightness is not None:
                            control_text = f"Brightness: {brightness}%"
                            action_text = f"Brightness set to {brightness}%"
                    except Exception as error:
                        self.feature_flags["brightness"] = False
                        set_notice(self.notice_state, f"Brightness blocked: {error}", duration=4.0)

            elif self.current_mode == "mouse":
                action_text = "Point to move, pinch to click, victory to scroll"
                if self.feature_flags["mouse"]:
                    try:
                        if active_hand["fingers"]["index"]:
                            cursor_position = self.controller.move_mouse(
                                active_hand["index_tip"][0] / frame.shape[1],
                                active_hand["index_tip"][1] / frame.shape[0],
                                smoothing=MOUSE_SMOOTHING,
                            )
                            if cursor_position:
                                control_text = f"Cursor: {cursor_position[0]}, {cursor_position[1]}"
                                action_text = control_text

                        pinch_ratio = active_hand["pinch_distance"] / active_hand["palm_width"]
                        if pinch_ratio < 0.45 and (cv2.getTickCount() / cv2.getTickFrequency() - self.last_click_time) > MOUSE_CLICK_COOLDOWN:
                            self.controller.click_mouse()
                            self.last_click_time = cv2.getTickCount() / cv2.getTickFrequency()
                            push_history(self.history, "Mouse click")
                            set_notice(self.notice_state, "Mouse click")

                        if gesture_name in ("Peace", "Two"):
                            scroll_y = (active_hand["index_tip"][1] + active_hand["middle_tip"][1]) / 2
                            if self.mouse_scroll_anchor is None:
                                self.mouse_scroll_anchor = scroll_y
                            delta = self.mouse_scroll_anchor - scroll_y
                            if abs(delta) > 14:
                                self.controller.scroll(int(delta * MOUSE_SCROLL_SCALE))
                                self.mouse_scroll_anchor = scroll_y
                                control_text = "Scroll active"
                                action_text = "Scrolling with victory gesture"
                        else:
                            self.mouse_scroll_anchor = None
                    except Exception as error:
                        self.feature_flags["mouse"] = False
                        set_notice(self.notice_state, f"Mouse blocked: {error}", duration=4.0)

            elif self.current_mode == "draw":
                action_text = "Move index finger to draw. Make fist to clear."
                if gesture_name == "Fist":
                    if np.count_nonzero(self.draw_canvas) > 0:
                        self.draw_canvas[:] = 0
                        push_history(self.history, "Canvas cleared")
                    self.previous_draw_point = None
                elif active_hand["fingers"]["index"]:
                    point = active_hand["index_tip"]
                    if self.previous_draw_point is not None:
                        cv2.line(
                            self.draw_canvas,
                            self.previous_draw_point,
                            point,
                            get_hand_color(active_hand["label"]),
                            6,
                        )
                    self.previous_draw_point = point
                    control_text = "Air draw active"
                else:
                    self.previous_draw_point = None

                frame = cv2.addWeighted(frame, 1.0, self.draw_canvas, 0.9, 0)

            elif self.current_mode == "screenshot":
                action_text = "Hold open palm for 2 seconds to capture"
                if gesture_name == "Open Palm":
                    if self.screenshot_armed:
                        progress, triggered = track_hold(self.action_hold, "screenshot", ACTION_HOLD_SECONDS)
                        hold_items.append(f"Screenshot countdown ({int(progress * 100)}%)")
                        if triggered:
                            self.screenshot_armed = False
                            reset_hold(self.action_hold)
                            screenshot_kind = "screen"
                            try:
                                screenshot_path = self.controller.take_screenshot()
                            except Exception as error:
                                screenshot_kind = "camera frame"
                                screenshot_path = fallback_screenshot(frame)
                                set_notice(
                                    self.notice_state,
                                    f"Screen capture blocked, saved {screenshot_path.split('/')[-1]}",
                                    duration=4.0,
                                )
                                print(f"Screenshot fallback used: {error}")
                                print(f"Fallback image saved to: {screenshot_path}")

                            file_name = screenshot_path.split("/")[-1]
                            push_history(self.history, f"Screenshot {file_name}")
                            if screenshot_kind == "screen":
                                set_notice(self.notice_state, f"Saved {file_name}", duration=4.0)
                                print(f"Screenshot saved to: {screenshot_path}")
                            self._speak("Screenshot saved", interrupt=True)
                    else:
                        action_text = "Release palm, then show it again for next screenshot"
                else:
                    self.screenshot_armed = True
                    reset_hold(self.action_hold)

        else:
            self.last_announced["count"] = None
            self.last_announced["word"] = None
            reset_stable_label(self.stable_labels["count"])
            reset_stable_label(self.stable_labels["gesture"])
            reset_stable_label(self.stable_labels["word"])
            self.mouse_scroll_anchor = None
            self.screenshot_armed = True
            action_text = "Show a hand to control the current mode"

        if self.current_mode != "draw" and np.count_nonzero(self.draw_canvas) > 0:
            frame = cv2.addWeighted(frame, 1.0, self.draw_canvas, 0.4, 0)

        self._draw_preview_badges(frame, action_text, control_text, hold_items)
        draw_notice(frame, self.notice_state)
        draw_word_banner(frame, sign_banner)

        notice_text = ""
        if self.notice_state["text"] and self.notice_state["until"] >= cv2.getTickCount() / cv2.getTickFrequency():
            notice_text = self.notice_state["text"]

        return frame, {
            "mode_key": self.current_mode,
            "mode_name": GestureClassifier.MODE_LABELS[self.current_mode],
            "action_text": action_text,
            "face_count": len(display_faces),
            "hand_count": len(analyses),
            "face_summaries": face_summaries,
            "hand_summaries": hand_summaries,
            "control_text": control_text,
            "hold_items": hold_items,
            "notice_text": notice_text,
            "sign_banner": sign_banner,
            "activity": list(self.history),
            "voice_status": self._voice_status(),
        }

    def _voice_status(self):
        if self.voice_enabled and self.speaker is not None:
            return "On"
        if self.voice_error:
            return f"Unavailable ({self.voice_error})"
        return "Off"


class DesktopGestureApp:
    PREVIEW_WIDTH = 960
    PREVIEW_HEIGHT = 600
    MODE_ORDER = (
        "gesture",
        "sign",
        "draw",
        "screenshot",
        "volume",
        "brightness",
        "mouse",
    )

    def __init__(self, root):
        self.root = root
        self.root.title("Hand Gesture System Desktop UI")
        self.root.configure(bg=APP_BG)
        self.root.geometry("1520x920")
        self.root.minsize(1360, 820)

        self.engine = DesktopVisionEngine()
        self.cap = None
        self.running = False
        self.after_id = None
        self.read_failures = 0
        self.preview_image = None
        self.last_preview_frame = None

        self.camera_state_var = tk.StringVar(value="Camera idle")
        self.mode_var = tk.StringVar(value=GestureClassifier.MODE_LABELS[self.engine.current_mode])
        self.action_var = tk.StringVar(value="Start the camera to begin.")
        self.face_count_var = tk.StringVar(value="0")
        self.hand_count_var = tk.StringVar(value="0")
        self.voice_var = tk.StringVar(value=self.engine._voice_status())
        self.face_details_var = tk.StringVar(value="No face data yet.")
        self.hand_details_var = tk.StringVar(value="No hand data yet.")
        self.control_var = tk.StringVar(value="No active control yet.")
        self.activity_var = tk.StringVar(value="No recent activity.")
        self.footer_var = tk.StringVar(value="The desktop UI keeps your camera preview and controls in one place.")

        self.hand_detection_var = tk.BooleanVar(value=True)
        self.face_detection_var = tk.BooleanVar(value=True)
        self.face_mesh_var = tk.BooleanVar(value=True)
        self.live_filter_var = tk.BooleanVar(value=True)
        self.voice_feedback_var = tk.BooleanVar(value=self.engine.speaker is not None)
        self.left_shortcuts_var = tk.BooleanVar(value=True)

        self.mode_buttons = {}

        self._build_ui()
        self._refresh_mode_buttons(self.engine.current_mode)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        header = tk.Frame(self.root, bg=APP_BG, padx=24, pady=18)
        header.grid(row=0, column=0, columnspan=3, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        title = tk.Label(
            header,
            text="Hand Gesture Control Studio",
            bg=APP_BG,
            fg=TEXT_PRIMARY,
            font=("Helvetica", 24, "bold"),
        )
        title.grid(row=0, column=0, sticky="w")

        subtitle = tk.Label(
            header,
            text="Desktop controls for hand tracking, face analysis, gesture words, screenshots, and system actions.",
            bg=APP_BG,
            fg=TEXT_SECONDARY,
            font=("Helvetica", 11),
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(4, 0))

        camera_chip = tk.Label(
            header,
            textvariable=self.camera_state_var,
            bg=CARD_BG,
            fg=ACCENT,
            padx=14,
            pady=8,
            font=("Helvetica", 10, "bold"),
            relief="solid",
            borderwidth=1,
        )
        camera_chip.grid(row=0, column=1, rowspan=2, sticky="e")

        sidebar = tk.Frame(self.root, bg=APP_BG, padx=20, pady=10)
        sidebar.grid(row=1, column=0, sticky="nsw")

        preview_column = tk.Frame(self.root, bg=APP_BG, padx=6, pady=10)
        preview_column.grid(row=1, column=1, sticky="nsew")
        preview_column.grid_rowconfigure(0, weight=1)
        preview_column.grid_columnconfigure(0, weight=1)

        info_column = tk.Frame(self.root, bg=APP_BG, padx=14, pady=10)
        info_column.grid(row=1, column=2, sticky="nse")

        self._build_sidebar(sidebar)
        self._build_preview(preview_column)
        self._build_info_column(info_column)

    def _section(self, parent, title, subtitle=None):
        frame = tk.Frame(parent, bg=SURFACE_BG, padx=14, pady=14, highlightbackground=CARD_BORDER, highlightthickness=1)
        title_label = tk.Label(
            frame,
            text=title,
            bg=SURFACE_BG,
            fg=TEXT_PRIMARY,
            anchor="w",
            font=("Helvetica", 13, "bold"),
        )
        title_label.pack(anchor="w")

        if subtitle:
            subtitle_label = tk.Label(
                frame,
                text=subtitle,
                bg=SURFACE_BG,
                fg=TEXT_SECONDARY,
                justify="left",
                wraplength=260,
                anchor="w",
                font=("Helvetica", 10),
            )
            subtitle_label.pack(anchor="w", pady=(3, 10))

        return frame

    def _button(self, parent, text, command, *, accent=False, width=18):
        button = tk.Button(
            parent,
            text=text,
            command=command,
            width=width,
            bg=ACCENT_SOFT if accent else CARD_BG,
            fg=APP_BG if accent else TEXT_PRIMARY,
            activebackground=ACCENT if accent else "#1C3150",
            activeforeground=APP_BG if accent else TEXT_PRIMARY,
            relief="flat",
            bd=0,
            padx=10,
            pady=9,
            cursor="hand2",
            font=("Helvetica", 10, "bold"),
        )
        return button

    def _build_sidebar(self, parent):
        controls = self._section(
            parent,
            "Camera Controls",
            "Run the webcam preview here without replacing your original OpenCV window app.",
        )
        controls.pack(fill="x", pady=(0, 14))

        self._button(controls, "Start Camera", self.start_camera, accent=True).pack(fill="x")
        self._button(controls, "Stop Camera", self.stop_camera).pack(fill="x", pady=(10, 0))
        self._button(controls, "Save Snapshot", self.save_snapshot).pack(fill="x", pady=(10, 0))
        self._button(controls, "Clear Draw Canvas", self.clear_canvas).pack(fill="x", pady=(10, 0))

        modes = self._section(
            parent,
            "Modes",
            "Use the buttons for direct control, or keep left-hand shortcuts enabled inside the preview.",
        )
        modes.pack(fill="x", pady=(0, 14))

        grid = tk.Frame(modes, bg=SURFACE_BG)
        grid.pack(fill="x")
        for column in range(2):
            grid.grid_columnconfigure(column, weight=1)

        for index, mode_key in enumerate(self.MODE_ORDER):
            button = self._button(
                grid,
                GestureClassifier.MODE_LABELS[mode_key],
                lambda selected=mode_key: self.set_mode(selected),
                width=16,
            )
            row = index // 2
            column = index % 2
            button.grid(row=row, column=column, sticky="ew", padx=(0 if column == 0 else 8, 0), pady=(0, 8))
            self.mode_buttons[mode_key] = button

        toggles = self._section(
            parent,
            "Live Options",
            "These switches only affect the desktop UI view. Your existing `main.py` behavior stays separate.",
        )
        toggles.pack(fill="x")

        for label, variable, command in (
            ("Hand Detection", self.hand_detection_var, self._refresh_footer),
            ("Face Detection", self.face_detection_var, self._refresh_footer),
            ("Face Mesh", self.face_mesh_var, self._refresh_footer),
            ("Live Face Filter", self.live_filter_var, self._refresh_footer),
            ("Voice Feedback", self.voice_feedback_var, self._toggle_voice),
            ("Left-hand Shortcuts", self.left_shortcuts_var, self._refresh_footer),
        ):
            checkbox = tk.Checkbutton(
                toggles,
                text=label,
                variable=variable,
                command=command,
                bg=SURFACE_BG,
                fg=TEXT_PRIMARY,
                selectcolor=CARD_BG,
                activebackground=SURFACE_BG,
                activeforeground=TEXT_PRIMARY,
                anchor="w",
                font=("Helvetica", 10),
                highlightthickness=0,
            )
            checkbox.pack(fill="x", pady=2)

    def _build_preview(self, parent):
        preview_card = self._section(
            parent,
            "Live Preview",
            "Hand labels, face mesh, notices, and gesture words stay on the camera view while the detailed status stays in the side panels.",
        )
        preview_card.grid(row=0, column=0, sticky="nsew")
        preview_card.grid_rowconfigure(1, weight=1)
        preview_card.grid_columnconfigure(0, weight=1)

        self.preview_label = tk.Label(
            preview_card,
            text="Camera idle\n\nPress Start Camera to launch the desktop UI preview.",
            justify="center",
            bg=PREVIEW_BG,
            fg=TEXT_SECONDARY,
            font=("Helvetica", 16),
            width=80,
            height=30,
        )
        self.preview_label.grid(row=1, column=0, sticky="nsew")

        footer = tk.Label(
            preview_card,
            textvariable=self.footer_var,
            bg=SURFACE_BG,
            fg=ACCENT,
            justify="left",
            anchor="w",
            wraplength=980,
            font=("Helvetica", 10, "bold"),
        )
        footer.grid(row=2, column=0, sticky="ew", pady=(12, 0))

    def _build_info_column(self, parent):
        session = self._section(parent, "Session")
        session.pack(fill="x", pady=(0, 14))
        self._info_row(session, "Mode", self.mode_var)
        self._info_row(session, "Action", self.action_var, wrap=280)
        self._info_row(session, "Faces", self.face_count_var)
        self._info_row(session, "Hands", self.hand_count_var)
        self._info_row(session, "Voice", self.voice_var, wrap=280)

        controls = self._section(parent, "Control Feedback")
        controls.pack(fill="x", pady=(0, 14))
        tk.Label(
            controls,
            textvariable=self.control_var,
            bg=SURFACE_BG,
            fg=ACCENT,
            justify="left",
            anchor="w",
            wraplength=300,
            font=("Helvetica", 10),
        ).pack(fill="x")

        faces = self._section(parent, "Face Details")
        faces.pack(fill="x", pady=(0, 14))
        tk.Label(
            faces,
            textvariable=self.face_details_var,
            bg=SURFACE_BG,
            fg=TEXT_PRIMARY,
            justify="left",
            anchor="w",
            wraplength=300,
            font=("Helvetica", 10),
        ).pack(fill="x")

        hands = self._section(parent, "Hand Details")
        hands.pack(fill="x", pady=(0, 14))
        tk.Label(
            hands,
            textvariable=self.hand_details_var,
            bg=SURFACE_BG,
            fg=TEXT_PRIMARY,
            justify="left",
            anchor="w",
            wraplength=300,
            font=("Helvetica", 10),
        ).pack(fill="x")

        activity = self._section(parent, "Recent Activity")
        activity.pack(fill="both", expand=True)
        tk.Label(
            activity,
            textvariable=self.activity_var,
            bg=SURFACE_BG,
            fg=TEXT_SECONDARY,
            justify="left",
            anchor="nw",
            wraplength=300,
            font=("Helvetica", 10),
        ).pack(fill="both", expand=True)

    def _info_row(self, parent, label, variable, wrap=160):
        row = tk.Frame(parent, bg=SURFACE_BG)
        row.pack(fill="x", pady=2)

        key = tk.Label(
            row,
            text=f"{label}:",
            bg=SURFACE_BG,
            fg=TEXT_SECONDARY,
            width=8,
            anchor="w",
            font=("Helvetica", 10, "bold"),
        )
        key.pack(side="left")

        value = tk.Label(
            row,
            textvariable=variable,
            bg=SURFACE_BG,
            fg=TEXT_PRIMARY,
            anchor="w",
            justify="left",
            wraplength=wrap,
            font=("Helvetica", 10),
        )
        value.pack(side="left", fill="x", expand=True)

    def _settings(self):
        return VisionSettings(
            hand_detection=self.hand_detection_var.get(),
            face_detection=self.face_detection_var.get(),
            face_mesh=self.face_mesh_var.get(),
            live_face_filter=self.live_filter_var.get(),
            voice_feedback=self.voice_feedback_var.get(),
            left_hand_shortcuts=self.left_shortcuts_var.get(),
        )

    def _toggle_voice(self):
        error = self.engine.set_voice_enabled(self.voice_feedback_var.get())
        if error:
            self.voice_feedback_var.set(False)
            self.footer_var.set(f"Voice feedback is unavailable: {error}")
        else:
            state = "Voice feedback enabled." if self.voice_feedback_var.get() else "Voice feedback muted for the desktop UI."
            self.footer_var.set(state)
        self.voice_var.set(self.engine._voice_status())

    def _refresh_footer(self):
        if not self.running:
            self.footer_var.set("The desktop UI keeps your camera preview and controls in one place.")

    def _refresh_mode_buttons(self, active_mode):
        for mode_key, button in self.mode_buttons.items():
            is_active = mode_key == active_mode
            button.configure(
                bg=ACCENT if is_active else CARD_BG,
                fg=APP_BG if is_active else TEXT_PRIMARY,
                activebackground=ACCENT if is_active else "#1C3150",
                activeforeground=APP_BG if is_active else TEXT_PRIMARY,
            )

    def set_mode(self, mode_key):
        self.engine.set_mode(mode_key, source="Panel")
        self.mode_var.set(GestureClassifier.MODE_LABELS[self.engine.current_mode])
        self._refresh_mode_buttons(self.engine.current_mode)
        self.footer_var.set(f"Manual mode selected: {GestureClassifier.MODE_LABELS[self.engine.current_mode]}")

    def start_camera(self):
        if self.running:
            self.footer_var.set("Camera is already running in the desktop UI.")
            return

        try:
            self.cap = open_camera()
            first_frame = wait_for_camera_frame(self.cap)
        except Exception as error:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.camera_state_var.set("Camera error")
            self.footer_var.set(str(error))
            return

        self.running = True
        self.read_failures = 0
        self.camera_state_var.set("Camera live")
        self.footer_var.set("Camera started. Use the mode buttons or left-hand shortcuts to control the session.")
        self._process_and_render(first_frame)
        self._schedule_next_frame()

    def stop_camera(self):
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.camera_state_var.set("Camera stopped")
        self.preview_label.configure(
            image="",
            text="Camera stopped\n\nPress Start Camera to open the live preview again.",
            bg=PREVIEW_BG,
            fg=TEXT_SECONDARY,
        )
        self.preview_image = None
        self.footer_var.set("Desktop UI stopped. Your original `python3 main.py` workflow is still available.")

    def save_snapshot(self):
        try:
            file_path = self.engine.save_snapshot(self.last_preview_frame)
        except Exception as error:
            self.footer_var.set(str(error))
            return

        self.footer_var.set(f"Snapshot saved to {file_path}")
        self._update_info_panels(
            {
                "mode_key": self.engine.current_mode,
                "mode_name": GestureClassifier.MODE_LABELS[self.engine.current_mode],
                "action_text": self.action_var.get(),
                "face_count": int(self.face_count_var.get()),
                "hand_count": int(self.hand_count_var.get()),
                "face_summaries": self.face_details_var.get().split("\n") if self.face_details_var.get() else [],
                "hand_summaries": self.hand_details_var.get().split("\n") if self.hand_details_var.get() else [],
                "control_text": self.control_var.get(),
                "hold_items": [],
                "notice_text": self.engine.notice_state["text"],
                "sign_banner": "",
                "activity": list(self.engine.history),
                "voice_status": self.engine._voice_status(),
            }
        )

    def clear_canvas(self):
        self.engine.clear_canvas()
        self.footer_var.set("Draw canvas cleared.")

    def _schedule_next_frame(self):
        if self.running:
            self.after_id = self.root.after(15, self._update_loop)

    def _update_loop(self):
        if not self.running or self.cap is None:
            return

        success, frame = self.cap.read()
        if not success or frame is None:
            self.read_failures += 1
            if self.read_failures >= MAX_FRAME_READ_FAILURES:
                self.footer_var.set(
                    "Camera stream stopped unexpectedly. Close other camera apps and start the desktop UI again."
                )
                self.stop_camera()
                return

            self.after_id = self.root.after(int(CAMERA_RETRY_DELAY * 1000), self._update_loop)
            return

        self.read_failures = 0
        self._process_and_render(frame)
        self._schedule_next_frame()

    def _process_and_render(self, frame):
        preview_frame, summary = self.engine.process_frame(frame, self._settings())
        self.last_preview_frame = preview_frame.copy()
        self._update_preview(preview_frame)
        self._update_info_panels(summary)

    def _update_preview(self, frame):
        fitted = self._fit_frame(frame, self.PREVIEW_WIDTH, self.PREVIEW_HEIGHT)
        rgb_frame = cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)
        success, encoded = cv2.imencode(".ppm", rgb_frame)
        if not success:
            self.footer_var.set("Preview encoding failed.")
            return

        self.preview_image = tk.PhotoImage(data=encoded.tobytes(), format="PPM")
        self.preview_label.configure(image=self.preview_image, text="")
        self.preview_label.image = self.preview_image

    def _fit_frame(self, frame, max_width, max_height):
        height, width = frame.shape[:2]
        scale = min(max_width / max(width, 1), max_height / max(height, 1))
        target_width = max(1, int(width * scale))
        target_height = max(1, int(height * scale))
        resized = cv2.resize(frame, (target_width, target_height))

        canvas = np.full((max_height, max_width, 3), (5, 11, 22), dtype=np.uint8)
        y_offset = (max_height - target_height) // 2
        x_offset = (max_width - target_width) // 2
        canvas[y_offset : y_offset + target_height, x_offset : x_offset + target_width] = resized
        return canvas

    def _update_info_panels(self, summary):
        self.mode_var.set(summary["mode_name"])
        self.action_var.set(summary["action_text"])
        self.face_count_var.set(str(summary["face_count"]))
        self.hand_count_var.set(str(summary["hand_count"]))
        self.voice_var.set(summary["voice_status"])

        if summary["face_summaries"]:
            self.face_details_var.set("\n".join(summary["face_summaries"]))
        elif self.face_detection_var.get():
            if self.live_filter_var.get():
                self.face_details_var.set("No live face confirmed yet.")
            else:
                self.face_details_var.set("No face detected yet.")
        else:
            self.face_details_var.set("Face detection is disabled.")

        if summary["hand_summaries"]:
            self.hand_details_var.set("\n".join(summary["hand_summaries"]))
        elif self.hand_detection_var.get():
            self.hand_details_var.set("No hand detected yet.")
        else:
            self.hand_details_var.set("Hand detection is disabled.")

        control_lines = []
        if summary["control_text"]:
            control_lines.append(summary["control_text"])
        control_lines.extend(summary["hold_items"])
        if summary["sign_banner"]:
            control_lines.append(f"Word: {summary['sign_banner']}")
        if summary["notice_text"]:
            control_lines.append(f"Notice: {summary['notice_text']}")
        self.control_var.set("\n".join(control_lines) if control_lines else "No active control yet.")

        if summary["activity"]:
            self.activity_var.set(
                "\n".join(f"{index + 1}. {entry}" for index, entry in enumerate(summary["activity"]))
            )
        else:
            self.activity_var.set("No recent activity.")

        self.footer_var.set(summary["notice_text"] or summary["action_text"])
        self._refresh_mode_buttons(summary["mode_key"])

    def _on_close(self):
        self.stop_camera()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = DesktopGestureApp(root)
    root.mainloop()
    return app


if __name__ == "__main__":
    main()
