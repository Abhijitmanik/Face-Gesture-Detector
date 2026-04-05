import os
import platform
import time
from collections import deque

import cv2
import numpy as np

from modules.finger_counter import FingerCounter
from modules.face_analyzer import FaceAnalyzer
from modules.face_detector import FaceDetector
from modules.face_liveness import FaceLivenessTracker
from modules.gesture_classifier import GestureClassifier
from modules.hand_detector import HandDetector
from modules.system_controller import SystemController
from modules.voice import VoiceSpeaker
from utils.config import (
    ACTION_HOLD_SECONDS,
    CAMERA_INDEX,
    CAMERA_RETRY_DELAY,
    CAMERA_STARTUP_RETRIES,
    CONTROL_DISTANCE_MAX,
    CONTROL_DISTANCE_MIN,
    DETECTION_CONFIDENCE,
    EYE_OPEN_RATIO_THRESHOLD,
    FACE_DIRECTION_OFFSET_THRESHOLD,
    FACE_DETECTION_CONFIDENCE,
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
    MAX_FRAME_READ_FAILURES,
    MAX_FACES,
    MAX_HANDS,
    MODE_SWITCH_HOLD_SECONDS,
    MOUSE_CLICK_COOLDOWN,
    MOUSE_SCROLL_SCALE,
    MOUSE_SMOOTHING,
    SCREENSHOT_DIR,
    TEETH_BRIGHT_RATIO_THRESHOLD,
    TEETH_OPEN_RATIO_THRESHOLD,
    TRACKING_CONFIDENCE,
    WINDOW_NAME,
)

HAND_COLORS = {
    "Left": (0, 200, 255),
    "Right": (255, 140, 0),
}
FACE_BOX_COLOR = (255, 225, 150)
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
ABS_SCREENSHOT_DIR = os.path.join(APP_ROOT, SCREENSHOT_DIR)
NUMBER_WORDS = {
    0: "Zero",
    1: "One",
    2: "Two",
    3: "Three",
    4: "Four",
    5: "Five",
}

def get_hand_color(label):
    return HAND_COLORS.get(label, (255, 255, 255))


def push_history(history, entry):
    if not entry:
        return
    if history and history[0] == entry:
        return
    history.appendleft(entry)


def reset_hold(hold_state):
    hold_state["candidate"] = None
    hold_state["start"] = None


def reset_stable_label(state):
    state["candidate"] = None
    state["frames"] = 0
    state["stable"] = None


def update_stable_label(state, label, stable_frames=LABEL_STABLE_FRAMES):
    if not label:
        reset_stable_label(state)
        return None

    if state["candidate"] == label:
        state["frames"] += 1
    else:
        state["candidate"] = label
        state["frames"] = 1

    if state["frames"] >= stable_frames:
        state["stable"] = label

    return state["stable"]


def track_hold(hold_state, candidate, hold_seconds):
    now = time.time()
    if not candidate:
        reset_hold(hold_state)
        return 0.0, False

    if hold_state["candidate"] != candidate:
        hold_state["candidate"] = candidate
        hold_state["start"] = now
        return 0.0, False

    elapsed = now - hold_state["start"]
    return min(elapsed / hold_seconds, 1.0), elapsed >= hold_seconds


def set_notice(notice_state, text, duration=3.0):
    notice_state["text"] = text
    notice_state["until"] = time.time() + duration


def draw_transparent_panel(frame, top_left, bottom_right, fill_color=(18, 18, 18), alpha=0.42, border_color=(255, 255, 255), border_thickness=1):
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, fill_color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    if border_thickness > 0:
        cv2.rectangle(frame, top_left, bottom_right, border_color, border_thickness)


def fit_text_to_width(text, max_width, font_scale, thickness):
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0] <= max_width:
        return text

    trimmed_text = text
    while trimmed_text:
        candidate = f"{trimmed_text}..."
        if cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0] <= max_width:
            return candidate
        trimmed_text = trimmed_text[:-1]

    return "..."


def draw_bar(frame, top_left, size, ratio, color, label):
    x_pos, y_pos = top_left
    width, height = size
    ratio = max(0.0, min(1.0, ratio))

    cv2.rectangle(frame, (x_pos, y_pos), (x_pos + width, y_pos + height), (70, 70, 70), cv2.FILLED)
    cv2.rectangle(
        frame,
        (x_pos, y_pos),
        (x_pos + int(width * ratio), y_pos + height),
        color,
        cv2.FILLED,
    )
    cv2.rectangle(frame, (x_pos, y_pos), (x_pos + width, y_pos + height), (255, 255, 255), 1)
    cv2.putText(
        frame,
        label,
        (x_pos, y_pos - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )


def build_face_summary_lines(faces):
    summary_lines = []
    for index, face in enumerate(faces, start=1):
        if face.get("analyzed"):
            summary_lines.append(
                f"{face['live_status']} {index}: {face['glasses_status']} | {face['eye_status']}"
            )
            summary_lines.append(
                f"{face['live_status']} {index}: {face['direction_status']} | {face['teeth_status']}"
            )
        else:
            summary_lines.append(f"Face {index}: Detecting live face...")
    return summary_lines


def draw_face_overlays(frame, faces, face_analyzer):
    face_analyzer.draw_face_meshes(frame, faces)

    for index, face in enumerate(faces, start=1):
        x_pos, y_pos, _, _ = face["bbox"]

        score = face.get("score")
        title = f"{face.get('live_status', 'Face')} {index}"
        if score is not None:
            title = f"{title} | {int(score * 100)}%"

        cv2.putText(
            frame,
            title,
            (x_pos, max(28, y_pos - 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            FACE_BOX_COLOR,
            2,
        )


def draw_status_panel(frame, mode_name, action_text, face_count, face_summaries, hand_summaries, control_info, hold_items):
    panel_left = 20
    panel_top = 20
    panel_width = 440
    panel_height = 112 + (len(face_summaries) * 18) + (len(hand_summaries) * 22) + (len(hold_items) * 30)
    if control_info:
        panel_height += 38

    content_left = panel_left + 14
    content_width = panel_width - 28

    draw_transparent_panel(
        frame,
        (panel_left, panel_top),
        (panel_left + panel_width, panel_top + panel_height),
        fill_color=(15, 15, 15),
        alpha=0.28,
        border_color=(80, 80, 80),
    )

    cv2.putText(
        frame,
        fit_text_to_width(f"Mode: {mode_name}", content_width, 0.66, 2),
        (content_left, panel_top + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        fit_text_to_width(action_text, content_width, 0.48, 2),
        (content_left, panel_top + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Faces: {face_count}",
        (content_left, panel_top + 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 160, 160),
        2,
    )

    current_y = panel_top + 108
    for face_summary in face_summaries:
        cv2.putText(
            frame,
            fit_text_to_width(face_summary, content_width, 0.45, 1),
            (content_left, current_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 215, 215),
            1,
        )
        current_y += 18

    if face_summaries:
        current_y += 4

    for hand_summary in hand_summaries:
        color = get_hand_color(hand_summary["label"])
        cv2.putText(
            frame,
            fit_text_to_width(
                f"{hand_summary['label']}: {hand_summary['count']} | {hand_summary['gesture']}",
                content_width,
                0.47,
                1,
            ),
            (content_left, current_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            color,
            1,
        )
        current_y += 22

    if control_info:
        control_text, control_ratio, control_color = control_info
        draw_bar(frame, (content_left, current_y + 6), (210, 16), control_ratio, control_color, control_text)
        current_y += 38

    for hold_label, hold_ratio, hold_color in hold_items:
        draw_bar(frame, (content_left, current_y + 6), (210, 16), hold_ratio, hold_color, hold_label)
        current_y += 30


def draw_notice(frame, notice_state):
    if not notice_state["text"] or time.time() > notice_state["until"]:
        return

    notice_text = notice_state["text"]
    text_size, _ = cv2.getTextSize(notice_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    width = text_size[0] + 30
    left = max((frame.shape[1] - width) // 2, 20)
    top = frame.shape[0] - 50

    draw_transparent_panel(
        frame,
        (left, top),
        (left + width, top + 34),
        fill_color=(0, 0, 0),
        alpha=0.42,
        border_color=(0, 200, 255),
        border_thickness=2,
    )
    cv2.putText(
        frame,
        notice_text,
        (left + 15, top + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


def draw_word_banner(frame, word):
    if not word:
        return

    cv2.putText(
        frame,
        f"Word: {word}",
        (frame.shape[1] // 2 - 100, frame.shape[0] - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (80, 255, 120),
        3,
    )


def wait_for_camera_frame(cap):
    for _ in range(CAMERA_STARTUP_RETRIES):
        success, frame = cap.read()
        if success and frame is not None:
            return frame
        time.sleep(CAMERA_RETRY_DELAY)

    raise RuntimeError(
        "Camera opened, but no frame was received. Allow camera access for the app "
        "running this command, such as VS Code or Terminal, in macOS Privacy & "
        "Security > Camera, then try again."
    )


def open_camera():
    backends = [None]
    if platform.system() == "Darwin":
        backends = [cv2.CAP_AVFOUNDATION, None]

    for backend in backends:
        cap = cv2.VideoCapture(CAMERA_INDEX) if backend is None else cv2.VideoCapture(CAMERA_INDEX, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if cap.isOpened():
            return cap
        cap.release()

    raise RuntimeError(
        "Unable to open the camera. Close other camera apps and check the camera "
        "index in utils/config.py."
    )


def fallback_screenshot(frame):
    os.makedirs(ABS_SCREENSHOT_DIR, exist_ok=True)
    file_name = f"camera_frame_{int(time.time())}.png"
    file_path = os.path.join(ABS_SCREENSHOT_DIR, file_name)
    if not cv2.imwrite(file_path, frame):
        raise RuntimeError("Unable to write fallback screenshot image.")
    return file_path


def main():
    cap = open_camera()
    controller = SystemController(ABS_SCREENSHOT_DIR)

    detector = HandDetector(
        max_hands=MAX_HANDS,
        detection_confidence=DETECTION_CONFIDENCE,
        tracking_confidence=TRACKING_CONFIDENCE,
    )
    face_detector = FaceDetector(
        detection_confidence=FACE_DETECTION_CONFIDENCE,
        max_faces=MAX_FACES,
    )
    face_analyzer = FaceAnalyzer(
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
    face_liveness = FaceLivenessTracker(
        min_frames=LIVE_MIN_FRAMES,
        max_missing_frames=LIVE_MAX_MISSING_FRAMES,
        match_distance_ratio=LIVE_MATCH_DISTANCE_RATIO,
        motion_threshold=LIVE_MOTION_THRESHOLD,
        eye_delta_threshold=LIVE_EYE_DELTA_THRESHOLD,
        mouth_delta_threshold=LIVE_MOUTH_DELTA_THRESHOLD,
    )

    try:
        speaker = VoiceSpeaker()
    except Exception as error:
        speaker = None
        print(f"Warning: voice feedback disabled ({error})")

    history = deque(maxlen=GESTURE_HISTORY_SIZE)
    notice_state = {"text": "", "until": 0}
    mode_hold = {"candidate": None, "start": None}
    action_hold = {"candidate": None, "start": None}
    stable_labels = {
        "count": {"candidate": None, "frames": 0, "stable": None},
        "gesture": {"candidate": None, "frames": 0, "stable": None},
        "word": {"candidate": None, "frames": 0, "stable": None},
    }
    feature_flags = {
        "volume": True,
        "brightness": True,
        "mouse": True,
        "screenshot": True,
    }
    last_announced = {"count": None, "word": None}
    current_mode = "gesture"
    current_frame = None
    read_failures = 0
    draw_canvas = None
    previous_draw_point = None
    mouse_scroll_anchor = None
    last_click_time = 0.0
    screenshot_armed = True

    try:
        current_frame = wait_for_camera_frame(cap)

        while True:
            frame = current_frame
            current_frame = None

            if frame is None:
                success, frame = cap.read()
                if not success or frame is None:
                    read_failures += 1
                    if read_failures >= MAX_FRAME_READ_FAILURES:
                        raise RuntimeError(
                            "Camera stream stopped unexpectedly. Close other camera apps "
                            "and try running the project again."
                        )
                    time.sleep(CAMERA_RETRY_DELAY)
                    continue

            read_failures = 0
            frame = cv2.flip(frame, 1)
            if draw_canvas is None or draw_canvas.shape != frame.shape:
                draw_canvas = np.zeros_like(frame)

            _, faces = face_detector.find_faces(frame, draw=False)
            face_analyses = face_analyzer.analyze_faces(frame, detected_faces=faces)
            tracked_faces = face_liveness.update(face_analyses)
            live_faces = [face for face in tracked_faces if face.get("live_confirmed")]
            pending_faces = [face for face in tracked_faces if not face.get("live_confirmed")]
            draw_face_overlays(frame, live_faces, face_analyzer)
            frame, hands = detector.find_hands(frame, draw=True)

            analyses = [FingerCounter.analyze_hand(hand) for hand in hands]
            analyses.sort(key=lambda hand: hand["bbox"][0])
            for analysis in analyses:
                analysis["gesture"] = GestureClassifier.classify_gesture(analysis)

            left_hand = next((hand for hand in analyses if hand["label"] == "Left"), None)
            right_hand = next((hand for hand in analyses if hand["label"] == "Right"), None)
            active_hand = right_hand or left_hand

            hold_items = []
            hand_summaries = []
            face_summaries = build_face_summary_lines(live_faces)
            sign_banner = None
            action_text = "Show your hand"
            control_info = None

            if pending_faces and not live_faces:
                action_text = "Blink or move face for live detection"

            for analysis in analyses:
                hand_summaries.append(
                    {
                        "label": analysis["label"],
                        "count": analysis["count"],
                        "gesture": analysis["gesture"],
                    }
                )

                x_pos, y_pos, _, _ = analysis["bbox"]
                label_text = f"{analysis['label']} Hand: {analysis['count']} | {analysis['gesture']}"
                cv2.putText(
                    frame,
                    label_text,
                    (x_pos, max(35, y_pos - 28)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.64,
                    get_hand_color(analysis["label"]),
                    2,
                )

            candidate_mode = GestureClassifier.mode_from_left_hand(left_hand) if left_hand else None
            if candidate_mode and candidate_mode != current_mode:
                progress, triggered = track_hold(mode_hold, candidate_mode, MODE_SWITCH_HOLD_SECONDS)
                hold_items.append(
                    (
                        f"Switch -> {GestureClassifier.MODE_LABELS[candidate_mode]}",
                        progress,
                        (0, 200, 255),
                    )
                )
                if triggered:
                    current_mode = candidate_mode
                    previous_draw_point = None
                    mouse_scroll_anchor = None
                    screenshot_armed = True
                    last_announced["count"] = None
                    last_announced["word"] = None
                    reset_stable_label(stable_labels["count"])
                    reset_stable_label(stable_labels["gesture"])
                    reset_stable_label(stable_labels["word"])
                    reset_hold(mode_hold)
                    push_history(history, f"Mode {GestureClassifier.MODE_LABELS[current_mode]}")
                    set_notice(notice_state, f"Mode: {GestureClassifier.MODE_LABELS[current_mode]}")
                    if speaker is not None:
                        speaker.speak(GestureClassifier.MODE_LABELS[current_mode], interrupt=True)
            else:
                reset_hold(mode_hold)

            if candidate_mode and candidate_mode != current_mode and right_hand is None:
                active_hand = None

            if current_mode != "screenshot":
                reset_hold(action_hold)

            if current_mode != "draw":
                previous_draw_point = None

            if current_mode != "sign":
                reset_stable_label(stable_labels["word"])

            if active_hand:
                gesture_name = active_hand["gesture"]

                if current_mode == "gesture":
                    stable_gesture = update_stable_label(stable_labels["gesture"], gesture_name)
                    stable_count = update_stable_label(stable_labels["count"], active_hand["count"])
                    display_gesture = stable_gesture or gesture_name
                    display_count = stable_count if stable_count is not None else active_hand["count"]
                    action_text = f"Count: {display_count} | Gesture: {display_gesture}"

                    if stable_count is not None and stable_count != last_announced["count"]:
                        push_history(history, f"Count {stable_count}")
                        last_announced["count"] = stable_count
                        if speaker is not None:
                            speaker.speak(NUMBER_WORDS.get(stable_count, str(stable_count)), interrupt=True)

                elif current_mode == "sign":
                    word_candidate = GestureClassifier.classify_word_gesture(active_hand)
                    stable_word = update_stable_label(stable_labels["word"], word_candidate)
                    sign_banner = stable_word or word_candidate
                    action_text = f"Word: {sign_banner or 'No word matched'}"

                    if stable_word and stable_word != last_announced["word"]:
                        push_history(history, f"Word {stable_word}")
                        last_announced["word"] = stable_word
                    elif word_candidate is None:
                        last_announced["word"] = None

                elif current_mode == "volume":
                    action_text = "Pinch thumb + index to control volume"
                    if feature_flags["volume"]:
                        try:
                            distance_ratio = active_hand["pinch_distance"] / active_hand["palm_width"]
                            control_ratio = controller.ratio_from_distance(
                                distance_ratio,
                                CONTROL_DISTANCE_MIN,
                                CONTROL_DISTANCE_MAX,
                            )
                            volume = controller.set_volume(control_ratio)
                            if volume is not None:
                                control_info = ("Volume", volume / 100.0, (0, 255, 0))
                                action_text = f"Volume set to {volume}%"
                        except Exception as error:
                            feature_flags["volume"] = False
                            set_notice(notice_state, f"Volume control blocked: {error}", duration=4.0)

                elif current_mode == "brightness":
                    action_text = "Spread thumb + middle finger to set brightness"
                    if feature_flags["brightness"]:
                        try:
                            distance_ratio = active_hand["thumb_middle_distance"] / active_hand["palm_width"]
                            control_ratio = controller.ratio_from_distance(
                                distance_ratio,
                                CONTROL_DISTANCE_MIN,
                                CONTROL_DISTANCE_MAX,
                            )
                            brightness = controller.set_brightness(control_ratio)
                            if brightness is not None:
                                control_info = ("Brightness", brightness / 100.0, (0, 220, 255))
                                action_text = f"Brightness set to {brightness}%"
                        except Exception as error:
                            feature_flags["brightness"] = False
                            set_notice(notice_state, f"Brightness blocked: {error}", duration=4.0)

                elif current_mode == "mouse":
                    action_text = "Point to move, pinch to click, victory to scroll"
                    if feature_flags["mouse"]:
                        try:
                            if active_hand["fingers"]["index"]:
                                cursor_position = controller.move_mouse(
                                    active_hand["index_tip"][0] / frame.shape[1],
                                    active_hand["index_tip"][1] / frame.shape[0],
                                    smoothing=MOUSE_SMOOTHING,
                                )
                                if cursor_position:
                                    control_info = (
                                        "Mouse Cursor",
                                        active_hand["index_tip"][0] / frame.shape[1],
                                        (255, 140, 0),
                                    )
                                    action_text = (
                                        f"Cursor at {cursor_position[0]}, {cursor_position[1]}"
                                    )

                            pinch_ratio = active_hand["pinch_distance"] / active_hand["palm_width"]
                            if pinch_ratio < 0.45 and (time.time() - last_click_time) > MOUSE_CLICK_COOLDOWN:
                                controller.click_mouse()
                                last_click_time = time.time()
                                push_history(history, "Mouse click")
                                set_notice(notice_state, "Mouse click")

                            if gesture_name in ("Peace", "Two"):
                                scroll_y = (active_hand["index_tip"][1] + active_hand["middle_tip"][1]) / 2
                                if mouse_scroll_anchor is None:
                                    mouse_scroll_anchor = scroll_y
                                delta = mouse_scroll_anchor - scroll_y
                                if abs(delta) > 14:
                                    controller.scroll(int(delta * MOUSE_SCROLL_SCALE))
                                    mouse_scroll_anchor = scroll_y
                                    action_text = "Scrolling with victory gesture"
                            else:
                                mouse_scroll_anchor = None
                        except Exception as error:
                            feature_flags["mouse"] = False
                            set_notice(notice_state, f"Mouse control blocked: {error}", duration=4.0)

                elif current_mode == "draw":
                    action_text = "Move index finger to draw. Make fist to clear."
                    if gesture_name == "Fist":
                        if np.count_nonzero(draw_canvas) > 0:
                            draw_canvas[:] = 0
                            push_history(history, "Canvas cleared")
                        previous_draw_point = None
                    elif active_hand["fingers"]["index"]:
                        point = active_hand["index_tip"]
                        if previous_draw_point is not None:
                            cv2.line(
                                draw_canvas,
                                previous_draw_point,
                                point,
                                get_hand_color(active_hand["label"]),
                                6,
                            )
                        previous_draw_point = point
                        control_info = ("Trail", 1.0, get_hand_color(active_hand["label"]))
                    else:
                        previous_draw_point = None

                    frame = cv2.addWeighted(frame, 1.0, draw_canvas, 0.9, 0)

                elif current_mode == "screenshot":
                    action_text = "Hold open palm for 2 seconds to capture"
                    if gesture_name == "Open Palm":
                        if screenshot_armed:
                            progress, triggered = track_hold(action_hold, "screenshot", ACTION_HOLD_SECONDS)
                            hold_items.append(("Screenshot Countdown", progress, (80, 255, 120)))
                            if triggered:
                                screenshot_armed = False
                                reset_hold(action_hold)
                                screenshot_kind = "screen"
                                try:
                                    screenshot_path = controller.take_screenshot()
                                except Exception as error:
                                    screenshot_kind = "camera frame"
                                    screenshot_path = fallback_screenshot(frame)
                                    set_notice(
                                        notice_state,
                                        f"Screen capture blocked, saved {os.path.basename(screenshot_path)}",
                                        duration=4.0,
                                    )
                                    print(f"Screenshot fallback used: {error}")
                                    print(f"Fallback image saved to: {screenshot_path}")
                                file_name = os.path.basename(screenshot_path)
                                push_history(history, f"Screenshot {file_name}")
                                if screenshot_kind == "screen":
                                    set_notice(notice_state, f"Saved {file_name}", duration=4.0)
                                    print(f"Screenshot saved to: {screenshot_path}")
                                if speaker is not None:
                                    speaker.speak("Screenshot saved", interrupt=True)
                        else:
                            action_text = "Release palm, then show it again for next screenshot"
                    else:
                        screenshot_armed = True
                        reset_hold(action_hold)
            else:
                last_announced["count"] = None
                last_announced["word"] = None
                reset_stable_label(stable_labels["count"])
                reset_stable_label(stable_labels["gesture"])
                reset_stable_label(stable_labels["word"])
                mouse_scroll_anchor = None
                screenshot_armed = True
                action_text = "Show a hand to control the current mode"

            if current_mode != "draw" and np.count_nonzero(draw_canvas) > 0:
                frame = cv2.addWeighted(frame, 1.0, draw_canvas, 0.4, 0)

            draw_status_panel(
                frame,
                GestureClassifier.MODE_LABELS[current_mode],
                action_text,
                len(live_faces),
                face_summaries,
                hand_summaries,
                control_info,
                hold_items,
            )
            draw_notice(frame, notice_state)
            draw_word_banner(frame, sign_banner)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                draw_canvas[:] = 0
                set_notice(notice_state, "Canvas cleared")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        print(f"Error: {error}")
    except Exception as error:
        print(f"Unexpected error: {error}")
