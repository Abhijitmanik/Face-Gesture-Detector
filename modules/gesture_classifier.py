import math


class GestureClassifier:
    MODE_LABELS = {
        "gesture": "Finger Numbers",
        "volume": "Volume Control",
        "brightness": "Brightness Control",
        "mouse": "Mouse Control",
        "draw": "Air Draw",
        "sign": "Gesture Words",
        "screenshot": "Screenshot",
    }

    MODE_HINTS = (
        "Left fist = Number mode",
        "Left peace = Volume mode",
        "Left three = Brightness mode",
        "Left four = Mouse mode",
        "Left open palm = Draw mode",
        "Left L sign = Word mode",
        "Left thumbs up = Screenshot mode",
    )

    WORD_MAP = {
        "Open Palm": "Hello",
        "Thumbs Up": "Yes",
        "Fist": "No",
        "Peace": "Peace",
        "Point": "Point",
        "Call Me": "Call Me",
        "Rock": "Rock",
        "OK": "Okay",
        "I Love You": "I Love You",
        "Three": "Three",
    }

    @staticmethod
    def _finger_pattern(analysis):
        fingers = analysis["fingers"]
        return (
            fingers["thumb"],
            fingers["index"],
            fingers["middle"],
            fingers["ring"],
            fingers["pinky"],
        )

    @staticmethod
    def _distance(point_a, point_b):
        return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])

    @classmethod
    def _norm_distance(cls, analysis, first_index, second_index):
        landmarks = analysis["landmarks"]
        palm_width = max(analysis["palm_width"], 1.0)
        return cls._distance(landmarks[first_index], landmarks[second_index]) / palm_width

    @classmethod
    def classify_gesture(cls, analysis):
        pattern = cls._finger_pattern(analysis)
        thumb_tip = analysis["thumb_tip"]
        thumb_base = analysis["landmarks"][2]
        thumb_up = thumb_tip[1] < thumb_base[1] - (analysis["palm_width"] * 0.12)
        thumb_index_touch = cls._norm_distance(analysis, 4, 8) < 0.45
        peace_gap = analysis["index_middle_distance"] > analysis["palm_width"] * 0.35

        if thumb_index_touch and pattern == (False, True, True, True, True):
            return "OK"
        if pattern == (True, True, False, False, True):
            return "I Love You"
        if pattern == (False, False, False, False, False):
            return "Fist"
        if pattern == (True, True, True, True, True):
            return "Open Palm"
        if pattern == (True, False, False, False, False):
            if thumb_up:
                return "Thumbs Up"
            return "Thumb"
        if pattern == (False, True, False, False, False):
            return "Point"
        if pattern == (False, True, True, False, False):
            if peace_gap:
                return "Peace"
            return "Two"
        if pattern == (True, True, False, False, False):
            return "L Sign"
        if pattern == (False, True, True, True, False):
            return "Three"
        if pattern == (False, True, True, True, True):
            return "Four"
        if pattern == (False, False, False, False, True):
            return "Pinky"
        if pattern == (True, False, False, False, True):
            return "Call Me"
        if pattern == (False, True, False, False, True):
            return "Rock"

        return f"{analysis['count']} Fingers"

    @classmethod
    def classify_word_gesture(cls, analysis):
        return cls.WORD_MAP.get(cls.classify_gesture(analysis))

    @classmethod
    def classify_sign(cls, analysis, motion=None):
        return cls.classify_word_gesture(analysis)

    @classmethod
    def mode_from_left_hand(cls, analysis):
        gesture_name = cls.classify_gesture(analysis)
        mode_map = {
            "Fist": "gesture",
            "Peace": "volume",
            "Two": "volume",
            "Three": "brightness",
            "Four": "mouse",
            "Open Palm": "draw",
            "L Sign": "sign",
            "Thumbs Up": "screenshot",
        }
        return mode_map.get(gesture_name)
