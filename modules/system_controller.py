import ctypes
import os
import platform
import subprocess
from datetime import datetime

try:
    import Quartz
except ImportError:
    Quartz = None

class SystemController:
    def __init__(self, screenshot_dir):
        self.is_macos = platform.system() == "Darwin"
        self.screenshot_dir = screenshot_dir
        self._last_volume = None
        self._last_brightness = None
        self._mouse_position = None
        self._brightness_library = self._load_brightness_library()
        self._screen_size = self._get_screen_size()
        os.makedirs(self.screenshot_dir, exist_ok=True)

    @staticmethod
    def clamp(value, minimum=0.0, maximum=1.0):
        return max(minimum, min(maximum, value))

    @classmethod
    def ratio_from_distance(cls, distance, min_distance, max_distance):
        if max_distance <= min_distance:
            return 0.0
        return cls.clamp((distance - min_distance) / (max_distance - min_distance))

    def _load_brightness_library(self):
        if not self.is_macos:
            return None

        paths = (
            "/System/Library/PrivateFrameworks/DisplayServices.framework/Versions/A/DisplayServices",
            "/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices",
        )
        for path in paths:
            try:
                library = ctypes.CDLL(path)
                library.DisplayServicesSetBrightness.argtypes = [ctypes.c_uint32, ctypes.c_float]
                library.DisplayServicesSetBrightness.restype = ctypes.c_int
                return library
            except OSError:
                continue
        return None

    def _get_screen_size(self):
        if Quartz is None:
            return (1440, 900)

        try:
            bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
            width = int(bounds.size.width)
            height = int(bounds.size.height)
            return (max(width, 1), max(height, 1))
        except Exception:
            return (1440, 900)

    def set_volume(self, ratio):
        if not self.is_macos:
            return None

        volume = int(self.clamp(ratio) * 100)
        if self._last_volume is not None and abs(volume - self._last_volume) < 3:
            return self._last_volume

        subprocess.run(
            ["osascript", "-e", f"set volume output volume {volume}"],
            check=True,
        )
        self._last_volume = volume
        return volume

    def set_brightness(self, ratio):
        if self._brightness_library is None or Quartz is None:
            return None

        brightness = round(0.15 + (self.clamp(ratio) * 0.85), 2)
        if self._last_brightness is not None and abs(brightness - self._last_brightness) < 0.03:
            return int(self._last_brightness * 100)

        display_id = int(Quartz.CGMainDisplayID())
        result = self._brightness_library.DisplayServicesSetBrightness(display_id, ctypes.c_float(brightness))
        if result != 0:
            raise RuntimeError("Unable to adjust brightness on this display.")

        self._last_brightness = brightness
        return int(brightness * 100)

    def move_mouse(self, normalized_x, normalized_y, smoothing=0.25):
        if Quartz is None:
            return None

        screen_width, screen_height = self._screen_size
        target_x = self.clamp(normalized_x) * screen_width
        target_y = self.clamp(normalized_y) * screen_height

        if self._mouse_position is None:
            self._mouse_position = (target_x, target_y)
        else:
            previous_x, previous_y = self._mouse_position
            smooth = self.clamp(smoothing, 0.01, 1.0)
            self._mouse_position = (
                previous_x + ((target_x - previous_x) * smooth),
                previous_y + ((target_y - previous_y) * smooth),
            )

        Quartz.CGWarpMouseCursorPosition(self._mouse_position)
        return tuple(int(value) for value in self._mouse_position)

    def click_mouse(self):
        if Quartz is None:
            return

        point = self._mouse_position or (self._screen_size[0] / 2, self._screen_size[1] / 2)
        down_event = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventLeftMouseDown,
            point,
            Quartz.kCGMouseButtonLeft,
        )
        up_event = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventLeftMouseUp,
            point,
            Quartz.kCGMouseButtonLeft,
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down_event)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up_event)

    def scroll(self, delta_lines):
        if Quartz is None:
            return

        event = Quartz.CGEventCreateScrollWheelEvent(
            None,
            Quartz.kCGScrollEventUnitLine,
            1,
            int(delta_lines),
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def take_screenshot(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(self.screenshot_dir, f"screenshot_{timestamp}.png")
        subprocess.run(
            ["screencapture", "-x", file_path],
            check=True,
            capture_output=True,
            text=True,
        )
        return file_path
