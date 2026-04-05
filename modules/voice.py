import platform
import shutil
import subprocess
import threading
import time
from queue import Empty, Queue

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

from utils.config import MACOS_VOICE_NAME, SPEAK_COOLDOWN, VOICE_BACKEND, VOICE_RATE


class VoiceSpeaker:
    def __init__(
        self,
        rate=VOICE_RATE,
        cooldown=SPEAK_COOLDOWN,
        backend=VOICE_BACKEND,
        macos_voice_name=MACOS_VOICE_NAME,
    ):
        self.rate = rate
        self.cooldown = cooldown
        self.macos_voice_name = macos_voice_name
        self.last_text = ""
        self.last_spoken_time = 0.0
        self._queue = Queue(maxsize=2)
        self._process_lock = threading.Lock()
        self._current_process = None
        self.engine = None
        self.backend_name = self._resolve_backend(backend)

        if self.backend_name == "pyttsx3":
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", self.rate)

        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _resolve_backend(self, backend):
        if backend == "off":
            raise RuntimeError("Voice backend is disabled in utils/config.py.")

        if backend == "say":
            if shutil.which("say"):
                return "say"
            raise RuntimeError("The macOS 'say' command is not available.")

        if backend == "pyttsx3":
            if pyttsx3 is None:
                raise RuntimeError("pyttsx3 is not installed.")
            return "pyttsx3"

        if platform.system() == "Darwin" and shutil.which("say"):
            return "say"

        if pyttsx3 is not None:
            return "pyttsx3"

        raise RuntimeError("No supported voice backend is available.")

    def speak(self, text, interrupt=True):
        current_time = time.time()
        if text == self.last_text and current_time - self.last_spoken_time < self.cooldown:
            return

        self.last_text = text
        self.last_spoken_time = current_time

        self._clear_queue()
        if interrupt:
            self._stop_current_speech()

        try:
            self._queue.put_nowait({"text": text, "interrupt": interrupt})
        except Exception:
            self._clear_queue()
            self._queue.put_nowait({"text": text, "interrupt": interrupt})

    def _clear_queue(self):
        try:
            while True:
                self._queue.get_nowait()
        except Empty:
            pass

    def _stop_current_speech(self):
        if self.backend_name == "pyttsx3" and self.engine is not None:
            try:
                self.engine.stop()
            except Exception:
                pass

        with self._process_lock:
            if self._current_process is not None and self._current_process.poll() is None:
                self._current_process.terminate()

    def _run(self):
        while True:
            item = self._queue.get()
            try:
                self._speak_blocking(item["text"])
            except Exception as error:
                print(f"Warning: voice playback failed ({error})")

    def _speak_blocking(self, text):
        if self.backend_name == "say":
            command = ["say", "-r", str(self.rate)]
            if self.macos_voice_name:
                command.extend(["-v", self.macos_voice_name])
            command.append(text)

            process = subprocess.Popen(command)
            with self._process_lock:
                self._current_process = process
            try:
                process.wait()
            finally:
                with self._process_lock:
                    if self._current_process is process:
                        self._current_process = None
            return

        if self.engine is not None:
            self.engine.say(text)
            self.engine.runAndWait()
