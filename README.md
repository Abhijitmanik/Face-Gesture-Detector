# Hand Gesture System

A modular computer vision project that detects hand poses, counts fingers, recognizes basic gestures, and turns them into interactive controls.

## Features

- One-hand and two-hand detection with MediaPipe
- Real-time face detection with bounding boxes and confidence labels
- Face-state analysis for glasses, eyes open/closed, face left/right/front, and teeth visible/hidden
- Live face mesh overlay with triangle landmarks
- Best-effort live-face filtering so a face shows only after blink or face movement
- Smarter finger counting using finger bend angles
- Gesture names such as `Fist`, `Open Palm`, `Peace`, `Thumbs Up`, and `L Sign`
- Left-hand mode switching and right-hand action control
- Volume control by pinch distance
- Brightness control by finger spread
- Screenshot capture with a hold countdown
- Mouse move, click, and scroll gestures
- Level 2 gesture-word mode with reliable words like `Hello`, `Yes`, `No`, `Peace`, `Point`, `Okay`, `Call Me`, `Rock`, and `I Love You`
- Air drawing trail mode
- Faster voice feedback for numbers, mode changes, and screenshots

## Project Structure

```text
hand_geasture/
├── main.py
├── modules/
│   ├── finger_counter.py
│   ├── face_analyzer.py
│   ├── face_detector.py
│   ├── face_liveness.py
│   ├── gesture_classifier.py
│   ├── hand_detector.py
│   ├── system_controller.py
│   └── voice.py
├── utils/
│   └── config.py
├── assets/
│   ├── screenshots/
│   └── sounds/
├── requirements.txt
└── README.md
```
## Run

```bash
cd /Users/abhijitmanik/Desktop/Portfoilio/mamataclothstore/hand_geasture
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py
```

## Left Hand Mode Shortcuts

- `Fist` -> Finger numbers mode
- `Peace` -> Volume control mode
- `Three` -> Brightness control mode
- `Four` -> Mouse control mode
- `Open Palm` -> Air draw mode
- `L Sign` -> Gesture words mode
- `Thumbs Up` -> Screenshot mode

Hold the left-hand shortcut for about 1 second to switch modes.

## Right Hand Controls

- Gesture mode: count fingers and speak numbers quickly
- Face detection: shows only live-confirmed faces after blink or movement, then displays glasses, eye state, face direction, and teeth status
- Volume mode: pinch thumb + index to change output volume
- Brightness mode: spread thumb + middle finger to adjust brightness
- Mouse mode: point with index to move, pinch to click, use peace to scroll
- Draw mode: move index finger to draw, make a fist to clear
- Word mode: recognize 5-10 reliable gestures and show the word on screen
- Screenshot mode: hold an open palm for 2 seconds to capture
  If macOS blocks full-screen capture, the app saves the current camera frame instead.

## Controls

- Press `q` to quit
- Press `Esc` to quit
- Press `c` to clear the drawing canvas

## macOS Permissions

Some features need macOS permissions:

- Camera access for the app running Python, such as Terminal or VS Code
- Accessibility access for mouse control
- Screen Recording access for full-screen screenshots

If a system feature is blocked, the app should keep running and show a notice on screen.
