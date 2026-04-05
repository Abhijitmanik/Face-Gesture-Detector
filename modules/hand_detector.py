import cv2
import mediapipe as mp


class HandDetector:
    def __init__(
        self,
        mode=False,
        max_hands=2,
        model_complexity=1,
        detection_confidence=0.7,
        tracking_confidence=0.7,
    ):
        self.mode = mode
        self.max_hands = max_hands
        self.model_complexity = model_complexity
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence,
        )
        self.drawer = mp.solutions.drawing_utils

    def find_hands(self, frame, draw=True):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        hands_data = []

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness,
            ):
                landmarks = []
                x_points = []
                y_points = []

                for landmark_id, landmark in enumerate(hand_landmarks.landmark):
                    height, width, _ = frame.shape
                    x_pos = int(landmark.x * width)
                    y_pos = int(landmark.y * height)
                    landmarks.append((landmark_id, x_pos, y_pos))
                    x_points.append(x_pos)
                    y_points.append(y_pos)

                bbox = (
                    min(x_points),
                    min(y_points),
                    max(x_points),
                    max(y_points),
                )
                hand_label = handedness.classification[0].label

                hands_data.append(
                    {
                        "label": hand_label,
                        "landmarks": landmarks,
                        "bbox": bbox,
                    }
                )
                if draw:
                    self.drawer.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                    )
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(frame, (x1 - 20, y1 - 20), (x2 + 20, y2 + 20), (0, 255, 0), 2)

        return frame, hands_data
