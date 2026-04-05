import cv2
import mediapipe as mp


class FaceDetector:
    def __init__(self, detection_confidence=0.65, model_selection=0, max_faces=3):
        self.detection_confidence = detection_confidence
        self.model_selection = model_selection
        self.max_faces = max_faces

        self.mp_face_detection = mp.solutions.face_detection
        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=self.model_selection,
            min_detection_confidence=self.detection_confidence,
        )

    def find_faces(self, frame, draw=True):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_frame)
        faces = []

        if results.detections:
            frame_height, frame_width, _ = frame.shape
            for detection in results.detections[: self.max_faces]:
                relative_bbox = detection.location_data.relative_bounding_box
                x_pos = max(0, int(relative_bbox.xmin * frame_width))
                y_pos = max(0, int(relative_bbox.ymin * frame_height))
                width = int(relative_bbox.width * frame_width)
                height = int(relative_bbox.height * frame_height)
                x_end = min(frame_width, x_pos + width)
                y_end = min(frame_height, y_pos + height)
                score = detection.score[0] if detection.score else 0.0

                face_data = {
                    "bbox": (x_pos, y_pos, x_end, y_end),
                    "score": score,
                }
                faces.append(face_data)

                if draw:
                    cv2.rectangle(frame, (x_pos, y_pos), (x_end, y_end), (255, 80, 80), 2)
                    cv2.putText(
                        frame,
                        f"Face {len(faces)}",
                        (x_pos, max(30, y_pos - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 80, 80),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"{int(score * 100)}%",
                        (x_pos, min(frame_height - 10, y_end + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 200, 200),
                        2,
                    )

        return frame, faces
