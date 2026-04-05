import cv2
import mediapipe as mp
import numpy as np


class FaceAnalyzer:
    LEFT_EYE_ASPECT = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE_ASPECT = (362, 385, 387, 263, 373, 380)
    LEFT_EYE_REGION = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
    RIGHT_EYE_REGION = (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249)
    INNER_LIPS = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 13, 82, 312)
    MOUTH_CORNERS = (61, 291)
    MOUTH_OPEN = (13, 14)
    NOSE_TIP = 1

    def __init__(
        self,
        max_faces=3,
        detection_confidence=0.5,
        tracking_confidence=0.5,
        eye_open_ratio_threshold=0.22,
        face_direction_offset_threshold=0.08,
        teeth_open_ratio_threshold=0.1,
        teeth_bright_ratio_threshold=0.12,
        glasses_eye_edge_density_threshold=0.08,
        glasses_bridge_edge_density_threshold=0.05,
        glasses_dark_ratio_threshold=0.28,
        glasses_edge_gain_threshold=0.03,
        glasses_dark_gain_threshold=0.08,
        glasses_min_score=4,
    ):
        self.max_faces = max_faces
        self.eye_open_ratio_threshold = eye_open_ratio_threshold
        self.face_direction_offset_threshold = face_direction_offset_threshold
        self.teeth_open_ratio_threshold = teeth_open_ratio_threshold
        self.teeth_bright_ratio_threshold = teeth_bright_ratio_threshold
        self.glasses_eye_edge_density_threshold = glasses_eye_edge_density_threshold
        self.glasses_bridge_edge_density_threshold = glasses_bridge_edge_density_threshold
        self.glasses_dark_ratio_threshold = glasses_dark_ratio_threshold
        self.glasses_edge_gain_threshold = glasses_edge_gain_threshold
        self.glasses_dark_gain_threshold = glasses_dark_gain_threshold
        self.glasses_min_score = glasses_min_score

        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mesh_connections = self.mp_face_mesh.FACEMESH_TESSELATION
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=self.max_faces,
            refine_landmarks=False,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def analyze_faces(self, frame, detected_faces=None):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        analyzed_faces = []

        if results.multi_face_landmarks:
            for landmarks in results.multi_face_landmarks[: self.max_faces]:
                analyzed_faces.append(self._analyze_single_face(frame, landmarks))

        return self._merge_faces(detected_faces or [], analyzed_faces)

    def _analyze_single_face(self, frame, face_landmarks):
        frame_height, frame_width = frame.shape[:2]
        points = [self._landmark_to_point(landmark, frame_width, frame_height) for landmark in face_landmarks.landmark]

        bbox = self._bbox_from_points(points, frame_width, frame_height, pad_ratio=0.03)

        left_eye_points = [points[index] for index in self.LEFT_EYE_ASPECT]
        right_eye_points = [points[index] for index in self.RIGHT_EYE_ASPECT]
        left_eye_center = self._mean_point(left_eye_points)
        right_eye_center = self._mean_point(right_eye_points)

        left_eye_ratio = self._eye_aspect_ratio(left_eye_points)
        right_eye_ratio = self._eye_aspect_ratio(right_eye_points)
        eye_ratio = (left_eye_ratio + right_eye_ratio) / 2.0
        eye_status = "Eyes Open" if eye_ratio >= self.eye_open_ratio_threshold else "Eyes Closed"

        nose_point = points[self.NOSE_TIP]
        eye_mid_x = (left_eye_center[0] + right_eye_center[0]) / 2.0
        eye_distance = max(self._distance(left_eye_center, right_eye_center), 1.0)
        nose_offset = (nose_point[0] - eye_mid_x) / eye_distance
        if nose_offset <= -self.face_direction_offset_threshold:
            direction_status = "Face Left"
        elif nose_offset >= self.face_direction_offset_threshold:
            direction_status = "Face Right"
        else:
            direction_status = "Face Front"

        mouth_width = max(self._distance(points[self.MOUTH_CORNERS[0]], points[self.MOUTH_CORNERS[1]]), 1.0)
        mouth_open_ratio = self._distance(points[self.MOUTH_OPEN[0]], points[self.MOUTH_OPEN[1]]) / mouth_width
        mouth_bbox = self._bbox_from_indices(points, self.INNER_LIPS, frame_width, frame_height, pad_ratio=0.18)
        teeth_bright_ratio = self._bright_ratio(frame, mouth_bbox)
        teeth_status = (
            "Teeth Visible"
            if mouth_open_ratio >= self.teeth_open_ratio_threshold
            and teeth_bright_ratio >= self.teeth_bright_ratio_threshold
            else "Teeth Hidden"
        )

        wearing_glasses = self._detect_glasses(frame, points, left_eye_center, right_eye_center)

        return {
            "bbox": bbox,
            "score": None,
            "analyzed": True,
            "mesh_landmarks": face_landmarks,
            "face_center": self._bbox_center(bbox),
            "eye_ratio": eye_ratio,
            "mouth_open_ratio": mouth_open_ratio,
            "nose_offset": nose_offset,
            "glasses_status": "Glasses" if wearing_glasses else "No Glasses",
            "eye_status": eye_status,
            "direction_status": direction_status,
            "teeth_status": teeth_status,
        }

    def _detect_glasses(self, frame, points, left_eye_center, right_eye_center):
        frame_height, frame_width = frame.shape[:2]
        left_eye_bbox = self._bbox_from_indices(
            points,
            self.LEFT_EYE_REGION,
            frame_width,
            frame_height,
            pad_ratio=0.28,
        )
        right_eye_bbox = self._bbox_from_indices(
            points,
            self.RIGHT_EYE_REGION,
            frame_width,
            frame_height,
            pad_ratio=0.28,
        )

        left_eye_gray = self._gray_roi(frame, left_eye_bbox)
        right_eye_gray = self._gray_roi(frame, right_eye_bbox)

        left_inner = points[133]
        right_inner = points[362]
        eye_span = max(self._distance(left_eye_center, right_eye_center), 1.0)
        bridge_bbox = (
            max(0, min(left_inner[0], right_inner[0]) - int(eye_span * 0.04)),
            max(0, int(min(left_eye_center[1], right_eye_center[1]) - eye_span * 0.18)),
            min(frame_width, max(left_inner[0], right_inner[0]) + int(eye_span * 0.04)),
            min(frame_height, int(max(left_eye_center[1], right_eye_center[1]) + eye_span * 0.18)),
        )
        bridge_gray = self._gray_roi(frame, bridge_bbox)
        forehead_bbox = (
            max(0, int(min(left_eye_center[0], right_eye_center[0]) - eye_span * 0.55)),
            max(0, int(min(left_eye_center[1], right_eye_center[1]) - eye_span * 0.95)),
            min(frame_width, int(max(left_eye_center[0], right_eye_center[0]) + eye_span * 0.55)),
            max(1, int(min(left_eye_center[1], right_eye_center[1]) - eye_span * 0.35)),
        )
        forehead_gray = self._gray_roi(frame, forehead_bbox)

        left_eye_edge_density = self._edge_density(left_eye_gray)
        right_eye_edge_density = self._edge_density(right_eye_gray)
        avg_eye_edge_density = (left_eye_edge_density + right_eye_edge_density) / 2.0
        min_eye_edge_density = min(left_eye_edge_density, right_eye_edge_density)
        bridge_edge_density = self._edge_density(bridge_gray)
        forehead_edge_density = self._edge_density(forehead_gray)

        left_eye_dark_ratio = self._dark_ratio(left_eye_gray)
        right_eye_dark_ratio = self._dark_ratio(right_eye_gray)
        avg_eye_dark_ratio = (left_eye_dark_ratio + right_eye_dark_ratio) / 2.0
        bridge_dark_ratio = self._dark_ratio(bridge_gray)
        forehead_dark_ratio = self._dark_ratio(forehead_gray)

        edge_gain = avg_eye_edge_density - forehead_edge_density
        dark_gain = avg_eye_dark_ratio - forehead_dark_ratio

        score = 0
        if min_eye_edge_density >= self.glasses_eye_edge_density_threshold:
            score += 1
        if bridge_edge_density >= self.glasses_bridge_edge_density_threshold:
            score += 1
        if edge_gain >= self.glasses_edge_gain_threshold:
            score += 1
        if avg_eye_dark_ratio >= self.glasses_dark_ratio_threshold:
            score += 1
        if bridge_dark_ratio >= self.glasses_dark_ratio_threshold * 0.75:
            score += 1
        if dark_gain >= self.glasses_dark_gain_threshold:
            score += 1

        return score >= self.glasses_min_score

    def _merge_faces(self, detected_faces, analyzed_faces):
        if not detected_faces:
            return analyzed_faces

        merged_faces = []
        used_indices = set()

        for detected_face in detected_faces:
            match_index = self._find_match(detected_face["bbox"], analyzed_faces, used_indices)
            if match_index is None:
                merged_faces.append(
                    {
                        **detected_face,
                        "analyzed": False,
                        "mesh_landmarks": None,
                        "face_center": self._bbox_center(detected_face["bbox"]),
                        "eye_ratio": None,
                        "mouth_open_ratio": None,
                        "nose_offset": None,
                        "glasses_status": None,
                        "eye_status": None,
                        "direction_status": None,
                        "teeth_status": None,
                    }
                )
                continue

            used_indices.add(match_index)
            merged_faces.append({**analyzed_faces[match_index], **detected_face})

        return merged_faces

    def _find_match(self, detected_bbox, analyzed_faces, used_indices):
        best_index = None
        best_iou = -1.0
        for index, analyzed_face in enumerate(analyzed_faces):
            if index in used_indices:
                continue
            iou = self._bbox_iou(detected_bbox, analyzed_face["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None and best_iou >= 0.08:
            return best_index

        detected_center = self._bbox_center(detected_bbox)
        best_index = None
        best_distance = None
        detected_size = max(detected_bbox[2] - detected_bbox[0], detected_bbox[3] - detected_bbox[1], 1)

        for index, analyzed_face in enumerate(analyzed_faces):
            if index in used_indices:
                continue
            analyzed_center = self._bbox_center(analyzed_face["bbox"])
            distance = self._distance(detected_center, analyzed_center) / detected_size
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index

        if best_index is not None and best_distance is not None and best_distance <= 0.65:
            return best_index

        return None

    def draw_face_meshes(self, frame, faces):
        overlay = frame.copy()

        for face in faces:
            mesh_landmarks = face.get("mesh_landmarks")
            if mesh_landmarks is None:
                continue

            self.mp_drawing.draw_landmarks(
                image=overlay,
                landmark_list=mesh_landmarks,
                connections=self.mesh_connections,
                landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=(255, 245, 215),
                    thickness=1,
                    circle_radius=1,
                ),
                connection_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=(255, 225, 150),
                    thickness=1,
                    circle_radius=1,
                ),
            )

        cv2.addWeighted(overlay, 0.42, frame, 0.58, 0, frame)

    def _landmark_to_point(self, landmark, frame_width, frame_height):
        x_pos = min(frame_width - 1, max(0, int(landmark.x * frame_width)))
        y_pos = min(frame_height - 1, max(0, int(landmark.y * frame_height)))
        return x_pos, y_pos

    def _mean_point(self, points):
        point_array = np.array(points, dtype=np.float32)
        mean_point = point_array.mean(axis=0)
        return float(mean_point[0]), float(mean_point[1])

    def _eye_aspect_ratio(self, points):
        horizontal = max(self._distance(points[0], points[3]), 1.0)
        vertical = self._distance(points[1], points[5]) + self._distance(points[2], points[4])
        return vertical / (2.0 * horizontal)

    def _bbox_from_indices(self, points, indices, frame_width, frame_height, pad_ratio=0.0):
        selected_points = [points[index] for index in indices]
        return self._bbox_from_points(selected_points, frame_width, frame_height, pad_ratio=pad_ratio)

    def _bbox_from_points(self, points, frame_width, frame_height, pad_ratio=0.0):
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        x_min = min(x_values)
        x_max = max(x_values)
        y_min = min(y_values)
        y_max = max(y_values)

        pad_x = int((x_max - x_min) * pad_ratio)
        pad_y = int((y_max - y_min) * pad_ratio)

        return (
            max(0, x_min - pad_x),
            max(0, y_min - pad_y),
            min(frame_width, x_max + pad_x),
            min(frame_height, y_max + pad_y),
        )

    def _gray_roi(self, frame, bbox):
        x_min, y_min, x_max, y_max = bbox
        if x_max <= x_min or y_max <= y_min:
            return None

        roi = frame[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            return None
        return cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    def _bright_ratio(self, frame, bbox):
        x_min, y_min, x_max, y_max = bbox
        if x_max <= x_min or y_max <= y_min:
            return 0.0

        roi = frame[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            return 0.0

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        bright_mask = (hsv_roi[:, :, 2] >= 150) & (hsv_roi[:, :, 1] <= 80)
        return float(np.count_nonzero(bright_mask)) / float(bright_mask.size)

    def _edge_density(self, gray_roi):
        if gray_roi is None or gray_roi.size == 0:
            return 0.0
        blurred_roi = cv2.GaussianBlur(gray_roi, (3, 3), 0)
        edges = cv2.Canny(blurred_roi, 50, 150)
        return float(np.count_nonzero(edges)) / float(edges.size)

    def _dark_ratio(self, gray_roi):
        if gray_roi is None or gray_roi.size == 0:
            return 0.0
        return float(np.count_nonzero(gray_roi <= 90)) / float(gray_roi.size)

    def _bbox_center(self, bbox):
        return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)

    def _bbox_iou(self, bbox_a, bbox_b):
        x_left = max(bbox_a[0], bbox_b[0])
        y_top = max(bbox_a[1], bbox_b[1])
        x_right = min(bbox_a[2], bbox_b[2])
        y_bottom = min(bbox_a[3], bbox_b[3])

        if x_right <= x_left or y_bottom <= y_top:
            return 0.0

        intersection = float((x_right - x_left) * (y_bottom - y_top))
        area_a = float(max(1, (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])))
        area_b = float(max(1, (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])))
        return intersection / (area_a + area_b - intersection)

    def _distance(self, point_a, point_b):
        return float(np.linalg.norm(np.array(point_a, dtype=np.float32) - np.array(point_b, dtype=np.float32)))
