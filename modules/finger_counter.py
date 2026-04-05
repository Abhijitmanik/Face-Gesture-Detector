import math


class FingerCounter:
    FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
    FINGER_JOINTS = (
        {"tip": 8, "dip": 7, "pip": 6, "mcp": 5},
        {"tip": 12, "dip": 11, "pip": 10, "mcp": 9},
        {"tip": 16, "dip": 15, "pip": 14, "mcp": 13},
        {"tip": 20, "dip": 19, "pip": 18, "mcp": 17},
    )

    @staticmethod
    def _distance(point_a, point_b):
        return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])

    @staticmethod
    def _angle(point_a, point_b, point_c):
        vector_ba = (point_a[0] - point_b[0], point_a[1] - point_b[1])
        vector_bc = (point_c[0] - point_b[0], point_c[1] - point_b[1])

        magnitude_ba = math.hypot(*vector_ba)
        magnitude_bc = math.hypot(*vector_bc)
        if magnitude_ba == 0 or magnitude_bc == 0:
            return 0.0

        cosine_value = (
            (vector_ba[0] * vector_bc[0]) + (vector_ba[1] * vector_bc[1])
        ) / (magnitude_ba * magnitude_bc)
        cosine_value = max(-1.0, min(1.0, cosine_value))
        return math.degrees(math.acos(cosine_value))

    @classmethod
    def _palm_center(cls, landmarks):
        palm_points = [landmarks[index] for index in (0, 5, 9, 13, 17)]
        avg_x = sum(point[0] for point in palm_points) / len(palm_points)
        avg_y = sum(point[1] for point in palm_points) / len(palm_points)
        return (avg_x, avg_y)

    @classmethod
    def _is_thumb_extended(cls, landmarks):
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        thumb_cmc = landmarks[1]
        index_mcp = landmarks[5]

        palm_center = cls._palm_center(landmarks)
        mcp_angle = cls._angle(thumb_cmc, thumb_mcp, thumb_ip)
        ip_angle = cls._angle(thumb_mcp, thumb_ip, thumb_tip)
        tip_to_palm = cls._distance(thumb_tip, palm_center)
        mcp_to_palm = cls._distance(thumb_mcp, palm_center)
        tip_to_index_mcp = cls._distance(thumb_tip, index_mcp)
        mcp_to_index_mcp = cls._distance(thumb_mcp, index_mcp)

        return (
            mcp_angle > 135
            and ip_angle > 150
            and tip_to_palm > mcp_to_palm * 1.15
            and tip_to_index_mcp > mcp_to_index_mcp * 1.1
        )

    @classmethod
    def _is_finger_extended(cls, landmarks, finger):
        wrist = landmarks[0]
        fingertip = landmarks[finger["tip"]]
        dip = landmarks[finger["dip"]]
        pip = landmarks[finger["pip"]]
        mcp = landmarks[finger["mcp"]]

        pip_angle = cls._angle(mcp, pip, dip)
        dip_angle = cls._angle(pip, dip, fingertip)
        tip_to_wrist = cls._distance(fingertip, wrist)
        pip_to_wrist = cls._distance(pip, wrist)

        return (
            pip_angle > 160
            and dip_angle > 150
            and tip_to_wrist > pip_to_wrist * 1.12
        )

    @classmethod
    def analyze_hand(cls, hand_data):
        landmarks = {
            landmark_id: (x_pos, y_pos)
            for landmark_id, x_pos, y_pos in hand_data["landmarks"]
        }

        fingers = {
            "thumb": cls._is_thumb_extended(landmarks),
            "index": cls._is_finger_extended(landmarks, cls.FINGER_JOINTS[0]),
            "middle": cls._is_finger_extended(landmarks, cls.FINGER_JOINTS[1]),
            "ring": cls._is_finger_extended(landmarks, cls.FINGER_JOINTS[2]),
            "pinky": cls._is_finger_extended(landmarks, cls.FINGER_JOINTS[3]),
        }

        count = sum(1 for value in fingers.values() if value)
        palm_center = cls._palm_center(landmarks)
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        index_mcp = landmarks[5]
        pinky_tip = landmarks[20]

        return {
            "label": hand_data["label"],
            "bbox": hand_data["bbox"],
            "landmarks": landmarks,
            "fingers": fingers,
            "count": count,
            "palm_center": palm_center,
            "pinch_distance": cls._distance(thumb_tip, index_tip),
            "thumb_middle_distance": cls._distance(thumb_tip, middle_tip),
            "index_middle_distance": cls._distance(index_tip, middle_tip),
            "palm_width": max(1.0, cls._distance(index_mcp, landmarks[17])),
            "thumb_to_pinky_distance": cls._distance(thumb_tip, pinky_tip),
            "index_tip": index_tip,
            "middle_tip": middle_tip,
            "thumb_tip": thumb_tip,
            "pinky_tip": pinky_tip,
        }

    @classmethod
    def count_fingers(cls, hand_data):
        return cls.analyze_hand(hand_data)["count"]
