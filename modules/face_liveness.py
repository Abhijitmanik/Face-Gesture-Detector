import time


class FaceLivenessTracker:
    def __init__(
        self,
        min_frames=4,
        max_missing_frames=12,
        match_distance_ratio=0.7,
        motion_threshold=0.08,
        eye_delta_threshold=0.035,
        mouth_delta_threshold=0.05,
    ):
        self.min_frames = min_frames
        self.max_missing_frames = max_missing_frames
        self.match_distance_ratio = match_distance_ratio
        self.motion_threshold = motion_threshold
        self.eye_delta_threshold = eye_delta_threshold
        self.mouth_delta_threshold = mouth_delta_threshold
        self.tracks = {}
        self.next_track_id = 1

    def update(self, faces):
        now = time.time()
        visible_tracks = set()
        enriched_faces = []

        for face in faces:
            track_id = self._match_track(face, visible_tracks)
            if track_id is None:
                track_id = self._create_track(face, now)

            track = self.tracks[track_id]
            visible_tracks.add(track_id)
            self._update_track(track, face, now)

            enriched_face = dict(face)
            enriched_face["track_id"] = track_id
            enriched_face["live_confirmed"] = self._is_live(track)
            enriched_face["live_status"] = "Live Face" if enriched_face["live_confirmed"] else "Live Check"
            enriched_faces.append(enriched_face)

        self._age_tracks(visible_tracks)
        return enriched_faces

    def _match_track(self, face, visible_tracks):
        best_track_id = None
        best_distance = None
        face_center = face.get("face_center") or self._bbox_center(face["bbox"])
        face_size = max(face["bbox"][2] - face["bbox"][0], face["bbox"][3] - face["bbox"][1], 1)

        for track_id, track in self.tracks.items():
            if track_id in visible_tracks:
                continue

            distance = self._distance(face_center, track["last_center"]) / max(face_size, track["last_size"], 1)
            if distance > self.match_distance_ratio:
                continue

            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_track_id = track_id

        return best_track_id

    def _create_track(self, face, now):
        track_id = self.next_track_id
        self.next_track_id += 1

        center = face.get("face_center") or self._bbox_center(face["bbox"])
        size = max(face["bbox"][2] - face["bbox"][0], face["bbox"][3] - face["bbox"][1], 1)
        eye_ratio = face.get("eye_ratio")
        mouth_ratio = face.get("mouth_open_ratio")

        self.tracks[track_id] = {
            "created_at": now,
            "frames": 0,
            "missing_frames": 0,
            "first_center": center,
            "last_center": center,
            "last_size": size,
            "min_eye_ratio": eye_ratio,
            "max_eye_ratio": eye_ratio,
            "min_mouth_ratio": mouth_ratio,
            "max_mouth_ratio": mouth_ratio,
            "directions": set(),
            "confirmed": False,
        }
        return track_id

    def _update_track(self, track, face, now):
        del now
        center = face.get("face_center") or self._bbox_center(face["bbox"])
        size = max(face["bbox"][2] - face["bbox"][0], face["bbox"][3] - face["bbox"][1], 1)

        track["frames"] += 1
        track["missing_frames"] = 0
        track["last_center"] = center
        track["last_size"] = size

        eye_ratio = face.get("eye_ratio")
        if eye_ratio is not None:
            if track["min_eye_ratio"] is None or eye_ratio < track["min_eye_ratio"]:
                track["min_eye_ratio"] = eye_ratio
            if track["max_eye_ratio"] is None or eye_ratio > track["max_eye_ratio"]:
                track["max_eye_ratio"] = eye_ratio

        mouth_ratio = face.get("mouth_open_ratio")
        if mouth_ratio is not None:
            if track["min_mouth_ratio"] is None or mouth_ratio < track["min_mouth_ratio"]:
                track["min_mouth_ratio"] = mouth_ratio
            if track["max_mouth_ratio"] is None or mouth_ratio > track["max_mouth_ratio"]:
                track["max_mouth_ratio"] = mouth_ratio

        direction_status = face.get("direction_status")
        if direction_status:
            track["directions"].add(direction_status)

        track["confirmed"] = self._is_live(track)

    def _is_live(self, track):
        if track["confirmed"]:
            return True

        if track["frames"] < self.min_frames:
            return False

        center_motion = self._distance(track["first_center"], track["last_center"]) / max(track["last_size"], 1)
        eye_delta = 0.0
        mouth_delta = 0.0

        if track["min_eye_ratio"] is not None and track["max_eye_ratio"] is not None:
            eye_delta = track["max_eye_ratio"] - track["min_eye_ratio"]

        if track["min_mouth_ratio"] is not None and track["max_mouth_ratio"] is not None:
            mouth_delta = track["max_mouth_ratio"] - track["min_mouth_ratio"]

        if eye_delta >= self.eye_delta_threshold:
            return True

        if mouth_delta >= self.mouth_delta_threshold and center_motion >= self.motion_threshold * 0.35:
            return True

        if len(track["directions"]) >= 2 and center_motion >= self.motion_threshold:
            return True

        return False

    def _age_tracks(self, visible_tracks):
        expired_track_ids = []

        for track_id, track in self.tracks.items():
            if track_id in visible_tracks:
                continue

            track["missing_frames"] += 1
            if track["missing_frames"] > self.max_missing_frames:
                expired_track_ids.append(track_id)

        for track_id in expired_track_ids:
            self.tracks.pop(track_id, None)

    def _bbox_center(self, bbox):
        return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)

    def _distance(self, point_a, point_b):
        return ((point_a[0] - point_b[0]) ** 2 + (point_a[1] - point_b[1]) ** 2) ** 0.5
