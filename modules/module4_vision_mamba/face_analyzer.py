import cv2
import mediapipe as mp
import numpy as np


class FaceAnalyzer:
    """
    Extracts frame-level facial features using MediaPipe FaceMesh.

    Features per frame:
    - 468 landmark coordinates (x, y, z)
    - Eye aspect ratio (blink detection)
    - Mouth aspect ratio (low affect / flat expression)
    - Head pose (pitch, yaw, roll)
    - Eyebrow raise (emotional expressiveness)
    - Action Unit proxies (sadness, tension, disengagement)
    """

    def __init__(self, max_faces=1):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # MediaPipe landmark indices for key regions
        # Left eye
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.LEFT_EYE_VERTICAL = [386, 374]
        self.LEFT_EYE_HORIZONTAL = [263, 362]

        # Right eye
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_VERTICAL = [159, 145]
        self.RIGHT_EYE_HORIZONTAL = [133, 33]

        # Mouth
        self.MOUTH_VERTICAL = [13, 14]
        self.MOUTH_HORIZONTAL = [78, 308]

        # Eyebrows
        self.LEFT_EYEBROW = [336, 296, 334, 293, 300]
        self.RIGHT_EYEBROW = [70, 63, 105, 66, 107]

        # Nose tip (for head pose reference)
        self.NOSE_TIP = 1
        self.CHIN = 152
        self.LEFT_EAR = 234
        self.RIGHT_EAR = 454
        self.LEFT_EYE_CORNER = 263
        self.RIGHT_EYE_CORNER = 33

    def _landmark_to_array(self, landmarks, indices, w, h):
        """Convert specific landmark indices to pixel coordinates."""
        points = []
        for idx in indices:
            lm = landmarks[idx]
            points.append([lm.x * w, lm.y * h])
        return np.array(points)

    def _eye_aspect_ratio(self, landmarks, vertical_ids, horizontal_ids, w, h):
        """
        EAR = vertical distance / horizontal distance.
        Low EAR = eyes closed / drooping (fatigue/depression indicator).
        """
        v = self._landmark_to_array(landmarks, vertical_ids, w, h)
        ho = self._landmark_to_array(landmarks, horizontal_ids, w, h)
        vertical_dist = np.linalg.norm(v[0] - v[1])
        horizontal_dist = np.linalg.norm(ho[0] - ho[1])
        ear = vertical_dist / (horizontal_dist + 1e-6)
        return float(ear)

    def _mouth_aspect_ratio(self, landmarks, w, h):
        """
        MAR = mouth opening ratio.
        Flat/closed mouth = low affect = depression indicator.
        """
        v = self._landmark_to_array(landmarks, self.MOUTH_VERTICAL, w, h)
        ho = self._landmark_to_array(landmarks, self.MOUTH_HORIZONTAL, w, h)
        vertical_dist = np.linalg.norm(v[0] - v[1])
        horizontal_dist = np.linalg.norm(ho[0] - ho[1])
        mar = vertical_dist / (horizontal_dist + 1e-6)
        return float(mar)

    def _eyebrow_raise(self, landmarks, w, h):
        """
        Eyebrow height relative to eye position.
        Low raise = reduced expressiveness = depression indicator.
        """
        left_brow = np.mean(
            self._landmark_to_array(landmarks, self.LEFT_EYEBROW, w, h), axis=0
        )
        right_brow = np.mean(
            self._landmark_to_array(landmarks, self.RIGHT_EYEBROW, w, h), axis=0
        )
        left_eye = np.mean(
            self._landmark_to_array(landmarks, self.LEFT_EYE_VERTICAL, w, h), axis=0
        )
        right_eye = np.mean(
            self._landmark_to_array(landmarks, self.RIGHT_EYE_VERTICAL, w, h), axis=0
        )
        left_raise = left_eye[1] - left_brow[1]   # positive = brow above eye
        right_raise = right_eye[1] - right_brow[1]
        return float((left_raise + right_raise) / 2)

    def _head_pose(self, landmarks, w, h):
        """
        Estimate head pose as yaw proxy using ear distance asymmetry.
        Downward head tilt and looking away = disengagement indicators.
        """
        nose = landmarks[self.NOSE_TIP]
        chin = landmarks[self.CHIN]
        left_ear = landmarks[self.LEFT_EAR]
        right_ear = landmarks[self.RIGHT_EAR]

        # Yaw: asymmetry between left and right ear distances to nose
        left_dist = abs(nose.x - left_ear.x)
        right_dist = abs(nose.x - right_ear.x)
        yaw = float(right_dist - left_dist)

        # Pitch: nose to chin vertical ratio
        nose_y = nose.y * h
        chin_y = chin.y * h
        pitch = float(chin_y - nose_y) / h

        return {"yaw": yaw, "pitch": pitch}

    def extract_frame_features(self, frame):
        """
        Process a single video frame and extract all facial features.
        Returns None if no face detected.
        """
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark

        # Extract all features
        left_ear = self._eye_aspect_ratio(
            landmarks, self.LEFT_EYE_VERTICAL, self.LEFT_EYE_HORIZONTAL, w, h
        )
        right_ear = self._eye_aspect_ratio(
            landmarks, self.RIGHT_EYE_VERTICAL, self.RIGHT_EYE_HORIZONTAL, w, h
        )
        mar = self._mouth_aspect_ratio(landmarks, w, h)
        brow_raise = self._eyebrow_raise(landmarks, w, h)
        head_pose = self._head_pose(landmarks, w, h)

        # Raw landmark array (flattened x,y,z for all 468 points)
        raw_landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks]
        ).flatten()  # shape: (1404,)

        return {
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": (left_ear + right_ear) / 2,
            "mar": mar,
            "brow_raise": brow_raise,
            "yaw": head_pose["yaw"],
            "pitch": head_pose["pitch"],
            "landmarks": raw_landmarks,     # (1404,) for deep model input
        }

    def process_video(self, video_path, max_frames=300, skip_frames=2):
        """
        Process entire video file and extract per-frame features.

        max_frames: cap at 300 frames (~10 seconds at 30fps)
        skip_frames: process every Nth frame to speed things up
        Returns list of frame feature dicts + summary statistics.
        """
        print(f"[Module 4] Processing video: {video_path}")
        cap = cv2.VideoCapture(video_path)
        frame_features = []
        frame_count = 0
        processed = 0

        while cap.isOpened() and processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % skip_frames == 0:
                features = self.extract_frame_features(frame)
                if features is not None:
                    frame_features.append(features)
                    processed += 1
            frame_count += 1

        cap.release()
        print(f"[Module 4] Processed {processed} frames from {frame_count} total")

        if not frame_features:
            print("[Module 4] Warning: No faces detected in video.")
            return [], {}

        # Compute session-level summary statistics
        ears = [f["avg_ear"] for f in frame_features]
        mars = [f["mar"] for f in frame_features]
        brows = [f["brow_raise"] for f in frame_features]
        yaws = [f["yaw"] for f in frame_features]
        pitches = [f["pitch"] for f in frame_features]

        summary = {
            "total_frames": processed,
            "ear_mean": float(np.mean(ears)),
            "ear_std": float(np.std(ears)),
            "mar_mean": float(np.mean(mars)),
            "brow_raise_mean": float(np.mean(brows)),
            "yaw_mean": float(np.mean(yaws)),
            "pitch_mean": float(np.mean(pitches)),
            "low_ear_ratio": float(np.mean([e < 0.2 for e in ears])),
        }

        print(f"[Module 4] EAR mean       : {summary['ear_mean']:.4f}")
        print(f"[Module 4] MAR mean       : {summary['mar_mean']:.4f}")
        print(f"[Module 4] Brow raise mean: {summary['brow_raise_mean']:.4f}")
        print(f"[Module 4] Low EAR ratio  : {summary['low_ear_ratio']:.2%}")

        return frame_features, summary