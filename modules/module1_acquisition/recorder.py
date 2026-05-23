import cv2
import sounddevice as sd
import soundfile as sf
import numpy as np
import threading
import queue
import time
import os
from datetime import datetime


class MultimodalRecorder:
    """
    Captures synchronized audio + video from microphone and webcam.
    Saves to session folder and returns file paths for downstream modules.
    """

    def __init__(self, output_dir="outputs", sample_rate=16000, channels=1):
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        self.channels = channels
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.audio_frames = []
        self.video_frames = []

    def _audio_callback(self, indata, frames, time_info, status):
        """Called by sounddevice for each audio chunk."""
        if self.is_recording:
            self.audio_queue.put(indata.copy())

    def start_recording(self, session_id=None):
        """Start capturing audio and video simultaneously."""
        if session_id is None:
            session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        session_folder = os.path.join(self.output_dir, session_id)
        os.makedirs(session_folder, exist_ok=True)

        self.audio_frames = []
        self.video_frames = []
        self.is_recording = True

        # Start audio stream
        self.audio_stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            callback=self._audio_callback,
            dtype="float32"
        )
        self.audio_stream.start()

        # Start video capture in a separate thread
        self.cap = cv2.VideoCapture(0)
        self.video_thread = threading.Thread(
            target=self._capture_video, daemon=True
        )
        self.video_thread.start()

        print(f"[Module 1] Recording started — session: {session_id}")
        return session_id, session_folder

    def _capture_video(self):
        """Continuously capture webcam frames while recording."""
        while self.is_recording:
            ret, frame = self.cap.read()
            if ret:
                timestamp = time.time()
                self.video_frames.append((timestamp, frame))
            time.sleep(1 / 30)  # ~30 FPS

    def stop_recording(self, session_folder):
        """Stop recording and save all captured data."""
        self.is_recording = False
        time.sleep(0.3)  # allow threads to flush

        # Stop audio
        self.audio_stream.stop()
        self.audio_stream.close()

        # Collect audio from queue
        while not self.audio_queue.empty():
            self.audio_frames.append(self.audio_queue.get())

        # Stop video
        self.cap.release()

        # Save audio
        audio_path = os.path.join(session_folder, "audio.wav")
        if self.audio_frames:
            audio_data = np.concatenate(self.audio_frames, axis=0)
            sf.write(audio_path, audio_data, self.sample_rate)
            print(f"[Module 1] Audio saved: {audio_path}")
        else:
            audio_path = None
            print("[Module 1] Warning: No audio captured.")

        # Save video
        video_path = os.path.join(session_folder, "video.avi")
        if self.video_frames:
            h, w, _ = self.video_frames[0][1].shape
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            out = cv2.VideoWriter(video_path, fourcc, 30.0, (w, h))
            for _, frame in self.video_frames:
                out.write(frame)
            out.release()
            print(f"[Module 1] Video saved: {video_path}")
        else:
            video_path = None
            print("[Module 1] Warning: No video captured.")

        return audio_path, video_path