import numpy as np
import librosa
import soundfile as sf
import os


class AudioPreprocessor:
    """
    Cleans raw audio from Module 1 before feature extraction.
    Steps: load → normalize → remove silence → trim edges
    """

    def __init__(self, sample_rate=16000, top_db=30):
        self.sample_rate = sample_rate
        self.top_db = top_db  # silence threshold in decibels

    def load(self, audio_path):
        """Load audio file and resample to target rate."""
        audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        print(f"[Module 2] Loaded audio: {len(audio)/self.sample_rate:.2f}s @ {self.sample_rate}Hz")
        return audio

    def normalize(self, audio):
        """Normalize amplitude to [-1, 1]."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio

    def remove_silence(self, audio):
        """Strip leading/trailing silence and internal long pauses."""
        intervals = librosa.effects.split(audio, top_db=self.top_db)
        if len(intervals) == 0:
            print("[Module 2] Warning: Audio appears to be silent.")
            return audio
        cleaned = np.concatenate([audio[s:e] for s, e in intervals])
        original_dur = len(audio) / self.sample_rate
        cleaned_dur = len(cleaned) / self.sample_rate
        print(f"[Module 2] Silence removed: {original_dur:.2f}s → {cleaned_dur:.2f}s")
        return cleaned

    def preprocess(self, audio_path):
        """Full preprocessing pipeline — returns clean audio array."""
        audio = self.load(audio_path)
        audio = self.normalize(audio)
        audio = self.remove_silence(audio)
        return audio

    def save(self, audio, output_path):
        """Save preprocessed audio for inspection or downstream use."""
        sf.write(output_path, audio, self.sample_rate)
        print(f"[Module 2] Preprocessed audio saved: {output_path}")