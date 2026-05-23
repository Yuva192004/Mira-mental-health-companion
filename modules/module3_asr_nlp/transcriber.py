import whisper
import os


class SpeechTranscriber:
    """
    Converts cleaned audio to text using OpenAI Whisper.
    Uses 'base' model by default — fast enough for real-time use.
    Upgrade to 'medium' for better accuracy in your final system.
    """

    def __init__(self, model_size="base"):
        print(f"[Module 3] Loading Whisper model: {model_size}")
        self.model = whisper.load_model(model_size)
        print(f"[Module 3] Whisper ready.")

    def transcribe(self, audio_path, language="en"):
        """
        Transcribe audio file to text.
        Returns full result dict with text + word-level timestamps.
        """
        print(f"[Module 3] Transcribing: {audio_path}")
        result = self.model.transcribe(
            audio_path,
            language=language,
            word_timestamps=True,
            verbose=False
        )
        transcript = result["text"].strip()
        segments = result["segments"]

        print(f"[Module 3] Transcript: {transcript}")
        return {
            "transcript": transcript,
            "segments": segments,       # list of timed sentence segments
            "language": result["language"],
        }

    def transcribe_audio_array(self, audio_array, sample_rate=16000):
        """
        Transcribe directly from a numpy array (for real-time use).
        audio_array: float32 numpy array at 16kHz
        """
        import numpy as np
        # Whisper expects float32 at 16kHz
        audio = audio_array.astype(np.float32)
        result = self.model.transcribe(audio, language="en", verbose=False)
        return result["text"].strip()