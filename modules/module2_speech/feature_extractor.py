import numpy as np
import librosa


class AcousticFeatureExtractor:
    """
    Extracts depression-relevant acoustic features from clean audio.

    Features extracted:
    - MFCCs (40 coefficients)         — vocal tract shape
    - Pitch (F0) + statistics          — monotone speech in depression
    - Jitter                           — pitch irregularity
    - Shimmer                          — amplitude irregularity
    - Speaking rate                    — slow speech in depression
    - Pause ratio                      — long pauses signal low energy
    - Spectral features                — energy distribution
    """

    def __init__(self, sample_rate=16000, n_mfcc=40, frame_length=0.025, hop_length=0.010):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.frame_length = int(frame_length * sample_rate)  # 400 samples
        self.hop_length_samples = int(hop_length * sample_rate)   # 160 samples

    def extract_mfcc(self, audio):
        """Extract MFCC + delta + delta-delta (120 total features per frame)."""
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.frame_length,
            hop_length=self.hop_length_samples
        )
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        return np.vstack([mfcc, delta, delta2])  # shape: (120, T)

    def extract_pitch(self, audio):
        """Extract fundamental frequency (F0) over time."""
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=self.sample_rate,
            hop_length=self.hop_length_samples
        )
        # Replace NaN (unvoiced) with 0
        f0 = np.nan_to_num(f0)
        stats = {
            "pitch_mean": float(np.mean(f0[f0 > 0])) if np.any(f0 > 0) else 0.0,
            "pitch_std": float(np.std(f0[f0 > 0])) if np.any(f0 > 0) else 0.0,
            "pitch_range": float(np.ptp(f0[f0 > 0])) if np.any(f0 > 0) else 0.0,
            "voiced_ratio": float(np.mean(voiced_flag)),
        }
        return f0, stats

    def extract_jitter(self, f0):
        """
        Jitter = average absolute difference between consecutive pitch periods.
        Higher jitter = more irregular pitch = depression indicator.
        """
        voiced = f0[f0 > 0]
        if len(voiced) < 2:
            return 0.0
        periods = 1.0 / voiced
        jitter = np.mean(np.abs(np.diff(periods))) / np.mean(periods)
        return float(jitter)

    def extract_shimmer(self, audio):
        """
        Shimmer = amplitude variation between consecutive voiced frames.
        Higher shimmer = unstable voice = depression indicator.
        """
        rms = librosa.feature.rms(
            y=audio,
            frame_length=self.frame_length,
            hop_length=self.hop_length_samples
        )[0]
        if len(rms) < 2:
            return 0.0
        shimmer = np.mean(np.abs(np.diff(rms))) / (np.mean(rms) + 1e-8)
        return float(shimmer)

    def extract_speaking_rate(self, audio):
        """
        Estimate syllable rate as a proxy for speaking rate.
        Depressed speakers tend to speak more slowly.
        """
        onset_frames = librosa.onset.onset_detect(
            y=audio,
            sr=self.sample_rate,
            hop_length=self.hop_length_samples
        )
        duration = len(audio) / self.sample_rate
        rate = len(onset_frames) / duration if duration > 0 else 0.0
        return float(rate)

    def extract_pause_ratio(self, audio, top_db=30):
        """
        Ratio of silence to total duration.
        Depressed speakers have more and longer pauses.
        """
        intervals = librosa.effects.split(audio, top_db=top_db)
        voiced_samples = sum(e - s for s, e in intervals)
        pause_ratio = 1.0 - (voiced_samples / len(audio))
        return float(pause_ratio)

    def extract_spectral_features(self, audio):
        """Spectral centroid, bandwidth, rolloff — energy distribution."""
        centroid = librosa.feature.spectral_centroid(
            y=audio, sr=self.sample_rate,
            hop_length=self.hop_length_samples
        )[0]
        bandwidth = librosa.feature.spectral_bandwidth(
            y=audio, sr=self.sample_rate,
            hop_length=self.hop_length_samples
        )[0]
        rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sample_rate,
            hop_length=self.hop_length_samples
        )[0]
        return {
            "spectral_centroid_mean": float(np.mean(centroid)),
            "spectral_bandwidth_mean": float(np.mean(bandwidth)),
            "spectral_rolloff_mean": float(np.mean(rolloff)),
        }

    def extract_all(self, audio):
        """
        Run full feature extraction pipeline.
        Returns a feature dictionary ready for downstream modules.
        """
        print("[Module 2] Extracting acoustic features...")

        mfcc = self.extract_mfcc(audio)
        f0, pitch_stats = self.extract_pitch(audio)
        jitter = self.extract_jitter(f0)
        shimmer = self.extract_shimmer(audio)
        speaking_rate = self.extract_speaking_rate(audio)
        pause_ratio = self.extract_pause_ratio(audio)
        spectral = self.extract_spectral_features(audio)

        features = {
            "mfcc": mfcc,                    # (120, T) array
            "f0": f0,                        # (T,) pitch contour
            "pitch_stats": pitch_stats,
            "jitter": jitter,
            "shimmer": shimmer,
            "speaking_rate": speaking_rate,
            "pause_ratio": pause_ratio,
            "spectral": spectral,
        }

        print(f"[Module 2] MFCC shape: {mfcc.shape}")
        print(f"[Module 2] Pitch mean: {pitch_stats['pitch_mean']:.2f} Hz")
        print(f"[Module 2] Jitter: {jitter:.5f}")
        print(f"[Module 2] Shimmer: {shimmer:.5f}")
        print(f"[Module 2] Speaking rate: {speaking_rate:.2f} onsets/sec")
        print(f"[Module 2] Pause ratio: {pause_ratio:.2%}")

        return features