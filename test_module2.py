import numpy as np
from modules.module2_speech import AudioPreprocessor, AcousticFeatureExtractor

# Point this to the audio file saved by Module 1
AUDIO_PATH = "outputs/20260523_112707/audio.wav"

preprocessor = AudioPreprocessor(sample_rate=16000)
extractor = AcousticFeatureExtractor(sample_rate=16000)

# Step 1: Preprocess
clean_audio = preprocessor.preprocess(AUDIO_PATH)

# Save preprocessed audio alongside original
preprocessor.save(clean_audio, "outputs/20260523_112707/audio_clean.wav")

# Step 2: Extract features
features = extractor.extract_all(clean_audio)

# Step 3: Quick summary
print("\n--- Feature Summary ---")
print(f"MFCC matrix shape  : {features['mfcc'].shape}")
print(f"Pitch range (Hz)   : {features['pitch_stats']['pitch_range']:.2f}")
print(f"Voiced ratio       : {features['pitch_stats']['voiced_ratio']:.2%}")
print(f"Jitter             : {features['jitter']:.6f}")
print(f"Shimmer            : {features['shimmer']:.6f}")
print(f"Speaking rate      : {features['speaking_rate']:.2f} onsets/sec")
print(f"Pause ratio        : {features['pause_ratio']:.2%}")
print(f"Spectral centroid  : {features['spectral']['spectral_centroid_mean']:.2f} Hz")