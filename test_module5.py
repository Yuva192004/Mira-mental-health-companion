import numpy as np
from modules.module5_temporal import TemporalEncoder
from modules.module5_temporal.temporal_encoder import DepressionTrajectoryAnalyzer

# Simulate a 5-turn conversation session
# In the real system these come from Modules 2, 3, 4 per turn
N_TURNS = 5
ACOUSTIC_DIM = 120
TEXT_DIM = 768
VISUAL_DIM = 64

print("--- Simulating 5-turn conversation session ---")
print(f"Acoustic dim : {ACOUSTIC_DIM} (MFCC mean vectors)")
print(f"Text dim     : {TEXT_DIM} (DistilBERT embeddings)")
print(f"Visual dim   : {VISUAL_DIM} (Vision Mamba embeddings)")

# Simulate gradually worsening depression signal across turns
np.random.seed(42)
acoustic_vectors = [np.random.randn(ACOUSTIC_DIM) * (1 + i * 0.1) for i in range(N_TURNS)]
text_vectors = [np.random.randn(TEXT_DIM) * (1 + i * 0.15) for i in range(N_TURNS)]
visual_vectors = [np.random.randn(VISUAL_DIM) * (1 + i * 0.2) for i in range(N_TURNS)]

# Step 1: Temporal encoding
encoder = TemporalEncoder(
    acoustic_dim=ACOUSTIC_DIM,
    text_dim=TEXT_DIM,
    visual_dim=VISUAL_DIM,
    hidden_dim=128
)

print("\n--- Temporal Encoding ---")
temporal_emb, pooled_emb = encoder.encode_session(
    acoustic_vectors, text_vectors, visual_vectors
)

print(f"\nPooled embedding sample : {pooled_emb[:5].round(4)}")

# Step 2: Trajectory analysis
print("\n--- Depression Trajectory Analysis ---")
analyzer = DepressionTrajectoryAnalyzer(window_size=2)
trajectory, trend = analyzer.compute_trajectory(temporal_emb)

print(f"Trajectory values : {[round(v, 3) for v in trajectory]}")
print(f"Trend direction   : {trend}")

# Step 3: Policy signal for Module 7
print("\n--- Policy Signal for Dialogue Controller ---")
policy = analyzer.get_policy_signal(temporal_emb, current_severity=0.65)
print(f"Trend             : {policy['trend']}")
print(f"Volatility        : {policy['volatility']}")
print(f"Current norm      : {policy['current_norm']}")
print(f"Recommendation    : {policy['recommendation']}")