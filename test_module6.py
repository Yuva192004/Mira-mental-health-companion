import numpy as np
from modules.module6_fusion import CrossModalAttentionFusion

# Simulate inputs from Modules 2, 3, 4, 5
# In the real pipeline these come from actual session data
np.random.seed(42)

ACOUSTIC_DIM = 128    # Module 5 pooled temporal embedding
TEXT_DIM = 768        # Module 3 DistilBERT embedding
VISUAL_DIM = 64       # Module 4 Vision Mamba pooled embedding

print("--- Simulating module outputs ---")
acoustic = np.random.randn(ACOUSTIC_DIM).astype(np.float32)
text = np.random.randn(TEXT_DIM).astype(np.float32)
visual = np.random.randn(VISUAL_DIM).astype(np.float32)

# Initialize fusion module
fusion = CrossModalAttentionFusion(
    acoustic_dim=ACOUSTIC_DIM,
    text_dim=TEXT_DIM,
    visual_dim=VISUAL_DIM,
    hidden_dim=128,
    n_heads=4
)

print("\n--- Cross-Modal Attention Fusion ---")
result = fusion.fuse(acoustic, text, visual)

print(f"\n--- Fusion Output Summary ---")
print(f"Fused repr shape    : {result['fused_repr'].shape}")
print(f"Severity score      : {result['severity_score']:.4f}")
print(f"Dominant modality   : {result['dominant_modality']}")
print(f"Gate weights        : Speech={result['gate_weights'][0]:.4f}  "
      f"Text={result['gate_weights'][1]:.4f}  "
      f"Visual={result['gate_weights'][2]:.4f}")
print(f"Fused repr sample   : {result['fused_repr'][:5].round(4)}")

# Test with a depression-heavy signal
print("\n--- Testing with high depression signal ---")
# Simulate strong negative text, flat voice, low visual affect
dep_acoustic = np.random.randn(ACOUSTIC_DIM).astype(np.float32) * 0.3
dep_text = np.random.randn(TEXT_DIM).astype(np.float32) * 2.5
dep_visual = np.zeros(VISUAL_DIM).astype(np.float32)

dep_result = fusion.fuse(dep_acoustic, dep_text, dep_visual)
print(f"Depression severity : {dep_result['severity_score']:.4f}")
print(f"Dominant modality   : {dep_result['dominant_modality']}")