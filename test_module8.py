import numpy as np
from modules.module7_dialogue_policy import DialoguePolicyController
from modules.module8_severity import SeverityPredictor

# Replay Module 7 session to get summary
controller = DialoguePolicyController(min_turns=4, max_turns=15)
simulated_turns = [
    {"severity": 0.20, "trend": "stable",     "dominant": "Text"},
    {"severity": 0.28, "trend": "increasing", "dominant": "Speech"},
    {"severity": 0.35, "trend": "increasing", "dominant": "Text"},
    {"severity": 0.52, "trend": "increasing", "dominant": "Text"},
    {"severity": 0.55, "trend": "stable",     "dominant": "Visual"},
    {"severity": 0.70, "trend": "increasing", "dominant": "Text"},
    {"severity": 0.72, "trend": "stable",     "dominant": "Text"},
    {"severity": 0.68, "trend": "decreasing", "dominant": "Speech"},
]
for sim in simulated_turns:
    controller.next_turn(
        severity_score=sim["severity"],
        trend=sim["trend"],
        dominant_modality=sim["dominant"]
    )
session_summary = controller.get_session_summary()

# Simulate fused representation from Module 6
np.random.seed(42)
fused_repr = np.random.randn(128).astype(np.float32) * 0.5

# Run severity prediction
predictor = SeverityPredictor(fused_dim=128, session_dim=16)

print("=" * 55)
print("  Module 8 — Depression Severity Prediction")
print("=" * 55)
result = predictor.predict(fused_repr, session_summary)

print("\n--- Clinical Assessment Report ---")
print(f"Depression probability : {result['depression_probability']:.2%}")
print(f"Label                  : {result['depression_label']}")
print(f"Severity class         : {result['severity_class']}")
print(f"PHQ-9 estimate         : {result['phq9_estimate']} / 27")
print(f"Clinical action        : {result['clinical_action']}")
print(f"Confidence             : {result['confidence']:.2%}")
print(f"\nSeverity probabilities :")
for label, prob in result["severity_probabilities"].items():
    bar = "█" * int(prob * 30)
    print(f"  {label:10s} : {prob:.4f}  {bar}")
print(f"\nSessions turns         : {result['session_turns']}")
print(f"Full coverage          : {result['domains_covered']}")