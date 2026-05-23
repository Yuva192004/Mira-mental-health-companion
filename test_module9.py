import numpy as np
from modules.module7_dialogue_policy import DialoguePolicyController
from modules.module8_severity import SeverityPredictor
from modules.module9_explainability import DepressionExplainer

# Rebuild session from Module 7
controller = DialoguePolicyController(min_turns=4, max_turns=15)
simulated_turns = [
    {"severity_score": 0.20, "trend": "stable",     "dominant_modality": "Text"},
    {"severity_score": 0.28, "trend": "increasing", "dominant_modality": "Speech"},
    {"severity_score": 0.35, "trend": "increasing", "dominant_modality": "Text"},
    {"severity_score": 0.52, "trend": "increasing", "dominant_modality": "Text"},
    {"severity_score": 0.55, "trend": "stable",     "dominant_modality": "Visual"},
    {"severity_score": 0.70, "trend": "increasing", "dominant_modality": "Text"},
    {"severity_score": 0.72, "trend": "stable",     "dominant_modality": "Text"},
    {"severity_score": 0.68, "trend": "decreasing", "dominant_modality": "Speech"},
]
for sim in simulated_turns:
    controller.next_turn(**sim)
session_summary = controller.get_session_summary()

# Module 8 prediction
np.random.seed(42)
fused_repr = np.random.randn(128).astype(np.float32) * 0.5
predictor = SeverityPredictor(fused_dim=128, session_dim=16)
prediction = predictor.predict(fused_repr, session_summary)

# Simulate gate and attention weights from Module 6
gate_weights = np.array([0.16, 0.55, 0.29])
attn_weights = {
    "speech_to_text": np.array([[0.82]]),
    "text_to_visual": np.array([[0.61]]),
    "visual_to_speech": np.array([[0.44]]),
}

# Simulate acoustic features from Module 2
acoustic_features = {
    "pitch_stats": {"pitch_mean": 74.1, "pitch_range": 16.5, "voiced_ratio": 0.50},
    "jitter": 0.0142,
    "shimmer": 0.1415,
    "speaking_rate": 0.51,
    "pause_ratio": 0.00,
}

# Simulate NLP results from Module 3
nlp_results = {
    "sentiment": {"label": "NEGATIVE", "score": 0.99, "negative_probability": 0.99},
    "lexical": {
        "hopelessness_count": 3,
        "fatigue_count": 3,
        "anhedonia_count": 1,
        "social_withdrawal_count": 1,
        "depression_density": 0.269,
        "first_person_count": 5,
    }
}

# Generate report
explainer = DepressionExplainer()
report = explainer.generate_clinical_report(
    prediction_result=prediction,
    session_summary=session_summary,
    gate_weights=gate_weights,
    attn_weights=attn_weights,
    acoustic_features=acoustic_features,
    nlp_results=nlp_results
)

print("\n" + "=" * 55)
print("  Module 9 — Clinical Explainability Report")
print("=" * 55)

s = report["prediction_summary"]
print(f"\nPrediction Summary")
print(f"  Label          : {s['depression_label']}")
print(f"  Severity       : {s['severity_class']}")
print(f"  PHQ-9 estimate : {s['phq9_estimate']} / 27")
print(f"  Action         : {s['clinical_action']}")

m = report["modality_explanation"]
print(f"\nModality Explanation")
print(f"  Dominant       : {m['dominant_modality']}")
print(f"  Weights        : {m['gate_weights']}")
print(f"  Interpretation : {m['interpretation'][:80]}...")

print(f"\nTop Session Features")
for f in report["top_session_features"]:
    print(f"  {f['feature']:25s} importance={f['importance']:.4f}")
    print(f"    → {f['explanation']}")

print(f"\nAcoustic Flags")
if report["acoustic_flags"]:
    for f in report["acoustic_flags"]:
        print(f"  [{f['flag']}] {f['feature']} = {f['value']}")
        print(f"    → {f['clinical_note']}")
else:
    print("  No acoustic flags raised.")

print(f"\nLexical Analysis")
lex = report["lexical_analysis"]
print(f"  Sentiment          : {lex['sentiment']}")
print(f"  Negative prob      : {lex['negative_probability']:.2%}")
print(f"  Depression density : {lex['depression_density']}")
for flag in lex["flags"]:
    print(f"  [{flag['category']}] count={flag['count']}")

print(f"\nDialogue Strategy Audit")
for turn in report["dialogue_audit"]:
    flag = f"  *** {turn['clinical_flag']}" if turn["clinical_flag"] else ""
    print(f"  Turn {turn['turn']:02d} | {turn['strategy']:25s} | "
          f"sev={turn['severity_at_turn']:.2f}{flag}")