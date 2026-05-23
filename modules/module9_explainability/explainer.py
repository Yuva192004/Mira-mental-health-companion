import numpy as np


FEATURE_NAMES_ACOUSTIC = [
    "pitch_mean", "pitch_std", "pitch_range", "voiced_ratio",
    "jitter", "shimmer", "speaking_rate", "pause_ratio",
    "spectral_centroid", "spectral_bandwidth", "spectral_rolloff"
]

FEATURE_NAMES_SESSION = [
    "avg_severity", "max_severity", "final_severity", "severity_slope",
    "turn_count", "coverage_complete",
    "domain_mood", "domain_sleep", "domain_energy", "domain_anhedonia",
    "domain_concentration", "domain_social", "domain_worthlessness",
    "empathy_count", "escalate_flag", "raw_turn_count"
]

CLINICAL_EXPLANATIONS = {
    "avg_severity":       "Average depression signal across the session",
    "max_severity":       "Peak depression signal detected",
    "final_severity":     "Depression signal at end of session",
    "severity_slope":     "Whether depression signal increased over time",
    "domain_mood":        "Mood domain (sadness, hopelessness) was probed",
    "domain_sleep":       "Sleep disturbance domain was probed",
    "domain_energy":      "Energy and fatigue domain was probed",
    "domain_anhedonia":   "Loss of interest domain was probed",
    "domain_concentration": "Concentration difficulty was probed",
    "domain_social":      "Social withdrawal domain was probed",
    "domain_worthlessness": "Worthlessness and self-criticism was probed",
    "empathy_count":      "Proportion of turns requiring empathy responses",
    "escalate_flag":      "Safety escalation was triggered",
    "pitch_mean":         "Average vocal pitch — lower pitch linked to depression",
    "jitter":             "Pitch irregularity — higher jitter linked to depression",
    "shimmer":            "Amplitude irregularity — higher shimmer linked to depression",
    "speaking_rate":      "Speaking speed — slower rate linked to depression",
    "pause_ratio":        "Proportion of silence — more pauses linked to depression",
    "voiced_ratio":       "Proportion of voiced speech",
}


class DepressionExplainer:
    """
    Generates interpretable explanations for depression predictions.

    Methods:
    1. Attention weight analysis    — which modality drove the prediction
    2. Session feature importance   — which session features mattered most
    3. Acoustic feature analysis    — which vocal features were prominent
    4. Lexical analysis report      — which words indicated depression
    5. Dialogue strategy audit      — which questions were most informative
    6. Full clinical report         — combines all above for clinician output
    """

    def __init__(self):
        pass

    def explain_modality_weights(self, gate_weights, attn_weights):
        """
        Explains which modality the model relied on most and why.
        gate_weights : (3,) array — speech, text, visual weights
        attn_weights : dict of cross-modal attention weight arrays
        """
        modalities = ["Speech", "Text", "Visual"]
        dominant_idx = int(np.argmax(gate_weights))
        dominant = modalities[dominant_idx]

        explanation = {
            "dominant_modality": dominant,
            "gate_weights": {
                "Speech": round(float(gate_weights[0]), 4),
                "Text":   round(float(gate_weights[1]), 4),
                "Visual": round(float(gate_weights[2]), 4),
            },
            "interpretation": self._modality_interpretation(
                dominant, gate_weights
            ),
        }
        return explanation

    def _modality_interpretation(self, dominant, weights):
        """Generate clinician-readable modality interpretation."""
        if dominant == "Speech":
            return (
                "Vocal acoustic features were the strongest depression indicator. "
                "The model detected significant changes in pitch, speaking rate, "
                "or pause patterns consistent with depressive affect."
            )
        elif dominant == "Text":
            return (
                "Linguistic content was the strongest depression indicator. "
                "The model detected negative language patterns, hopelessness "
                "markers, or low emotional intensity in the participant's words."
            )
        else:
            return (
                "Facial expression features were the strongest depression indicator. "
                "The model detected reduced expressiveness, low eye engagement, "
                "or flat affect in the participant's facial behavior."
            )

    def explain_session_features(self, session_summary, top_n=5):
        """
        Ranks session features by their contribution to the prediction.
        Uses final severity and slope as primary signals.
        """
        if not session_summary:
            return {}

        severity_hist = [
            t["severity_score"]
            for t in session_summary.get("session_log", [])
        ]
        slope = 0.0
        if len(severity_hist) >= 2:
            x = np.arange(len(severity_hist))
            slope = float(np.polyfit(x, severity_hist, 1)[0])

        # Feature importance proxy — deviation from baseline (0.5)
        features = {
            "final_severity": abs(session_summary.get("final_severity", 0) - 0.5),
            "max_severity": abs(session_summary.get("max_severity", 0) - 0.5),
            "avg_severity": abs(session_summary.get("avg_severity", 0) - 0.5),
            "severity_slope": abs(slope) * 2,
            "escalate_flag": 1.0 if "escalate" in session_summary.get("strategies_used", []) else 0.0,
            "empathy_count": session_summary.get("strategies_used", []).count("empathy_response") / max(session_summary.get("total_turns", 1), 1),
        }

        # Add domain flags
        for domain, covered in session_summary.get("domains_covered", {}).items():
            features[f"domain_{domain}"] = float(covered)

        # Sort by importance
        ranked = sorted(features.items(), key=lambda x: x[1], reverse=True)[:top_n]

        result = []
        for name, importance in ranked:
            result.append({
                "feature": name,
                "importance": round(importance, 4),
                "explanation": CLINICAL_EXPLANATIONS.get(name, name),
            })

        return result

    def explain_acoustic_features(self, acoustic_features):
        """
        Highlights which acoustic features deviate from typical
        non-depressed speech patterns.
        """
        if not acoustic_features:
            return []

        flags = []

        pitch_stats = acoustic_features.get("pitch_stats", {})
        if pitch_stats.get("pitch_mean", 200) < 120:
            flags.append({
                "feature": "pitch_mean",
                "value": round(pitch_stats["pitch_mean"], 2),
                "flag": "LOW",
                "clinical_note": "Low pitch may indicate flat affect or psychomotor slowing"
            })

        if pitch_stats.get("pitch_range", 100) < 30:
            flags.append({
                "feature": "pitch_range",
                "value": round(pitch_stats["pitch_range"], 2),
                "flag": "LOW",
                "clinical_note": "Narrow pitch range suggests reduced vocal expressiveness"
            })

        jitter = acoustic_features.get("jitter", 0)
        if jitter > 0.02:
            flags.append({
                "feature": "jitter",
                "value": round(jitter, 5),
                "flag": "HIGH",
                "clinical_note": "High jitter indicates vocal instability or tension"
            })

        shimmer = acoustic_features.get("shimmer", 0)
        if shimmer > 0.15:
            flags.append({
                "feature": "shimmer",
                "value": round(shimmer, 5),
                "flag": "HIGH",
                "clinical_note": "High shimmer indicates amplitude irregularity in voice"
            })

        rate = acoustic_features.get("speaking_rate", 4)
        if rate < 2.0:
            flags.append({
                "feature": "speaking_rate",
                "value": round(rate, 2),
                "flag": "LOW",
                "clinical_note": "Slow speaking rate is a psychomotor depression indicator"
            })

        pause = acoustic_features.get("pause_ratio", 0)
        if pause > 0.3:
            flags.append({
                "feature": "pause_ratio",
                "value": round(pause, 4),
                "flag": "HIGH",
                "clinical_note": "High pause ratio indicates low energy or difficulty responding"
            })

        return flags

    def explain_lexical_features(self, nlp_results):
        """Highlights depression-relevant linguistic patterns."""
        if not nlp_results:
            return {}

        lexical = nlp_results.get("lexical", {})
        sentiment = nlp_results.get("sentiment", {})

        flags = []

        if lexical.get("hopelessness_count", 0) > 0:
            flags.append({
                "category": "Hopelessness language",
                "count": lexical["hopelessness_count"],
                "clinical_note": "Words indicating hopelessness or worthlessness detected"
            })

        if lexical.get("fatigue_count", 0) > 0:
            flags.append({
                "category": "Fatigue language",
                "count": lexical["fatigue_count"],
                "clinical_note": "Words indicating tiredness or low energy detected"
            })

        if lexical.get("anhedonia_count", 0) > 0:
            flags.append({
                "category": "Anhedonia language",
                "count": lexical["anhedonia_count"],
                "clinical_note": "Words indicating loss of interest or pleasure detected"
            })

        if lexical.get("social_withdrawal_count", 0) > 0:
            flags.append({
                "category": "Social withdrawal language",
                "count": lexical["social_withdrawal_count"],
                "clinical_note": "Words indicating isolation or avoidance detected"
            })

        return {
            "sentiment": sentiment.get("label", "UNKNOWN"),
            "negative_probability": round(
                sentiment.get("negative_probability", 0), 4
            ),
            "depression_density": round(
                lexical.get("depression_density", 0), 4
            ),
            "first_person_count": lexical.get("first_person_count", 0),
            "flags": flags,
        }

    def explain_dialogue_strategy(self, session_summary):
        """
        Audits which dialogue strategies were used and what they revealed.
        This is unique to your system — no other paper explains strategy effectiveness.
        """
        if not session_summary:
            return []

        log = session_summary.get("session_log", [])
        strategy_insights = []

        for turn in log:
            severity = turn.get("severity_score", 0)
            strategy = turn.get("strategy", "")
            domain = turn.get("domain", "")

            insight = {
                "turn": turn["turn"],
                "strategy": strategy,
                "domain": domain,
                "severity_at_turn": severity,
                "depth": turn.get("depth", 1),
            }

            # Flag turns where severity was high
            if severity >= 0.6:
                insight["clinical_flag"] = "HIGH severity detected at this turn"
            elif strategy == "empathy_response":
                insight["clinical_flag"] = "Empathy response triggered by severity rise"
            elif strategy == "escalate":
                insight["clinical_flag"] = "SAFETY ESCALATION triggered"
            else:
                insight["clinical_flag"] = None

            strategy_insights.append(insight)

        return strategy_insights

    def generate_clinical_report(self, prediction_result, session_summary,
                                  gate_weights, attn_weights,
                                  acoustic_features=None, nlp_results=None):
        """
        Generates the full explainability report for clinician review.
        Combines all explanation layers into one structured output.
        """
        print("[Module 9] Generating clinical explainability report...")

        report = {
            "prediction_summary": {
                "depression_label": prediction_result.get("depression_label"),
                "severity_class": prediction_result.get("severity_class"),
                "phq9_estimate": prediction_result.get("phq9_estimate"),
                "depression_probability": prediction_result.get("depression_probability"),
                "clinical_action": prediction_result.get("clinical_action"),
            },
            "modality_explanation": self.explain_modality_weights(
                gate_weights, attn_weights
            ),
            "top_session_features": self.explain_session_features(
                session_summary, top_n=5
            ),
            "acoustic_flags": self.explain_acoustic_features(acoustic_features),
            "lexical_analysis": self.explain_lexical_features(nlp_results),
            "dialogue_audit": self.explain_dialogue_strategy(session_summary),
        }

        print("[Module 9] Report generated successfully.")
        return report