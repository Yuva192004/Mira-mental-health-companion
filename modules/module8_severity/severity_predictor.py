import torch
import torch.nn as nn
import numpy as np


# PHQ-9 severity bands
PHQ9_BANDS = {
    "minimal":  {"range": (0, 4),   "score_range": (0.00, 0.25), "action": "Monitor"},
    "mild":     {"range": (5, 9),   "score_range": (0.25, 0.50), "action": "Watchful waiting"},
    "moderate": {"range": (10, 14), "score_range": (0.50, 0.75), "action": "Treatment plan recommended"},
    "severe":   {"range": (15, 27), "score_range": (0.75, 1.00), "action": "Immediate clinical referral"},
}


class SeverityClassifier(nn.Module):
    """
    Final classification and regression head.

    Takes the fused multimodal representation from Module 6
    and the session summary features from Module 7 and outputs:
    - Binary classification: depressed / non-depressed
    - 4-class severity: minimal / mild / moderate / severe
    - PHQ-9 score regression: continuous 0-27 estimate
    - Depression probability: calibrated [0, 1] score
    """

    def __init__(self, fused_dim=128, session_dim=16, hidden_dim=64):
        super().__init__()

        self.input_dim = fused_dim + session_dim

        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        # Binary head: depressed / non-depressed
        self.binary_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # 4-class severity head
        self.severity_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 4)        # logits for 4 classes
        )

        # PHQ-9 regression head (0-27 scale)
        self.phq9_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()            # scale to [0,1] then multiply by 27
        )

    def forward(self, fused, session_features):
        """
        fused           : (batch, fused_dim)
        session_features: (batch, session_dim)
        """
        x = torch.cat([fused, session_features], dim=-1)
        x = self.backbone(x)

        binary_prob = self.binary_head(x)           # (B, 1)
        severity_logits = self.severity_head(x)     # (B, 4)
        phq9_raw = self.phq9_head(x)               # (B, 1)
        phq9_score = phq9_raw * 27.0               # scale to PHQ-9 range

        return binary_prob, severity_logits, phq9_score


class SeverityPredictor:
    """
    Wraps the classifier with session feature engineering and
    produces the final clinical assessment output.

    Session features extracted from Module 7 summary:
    - avg/max/final severity scores
    - severity trajectory slope
    - turn count
    - domain coverage flags (7 domains)
    - strategy distribution
    """

    SEVERITY_LABELS = ["minimal", "mild", "moderate", "severe"]

    def __init__(self, fused_dim=128, session_dim=16):
        self.classifier = SeverityClassifier(
            fused_dim=fused_dim,
            session_dim=session_dim
        )
        self.classifier.eval()
        self.fused_dim = fused_dim
        self.session_dim = session_dim

    def _extract_session_features(self, session_summary):
        """
        Convert Module 7 session summary into a fixed-length
        feature vector for the classifier.
        Returns a (session_dim,) numpy array.
        """
        if not session_summary:
            return np.zeros(self.session_dim, dtype=np.float32)

        severity_hist = [
            t["severity_score"]
            for t in session_summary.get("session_log", [])
        ]

        # Severity statistics
        avg_sev = session_summary.get("avg_severity", 0.0)
        max_sev = session_summary.get("max_severity", 0.0)
        final_sev = session_summary.get("final_severity", 0.0)

        # Trajectory slope
        if len(severity_hist) >= 2:
            x = np.arange(len(severity_hist))
            slope = float(np.polyfit(x, severity_hist, 1)[0])
        else:
            slope = 0.0

        # Session metadata
        total_turns = session_summary.get("total_turns", 0) / 20.0  # normalize
        coverage = float(session_summary.get("coverage_complete", False))

        # Domain coverage flags (7 values)
        domain_cov = session_summary.get("domains_covered", {})
        domain_flags = [
            float(domain_cov.get("mood", False)),
            float(domain_cov.get("sleep", False)),
            float(domain_cov.get("energy", False)),
            float(domain_cov.get("anhedonia", False)),
            float(domain_cov.get("concentration", False)),
            float(domain_cov.get("social", False)),
            float(domain_cov.get("worthlessness", False)),
        ]

        # Strategy counts (normalized)
        strategies = session_summary.get("strategies_used", [])
        empathy_count = strategies.count("empathy_response") / max(len(strategies), 1)
        escalate_flag = float("escalate" in strategies)

        features = np.array([
            avg_sev,            # 1
            max_sev,            # 2
            final_sev,          # 3
            slope,              # 4
            total_turns,        # 5
            coverage,           # 6
            *domain_flags,      # 7-13 (7 values)
            empathy_count,      # 14
            escalate_flag,      # 15
            float(len(severity_hist)) / 20.0,  # 16 — raw turn count normalized
        ], dtype=np.float32)   # total: 16 features

        return features

    def predict(self, fused_repr, session_summary):
        """
        Full prediction pipeline.

        fused_repr      : (128,) numpy array from Module 6
        session_summary : dict from Module 7 get_session_summary()

        Returns clinical assessment dict.
        """
        print("[Module 8] Running severity prediction...")

        # Prepare inputs
        session_features = self._extract_session_features(session_summary)

        fused_t = torch.tensor(fused_repr, dtype=torch.float32).unsqueeze(0)
        session_t = torch.tensor(session_features, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            binary_prob, severity_logits, phq9_score = self.classifier(
                fused_t, session_t
            )

        # Convert outputs
        dep_prob = float(binary_prob.squeeze())
        dep_label = "Depressed" if dep_prob >= 0.5 else "Non-depressed"

        severity_probs = torch.softmax(severity_logits, dim=-1).squeeze().numpy()
        severity_class = int(np.argmax(severity_probs))
        severity_label = self.SEVERITY_LABELS[severity_class]

        phq9_est = float(phq9_score.squeeze())

        # Clinical action
        band = PHQ9_BANDS.get(severity_label, PHQ9_BANDS["minimal"])
        clinical_action = band["action"]

        # Confidence: max severity class probability
        confidence = float(np.max(severity_probs))

        result = {
            "depression_probability": round(dep_prob, 4),
            "depression_label": dep_label,
            "severity_class": severity_label,
            "severity_probabilities": {
                "minimal":  round(float(severity_probs[0]), 4),
                "mild":     round(float(severity_probs[1]), 4),
                "moderate": round(float(severity_probs[2]), 4),
                "severe":   round(float(severity_probs[3]), 4),
            },
            "phq9_estimate": round(phq9_est, 1),
            "clinical_action": clinical_action,
            "confidence": round(confidence, 4),
            "session_turns": session_summary.get("total_turns", 0),
            "domains_covered": session_summary.get("coverage_complete", False),
        }

        # Print assessment
        print(f"[Module 8] Depression probability : {dep_prob:.2%}")
        print(f"[Module 8] Depression label       : {dep_label}")
        print(f"[Module 8] Severity class         : {severity_label}")
        print(f"[Module 8] PHQ-9 estimate         : {phq9_est:.1f} / 27")
        print(f"[Module 8] Clinical action        : {clinical_action}")
        print(f"[Module 8] Confidence             : {confidence:.2%}")

        return result