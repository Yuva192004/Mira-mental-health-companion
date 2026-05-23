import numpy as np
from .question_bank import QuestionBank


# Severity thresholds aligned with PHQ-9 clinical categories
SEVERITY_THRESHOLDS = {
    "minimal":  (0.0,  0.25),
    "mild":     (0.25, 0.50),
    "moderate": (0.50, 0.75),
    "severe":   (0.75, 1.00),
}


class DialoguePolicyController:
    """
    The core novelty of your system.

    Takes the live depression severity score from Module 6 and the
    trajectory signal from Module 5 and decides:
    - what to ask next
    - how deep to probe
    - when to show empathy
    - when to escalate to safety protocol
    - when to close the screening

    This closes the detection-to-dialogue feedback loop that no
    existing paper (DepMamba, CAF-Mamba, BCMA-MBF) has implemented.

    Policy levels:
    1. Rule-based baseline (implemented here) — publishable as-is
    2. LLM-conditioned (future extension) — send severity as context
    3. Reinforcement learning (PhD extension) — learn optimal policy
    """

    def __init__(self, min_turns=4, max_turns=20, escalation_threshold=0.85):
        self.question_bank = QuestionBank()
        self.min_turns = min_turns
        self.max_turns = max_turns
        self.escalation_threshold = escalation_threshold

        self.turn_count = 0
        self.session_log = []
        self.severity_history = []
        self.strategy_history = []
        self.current_severity = 0.0
        self.screening_complete = False

    def get_severity_label(self, score):
        """Map severity score to PHQ-9 clinical category."""
        for label, (low, high) in SEVERITY_THRESHOLDS.items():
            if low <= score < high:
                return label
        return "severe"

    def _select_strategy(self, severity_score, trend, dominant_modality, gate_weights):
        """
        Core policy decision function.

        Rules are ordered by clinical priority:
        1. Safety first — escalate if severe
        2. Empathy if signal is volatile or rising fast
        3. Domain coverage — ensure all PHQ-9 areas are probed
        4. Depth scaling — probe deeper as severity increases
        5. Close when coverage complete and signal is low
        """

        # Rule 1: Safety escalation
        if severity_score >= self.escalation_threshold:
            return "escalate"

        # Rule 2: Minimum turns not yet reached — keep probing
        if self.turn_count < self.min_turns:
            if self.question_bank.coverage_complete():
                return "close_screening"
            return self.question_bank.get_uncovered_domain()

        # Rule 3: Max turns reached
        if self.turn_count >= self.max_turns:
            return "close_screening"

        # Rule 4: Coverage complete and low severity
        if self.question_bank.coverage_complete() and severity_score < 0.3:
            return "close_screening"

        # Rule 5: Rapid rise in severity — empathy before probing deeper
        if len(self.severity_history) >= 2:
            recent_rise = severity_score - self.severity_history[-2]
            if recent_rise > 0.15:
                return "empathy_response"

        # Rule 6: Severity-scaled domain probing
        if severity_score >= 0.75:
            # Deep probing — worthlessness and safety relevant
            strategies = ["probe_worthlessness", "probe_mood", "probe_social"]
        elif severity_score >= 0.5:
            # Moderate — energy, sleep, anhedonia
            strategies = ["probe_energy", "probe_sleep", "probe_anhedonia"]
        elif severity_score >= 0.25:
            # Mild — general domains
            strategies = ["probe_mood", "probe_sleep", "probe_energy"]
        else:
            # Minimal — open probes
            strategies = ["open_probe", "probe_mood"]

        # Rule 7: Dominant modality influences strategy
        # If speech is dominant and energy is low → probe fatigue
        if dominant_modality == "Speech" and severity_score > 0.4:
            strategies = ["probe_energy"] + strategies
        # If text is dominant → linguistic depression indicators prominent
        elif dominant_modality == "Text" and severity_score > 0.4:
            strategies = ["probe_mood", "probe_worthlessness"] + strategies

        # Pick first strategy that has uncovered domains
        for strategy in strategies:
            uncovered = self.question_bank.get_uncovered_domain()
            if uncovered != "close_screening":
                return uncovered
            return strategy

        return self.question_bank.get_uncovered_domain()

    def next_turn(self, severity_score, trend="stable",
                  dominant_modality="Text", gate_weights=None):
        """
        Main entry point — called after each user response.

        severity_score   : float [0,1] from Module 6
        trend            : 'increasing'|'stable'|'decreasing' from Module 5
        dominant_modality: 'Speech'|'Text'|'Visual' from Module 6
        gate_weights     : (3,) array from Module 6

        Returns a dialogue turn dict with the next question and metadata.
        """
        self.turn_count += 1
        self.current_severity = severity_score
        self.severity_history.append(severity_score)

        severity_label = self.get_severity_label(severity_score)

        # Select strategy
        strategy = self._select_strategy(
            severity_score, trend, dominant_modality, gate_weights
        )
        self.strategy_history.append(strategy)

        # Get question
        question = self.question_bank.get_question(strategy)

        turn = {
            "turn": self.turn_count,
            "strategy": strategy,
            "question": question["text"],
            "domain": question["domain"],
            "depth": question["depth"],
            "severity_score": round(severity_score, 4),
            "severity_label": severity_label,
            "trend": trend,
            "dominant_modality": dominant_modality,
            "screening_complete": strategy == "close_screening",
        }

        self.session_log.append(turn)

        # Check if screening should end
        if strategy in ["close_screening", "escalate"]:
            self.screening_complete = True

        return turn

    def get_session_summary(self):
        """
        Returns full session summary for Module 8 severity prediction
        and Module 9 explainability analysis.
        """
        if not self.severity_history:
            return {}

        avg_severity = float(np.mean(self.severity_history))
        max_severity = float(np.max(self.severity_history))
        final_severity = self.severity_history[-1]

        return {
            "total_turns": self.turn_count,
            "avg_severity": round(avg_severity, 4),
            "max_severity": round(max_severity, 4),
            "final_severity": round(final_severity, 4),
            "final_label": self.get_severity_label(final_severity),
            "strategies_used": self.strategy_history,
            "domains_covered": self.question_bank.domain_coverage,
            "coverage_complete": self.question_bank.coverage_complete(),
            "session_log": self.session_log,
        }