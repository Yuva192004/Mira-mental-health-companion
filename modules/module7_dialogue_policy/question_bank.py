"""
PHQ-9 aligned question bank organized by clinical domain and probing depth.
Each question is tagged with:
- domain    : which PHQ-9 symptom it targets
- depth     : 1=surface, 2=moderate, 3=deep probe
- strategy  : dialogue act type
"""

QUESTION_BANK = {

    "open_probe": [
        {
            "text": "How have you been feeling overall lately?",
            "domain": "general", "depth": 1
        },
        {
            "text": "Can you tell me a little about how your week has been?",
            "domain": "general", "depth": 1
        },
        {
            "text": "What has been on your mind recently?",
            "domain": "general", "depth": 1
        },
    ],

    "probe_mood": [
        {
            "text": "Have you been feeling sad, empty, or hopeless lately?",
            "domain": "mood", "depth": 2
        },
        {
            "text": "How often do you feel down or depressed during the day?",
            "domain": "mood", "depth": 2
        },
        {
            "text": "Do you find yourself feeling worse at certain times of the day?",
            "domain": "mood", "depth": 3
        },
    ],

    "probe_sleep": [
        {
            "text": "How has your sleep been recently?",
            "domain": "sleep", "depth": 2
        },
        {
            "text": "Are you having trouble falling asleep or staying asleep?",
            "domain": "sleep", "depth": 2
        },
        {
            "text": "Do you find yourself sleeping much more than usual?",
            "domain": "sleep", "depth": 3
        },
    ],

    "probe_energy": [
        {
            "text": "How are your energy levels day to day?",
            "domain": "energy", "depth": 2
        },
        {
            "text": "Do you feel tired or low on energy most of the time?",
            "domain": "energy", "depth": 2
        },
        {
            "text": "Does fatigue make it hard to get through your daily tasks?",
            "domain": "energy", "depth": 3
        },
    ],

    "probe_anhedonia": [
        {
            "text": "Are there things you used to enjoy that you no longer feel interested in?",
            "domain": "anhedonia", "depth": 2
        },
        {
            "text": "Have you lost interest in activities or hobbies you normally like?",
            "domain": "anhedonia", "depth": 2
        },
        {
            "text": "Does anything still bring you pleasure or joy?",
            "domain": "anhedonia", "depth": 3
        },
    ],

    "probe_concentration": [
        {
            "text": "Have you been finding it hard to focus or concentrate?",
            "domain": "concentration", "depth": 2
        },
        {
            "text": "Do you find your mind wandering or feeling foggy?",
            "domain": "concentration", "depth": 3
        },
    ],

    "probe_social": [
        {
            "text": "Have you been spending time with people you care about?",
            "domain": "social", "depth": 2
        },
        {
            "text": "Do you find yourself avoiding social situations more than usual?",
            "domain": "social", "depth": 3
        },
    ],

    "probe_worthlessness": [
        {
            "text": "Have you been having thoughts of feeling worthless or like a burden?",
            "domain": "worthlessness", "depth": 3
        },
        {
            "text": "Do you find yourself being very self-critical lately?",
            "domain": "worthlessness", "depth": 3
        },
    ],

    "empathy_response": [
        {
            "text": "Thank you for sharing that with me. That sounds really difficult.",
            "domain": "rapport", "depth": 1
        },
        {
            "text": "I hear you. It takes courage to talk about these things.",
            "domain": "rapport", "depth": 1
        },
        {
            "text": "I appreciate you opening up. You are not alone in feeling this way.",
            "domain": "rapport", "depth": 1
        },
    ],

    "escalate": [
        {
            "text": "I want to make sure you are safe. Have you had any thoughts of harming yourself?",
            "domain": "safety", "depth": 3
        },
        {
            "text": "What you are describing sounds serious. I strongly encourage you to speak with a mental health professional.",
            "domain": "safety", "depth": 3
        },
    ],

    "close_screening": [
        {
            "text": "Thank you so much for talking with me today. Based on our conversation I will share a summary for review.",
            "domain": "closing", "depth": 1
        },
        {
            "text": "We are coming to the end of our session. Is there anything else you would like to share?",
            "domain": "closing", "depth": 1
        },
    ],
}


class QuestionBank:
    """Manages question selection and tracks which domains have been covered."""

    def __init__(self):
        self.asked_questions = set()
        self.domain_coverage = {
            "mood": False,
            "sleep": False,
            "energy": False,
            "anhedonia": False,
            "concentration": False,
            "social": False,
            "worthlessness": False,
        }

    def get_question(self, strategy):
        """
        Return next unasked question for a given strategy.
        Falls back to open_probe if strategy exhausted.
        """
        questions = QUESTION_BANK.get(strategy, QUESTION_BANK["open_probe"])
        for q in questions:
            q_key = q["text"][:40]
            if q_key not in self.asked_questions:
                self.asked_questions.add(q_key)
                # Mark domain as covered
                domain = q.get("domain")
                if domain in self.domain_coverage:
                    self.domain_coverage[domain] = True
                return q

        # All questions in strategy exhausted — try open probe
        for q in QUESTION_BANK["open_probe"]:
            q_key = q["text"][:40]
            if q_key not in self.asked_questions:
                self.asked_questions.add(q_key)
                return q

        return {
            "text": "Can you tell me more about how you have been feeling?",
            "domain": "general",
            "depth": 1
        }

    def get_uncovered_domain(self):
        """Return next PHQ-9 domain not yet covered."""
        domain_to_strategy = {
            "mood": "probe_mood",
            "sleep": "probe_sleep",
            "energy": "probe_energy",
            "anhedonia": "probe_anhedonia",
            "concentration": "probe_concentration",
            "social": "probe_social",
            "worthlessness": "probe_worthlessness",
        }
        for domain, covered in self.domain_coverage.items():
            if not covered:
                return domain_to_strategy[domain]
        return "close_screening"

    def coverage_complete(self):
        return all(self.domain_coverage.values())