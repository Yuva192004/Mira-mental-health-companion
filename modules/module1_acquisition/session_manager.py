import json
import os
from datetime import datetime


class SessionManager:
    """
    Manages session metadata — participant info, conversation turns,
    PHQ-9 scores, and dialogue strategy labels for your dataset.
    """

    def __init__(self, output_dir="outputs"):
        self.output_dir = output_dir
        self.session_data = {}

    def create_session(self, participant_id, age=None, gender=None):
        """Initialize a new screening session."""
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_data = {
            "session_id": session_id,
            "participant_id": participant_id,
            "age": age,
            "gender": gender,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "turns": [],             # conversation turns go here
            "phq9_score": None,      # filled after clinician review
            "depression_label": None,# depressed / non-depressed
            "dialogue_strategy": [], # which policy actions were triggered
            "audio_path": None,
            "video_path": None,
        }
        print(f"[Module 1] Session created: {session_id}")
        return session_id

    def log_turn(self, speaker, text, timestamp=None, strategy=None):
        """
        Log one conversation turn.
        speaker: 'agent' or 'participant'
        strategy: dialogue act used (e.g. 'probe_sleep', 'empathy', 'escalate')
        """
        turn = {
            "timestamp": timestamp or datetime.now().isoformat(),
            "speaker": speaker,
            "text": text,
            "strategy": strategy,
        }
        self.session_data["turns"].append(turn)

    def set_media_paths(self, audio_path, video_path):
        self.session_data["audio_path"] = audio_path
        self.session_data["video_path"] = video_path

    def close_session(self, phq9_score=None, depression_label=None):
        """Finalize session and save metadata to JSON."""
        self.session_data["end_time"] = datetime.now().isoformat()
        self.session_data["phq9_score"] = phq9_score
        self.session_data["depression_label"] = depression_label

        session_folder = os.path.join(
            self.output_dir, self.session_data["session_id"]
        )
        os.makedirs(session_folder, exist_ok=True)

        meta_path = os.path.join(session_folder, "session_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(self.session_data, f, indent=2)

        print(f"[Module 1] Session saved: {meta_path}")
        return meta_path

    def get_transcript(self):
        """Return all turns as a flat transcript string."""
        lines = []
        for turn in self.session_data.get("turns", []):
            lines.append(f"[{turn['speaker'].upper()}]: {turn['text']}")
        return "\n".join(lines)