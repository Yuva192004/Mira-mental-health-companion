import numpy as np
import time
import os
from datetime import datetime

from modules.module1_acquisition import MultimodalRecorder, SessionManager
from modules.module2_speech import AudioPreprocessor, AcousticFeatureExtractor
from modules.module3_asr_nlp import SpeechTranscriber, NLPDepAnalyzer
from modules.module4_vision_mamba import FaceAnalyzer, VisionMambaEncoder
from modules.module5_temporal import TemporalEncoder
from modules.module5_temporal.temporal_encoder import DepressionTrajectoryAnalyzer
from modules.module6_fusion import CrossModalAttentionFusion
from modules.module7_dialogue_policy import DialoguePolicyController
from modules.module8_severity import SeverityPredictor
from modules.module9_explainability import DepressionExplainer


class SessionRunner:
    """
    Connects all modules into a single live screening session.

    Flow per turn:
    1.  Agent asks question (Module 7 policy decision)
    2.  User responds (Module 1 records audio + video)
    3.  Audio preprocessed (Module 2)
    4.  Speech transcribed + NLP analyzed (Module 3)
    5.  Facial features extracted (Module 4)
    6.  Temporal dynamics updated (Module 5)
    7.  Multimodal fusion + severity score (Module 6)
    8.  Policy decides next question (Module 7)
    9.  Repeat until screening complete
    10. Final severity prediction (Module 8)
    11. Explainability report generated (Module 9)
    """

    def __init__(
        self,
        output_dir="outputs",
        whisper_model="base",
        record_seconds=15,
        min_turns=4,
        max_turns=15,
    ):
        self.output_dir = output_dir
        self.record_seconds = record_seconds

        print("\n[DepDial] Initializing all modules...")

        # Module 1
        self.recorder = MultimodalRecorder(output_dir=output_dir)
        self.session_manager = SessionManager(output_dir=output_dir)

        # Module 2
        self.preprocessor = AudioPreprocessor()
        self.acoustic_extractor = AcousticFeatureExtractor()

        # Module 3
        self.transcriber = SpeechTranscriber(model_size=whisper_model)
        self.nlp_analyzer = NLPDepAnalyzer(use_transformer=True)

        # Module 4
        self.face_analyzer = FaceAnalyzer()
        self.vision_mamba = VisionMambaEncoder(input_dim=7, d_model=64, n_layers=2)

        # Module 5
        self.temporal_encoder = TemporalEncoder(
            acoustic_dim=120, text_dim=768, visual_dim=64, hidden_dim=128
        )
        self.trajectory_analyzer = DepressionTrajectoryAnalyzer(window_size=2)

        # Module 6
        self.fusion = CrossModalAttentionFusion(
            acoustic_dim=128, text_dim=768, visual_dim=64, hidden_dim=128
        )

        # Module 7
        self.policy = DialoguePolicyController(
            min_turns=min_turns,
            max_turns=max_turns,
            escalation_threshold=0.85
        )

        # Module 8
        self.predictor = SeverityPredictor(fused_dim=128, session_dim=16)

        # Module 9
        self.explainer = DepressionExplainer()

        # Session state
        self.session_id = None
        self.session_folder = None
        self.acoustic_history = []
        self.text_history = []
        self.visual_history = []
        self.last_fusion_result = None
        self.last_acoustic_features = None
        self.last_nlp_results = None

        print("[DepDial] All modules ready.\n")

    def _process_response(self, audio_path, video_path):
        """
        Run the full analysis pipeline on one recorded turn.
        Returns severity score, trend, and dominant modality.
        """
        # Module 2 — preprocess audio
        clean_audio = self.preprocessor.preprocess(audio_path)
        acoustic_features = self.acoustic_extractor.extract_all(clean_audio)
        self.last_acoustic_features = acoustic_features

        # Build MFCC mean vector for temporal encoder
        mfcc_mean = acoustic_features["mfcc"].mean(axis=1)  # (120,)
        self.acoustic_history.append(mfcc_mean)

        # Module 3 — transcribe + NLP
        transcription = self.transcriber.transcribe(audio_path)
        nlp_results = self.nlp_analyzer.analyze(transcription["transcript"])
        self.last_nlp_results = nlp_results

        text_embedding = nlp_results["embedding"] if nlp_results else np.zeros(768)
        self.text_history.append(text_embedding)

        # Module 4 — facial analysis
        frame_features, _ = self.face_analyzer.process_video(
            video_path, max_frames=150, skip_frames=3
        )
        _, visual_embedding = self.vision_mamba.encode(frame_features)
        self.visual_history.append(visual_embedding)

        # Module 5 — temporal encoding
        temporal_emb, pooled_temporal = self.temporal_encoder.encode_session(
            self.acoustic_history,
            self.text_history,
            self.visual_history
        )

        # Get policy signal from trajectory
        policy_signal = self.trajectory_analyzer.get_policy_signal(
            temporal_emb,
            current_severity=0.5
        )

        # Module 6 — cross-modal fusion
        fusion_result = self.fusion.fuse(
            pooled_temporal,
            text_embedding,
            visual_embedding
        )
        self.last_fusion_result = fusion_result

        severity_score = fusion_result["severity_score"]
        trend = policy_signal["trend"]
        dominant = fusion_result["dominant_modality"]

        return severity_score, trend, dominant

    def run_turn(self, participant_id=None):
        """
        Run one full screening turn:
        - Get next question from policy
        - Record user response
        - Analyze response
        - Update policy
        Returns the turn result dict.
        """
        # Initialize session on first turn
        if self.session_id is None:
            pid = participant_id or f"P{datetime.now().strftime('%H%M%S')}"
            self.session_id = self.session_manager.create_session(
                participant_id=pid
            )
            self.session_id, self.session_folder = self.recorder.start_recording(
                session_id=self.session_id
            )
            # Stop immediately — we record per-turn below
            self.recorder.stop_recording(self.session_folder)

        # Get initial question or use current policy state
        if self.policy.turn_count == 0:
            # First question — open probe
            current_question = "Hello. I am here to have a conversation with you today. How have you been feeling lately?"
        else:
            # Already handled by policy in previous turn
            current_question = self.policy.session_log[-1]["question"] if self.policy.session_log else "How are you feeling?"

        return current_question

    def record_and_analyze(self, question_text, participant_id=None):
        """
        Full turn: display question, record response, analyze, update policy.
        This is the main method called by the Streamlit interface.
        """
        if self.session_id is None:
            pid = participant_id or f"P{datetime.now().strftime('%H%M%S')}"
            self.session_id = self.session_manager.create_session(participant_id=pid)

        # Create turn-specific recording folder
        turn_folder = os.path.join(
            self.output_dir,
            self.session_id,
            f"turn_{self.policy.turn_count + 1:02d}"
        )
        os.makedirs(turn_folder, exist_ok=True)

        print(f"\n[DepDial] Recording turn {self.policy.turn_count + 1} "
              f"for {self.record_seconds}s...")

        # Record
        self.recorder.output_dir = turn_folder
        _, turn_folder_actual = self.recorder.start_recording(
            session_id=f"turn_{self.policy.turn_count + 1:02d}"
        )
        time.sleep(self.record_seconds)
        audio_path, video_path = self.recorder.stop_recording(turn_folder_actual)

        if audio_path is None:
            print("[DepDial] Warning: No audio captured this turn.")
            severity_score, trend, dominant = 0.3, "stable", "Text"
        else:
            severity_score, trend, dominant = self._process_response(
                audio_path, video_path
            )

        # Update policy
        turn_result = self.policy.next_turn(
            severity_score=severity_score,
            trend=trend,
            dominant_modality=dominant
        )

        # Log turn in session manager
        self.session_manager.log_turn(
            speaker="agent",
            text=question_text,
            strategy=turn_result["strategy"]
        )

        print(f"\n[DepDial] Turn {turn_result['turn']} complete")
        print(f"  Severity : {severity_score:.3f} ({turn_result['severity_label']})")
        print(f"  Strategy : {turn_result['strategy']}")
        print(f"  Next Q   : {turn_result['question']}")

        return turn_result

    def finalize_session(self):
        """
        Run Module 8 + 9 at end of session.
        Returns full clinical report.
        """
        print("\n[DepDial] Finalizing session...")
        session_summary = self.policy.get_session_summary()

        fused_repr = (
            self.last_fusion_result["fused_repr"]
            if self.last_fusion_result
            else np.zeros(128, dtype=np.float32)
        )

        # Module 8
        prediction = self.predictor.predict(fused_repr, session_summary)

        # Module 9
        gate_weights = (
            self.last_fusion_result["gate_weights"]
            if self.last_fusion_result
            else np.array([0.33, 0.33, 0.34])
        )
        attn_weights = (
            self.last_fusion_result["attn_weights"]
            if self.last_fusion_result
            else {}
        )

        report = self.explainer.generate_clinical_report(
            prediction_result=prediction,
            session_summary=session_summary,
            gate_weights=gate_weights,
            attn_weights=attn_weights,
            acoustic_features=self.last_acoustic_features,
            nlp_results=self.last_nlp_results
        )

        # Save session
        self.session_manager.close_session(
            phq9_score=prediction["phq9_estimate"],
            depression_label=prediction["depression_label"]
        )

        return prediction, report, session_summary