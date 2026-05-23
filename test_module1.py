import time
from modules.module1_acquisition import MultimodalRecorder, SessionManager

recorder = MultimodalRecorder(output_dir="outputs")
manager = SessionManager(output_dir="outputs")

# Create session
session_id = manager.create_session(participant_id="P001", age=25, gender="M")
session_id, session_folder = recorder.start_recording(session_id=session_id)

# Simulate a 5-second recording
print("Recording for 5 seconds...")
time.sleep(5)

# Stop and save
audio_path, video_path = recorder.stop_recording(session_folder)
manager.set_media_paths(audio_path, video_path)

# Log a sample conversation turn
manager.log_turn("agent", "How have you been feeling this week?", strategy="open_probe")
manager.log_turn("participant", "Not great, I have been feeling very tired.")

# Close session
manager.close_session(phq9_score=None, depression_label=None)

print("\nTranscript preview:")
print(manager.get_transcript())