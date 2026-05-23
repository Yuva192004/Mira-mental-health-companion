from modules.module4_vision_mamba import FaceAnalyzer, VisionMambaEncoder

VIDEO_PATH = "outputs/20260523_112707/video.avi"

# Step 1: Extract frame-level facial features
analyzer = FaceAnalyzer()
frame_features, summary = analyzer.process_video(
    VIDEO_PATH,
    max_frames=300,
    skip_frames=2
)

print("\n--- Face Analysis Summary ---")
if summary:
    print(f"Frames processed  : {summary['total_frames']}")
    print(f"EAR mean          : {summary['ear_mean']:.4f}")
    print(f"MAR mean          : {summary['mar_mean']:.4f}")
    print(f"Brow raise mean   : {summary['brow_raise_mean']:.4f}")
    print(f"Low EAR ratio     : {summary['low_ear_ratio']:.2%}")
    print(f"Yaw mean          : {summary['yaw_mean']:.4f}")
    print(f"Pitch mean        : {summary['pitch_mean']:.4f}")
else:
    print("No face detected in video.")

# Step 2: Encode through Vision Mamba
if frame_features:
    encoder = VisionMambaEncoder(input_dim=7, d_model=64, n_layers=2)
    temporal_emb, pooled_emb = encoder.encode(frame_features)

    print("\n--- Vision Mamba Encoding ---")
    print(f"Temporal embedding shape : {temporal_emb.shape}")
    print(f"Pooled embedding shape   : {pooled_emb.shape}")
    print(f"Pooled embedding sample  : {pooled_emb[:5].round(4)}")
else:
    print("\nSkipping Mamba encoding — no face features available.")
    print("This is expected if your test video has no visible face.")
    print("Module 4 will work correctly with real participant video.")