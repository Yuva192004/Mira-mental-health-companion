from modules.module3_asr_nlp import SpeechTranscriber, NLPDepAnalyzer

AUDIO_PATH = "outputs/20260523_112707/audio_clean.wav"

# Step 1: Transcribe
transcriber = SpeechTranscriber(model_size="base")
transcription = transcriber.transcribe(AUDIO_PATH)

print("\n--- Transcription ---")
print(f"Text     : {transcription['transcript']}")
print(f"Language : {transcription['language']}")
print(f"Segments : {len(transcription['segments'])} sentence(s)")

# Step 2: NLP Analysis
analyzer = NLPDepAnalyzer(use_transformer=True)
results = analyzer.analyze(transcription["transcript"])

print("\n--- NLP Feature Summary ---")
print(f"Sentiment           : {results['sentiment']['label']}")
print(f"Negative probability: {results['sentiment']['negative_probability']:.2%}")
print(f"Total dep. words    : {results['lexical']['total_depression_words']}")
print(f"Depression density  : {results['lexical']['depression_density']:.4f}")
print(f"Embedding shape     : {results['embedding'].shape}")

# Step 3: Test with a sample depression-heavy sentence
print("\n--- Testing with depression sample text ---")
sample = "I feel completely hopeless and worthless. I can't sleep and I'm exhausted all the time. I have no energy to do anything and I'm always alone."
sample_result = analyzer.analyze(sample)
print(f"Sentiment           : {sample_result['sentiment']['label']}")
print(f"Negative probability: {sample_result['sentiment']['negative_probability']:.2%}")
print(f"Total dep. words    : {sample_result['lexical']['total_depression_words']}")
print(f"Hopelessness count  : {sample_result['lexical']['hopelessness_count']}")
print(f"Fatigue count       : {sample_result['lexical']['fatigue_count']}")
print(f"Social withdrawal   : {sample_result['lexical']['social_withdrawal_count']}")