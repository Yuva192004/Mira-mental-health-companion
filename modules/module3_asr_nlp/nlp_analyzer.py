import re
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np


# Depression-related word lists (clinical NLP lexicons)
HOPELESSNESS_WORDS = [
    "hopeless", "worthless", "pointless", "useless", "empty",
    "nothing", "never", "can't", "cannot", "won't", "failure",
    "burden", "give up", "no point", "meaningless", "trapped"
]

ANHEDONIA_WORDS = [
    "don't enjoy", "no interest", "don't care", "lost interest",
    "nothing matters", "don't feel", "numb", "bored", "unmotivated"
]

SOCIAL_WITHDRAWAL_WORDS = [
    "alone", "isolated", "nobody", "no one", "avoid", "staying home",
    "don't go out", "stopped talking", "withdrawn", "hiding"
]

FATIGUE_WORDS = [
    "tired", "exhausted", "no energy", "drained", "can't get up",
    "sleep all day", "can't sleep", "fatigue", "worn out", "heavy"
]

NEGATIVE_AFFECT_WORDS = [
    "sad", "depressed", "miserable", "unhappy", "crying", "tears",
    "awful", "terrible", "horrible", "dark", "gloomy", "desperate"
]


class NLPDepAnalyzer:
    """
    Analyzes transcribed text for linguistic depression indicators.

    Two levels of analysis:
    1. Rule-based lexical analysis — fast, interpretable, no GPU needed
    2. Transformer embedding — deep contextual features for the model
    """

    def __init__(self, use_transformer=True, model_name="distilbert-base-uncased"):
        self.use_transformer = use_transformer

        # Sentiment pipeline (fast, lightweight)
        print("[Module 3] Loading sentiment analyzer...")
        self.sentiment = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            truncation=True,
            max_length=512
        )

        # Transformer embeddings for depression features
        if use_transformer:
            print("[Module 3] Loading text embedding model...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.embed_model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=2,
                ignore_mismatched_sizes=True
            )
            self.embed_model.eval()

        print("[Module 3] NLP analyzer ready.")

    def _count_indicator_words(self, text, word_list):
        """Count how many depression indicator words appear in text."""
        text_lower = text.lower()
        return sum(1 for word in word_list if word in text_lower)

    def lexical_analysis(self, text):
        """
        Rule-based scan for depression language categories.
        Returns counts and flags for each clinical category.
        """
        text_lower = text.lower()

        scores = {
            "hopelessness_count": self._count_indicator_words(text, HOPELESSNESS_WORDS),
            "anhedonia_count": self._count_indicator_words(text, ANHEDONIA_WORDS),
            "social_withdrawal_count": self._count_indicator_words(text, SOCIAL_WITHDRAWAL_WORDS),
            "fatigue_count": self._count_indicator_words(text, FATIGUE_WORDS),
            "negative_affect_count": self._count_indicator_words(text, NEGATIVE_AFFECT_WORDS),
        }

        # Total depression language load
        scores["total_depression_words"] = sum(scores.values())

        # Negation detection (simple: "not happy" shouldn't count as happy)
        negations = len(re.findall(r"\b(not|never|no|don't|doesn't|can't|won't)\b", text_lower))
        scores["negation_count"] = negations

        # First-person singular (self-focus is elevated in depression)
        first_person = len(re.findall(r"\b(i|me|my|myself|i'm|i've|i'll|i'd)\b", text_lower))
        scores["first_person_count"] = first_person

        # Word count for normalization
        word_count = len(text.split())
        scores["word_count"] = word_count
        scores["depression_density"] = (
            scores["total_depression_words"] / word_count if word_count > 0 else 0.0
        )

        return scores

    def sentiment_analysis(self, text):
        """Run sentiment classification — returns label + confidence score."""
        if not text.strip():
            return {"label": "NEUTRAL", "score": 0.5}
        result = self.sentiment(text[:512])[0]
        return {
            "label": result["label"],          # POSITIVE or NEGATIVE
            "score": float(result["score"]),   # confidence
            "negative_probability": float(result["score"]) if result["label"] == "NEGATIVE" else float(1 - result["score"])
        }

    def get_embedding(self, text):
        """
        Get contextual text embedding from transformer.
        Returns a 768-dim feature vector for downstream fusion.
        """
        if not self.use_transformer or not text.strip():
            return np.zeros(768)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        with torch.no_grad():
            outputs = self.embed_model(**inputs, output_hidden_states=True)
            # Use mean of last hidden state as embedding
            hidden = outputs.hidden_states[-1]   # (1, seq_len, 768)
            embedding = hidden.mean(dim=1).squeeze().numpy()  # (768,)

        return embedding

    def analyze(self, transcript):
        """
        Full NLP analysis pipeline.
        Input: transcript string from Module 3 transcriber
        Output: feature dict ready for Module 6 fusion
        """
        print("[Module 3] Running NLP depression analysis...")

        if not transcript.strip():
            print("[Module 3] Warning: Empty transcript received.")
            return None

        lexical = self.lexical_analysis(transcript)
        sentiment = self.sentiment_analysis(transcript)
        embedding = self.get_embedding(transcript)

        results = {
            "transcript": transcript,
            "lexical": lexical,
            "sentiment": sentiment,
            "embedding": embedding,          # (768,) numpy array
        }

        # Print readable summary
        print(f"[Module 3] Sentiment        : {sentiment['label']} ({sentiment['score']:.2%})")
        print(f"[Module 3] Negative prob    : {sentiment['negative_probability']:.2%}")
        print(f"[Module 3] Depression words : {lexical['total_depression_words']}")
        print(f"[Module 3] Depression density: {lexical['depression_density']:.4f}")
        print(f"[Module 3] Hopelessness     : {lexical['hopelessness_count']}")
        print(f"[Module 3] Fatigue          : {lexical['fatigue_count']}")
        print(f"[Module 3] First-person use : {lexical['first_person_count']}")
        print(f"[Module 3] Embedding shape  : {embedding.shape}")

        return results