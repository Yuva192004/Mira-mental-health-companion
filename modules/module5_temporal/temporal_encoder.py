import torch
import torch.nn as nn
import numpy as np


class TemporalEncoder(nn.Module):
    """
    Models how depression signals evolve across a conversation session.

    Takes embeddings from Modules 2, 3, and 4 at each time step and
    learns the temporal trajectory — how acoustic, linguistic, and
    visual depression cues change as the dialogue agent steers
    the conversation.

    Architecture: BiLSTM → Transformer Encoder → pooling
    BiLSTM captures local sequential patterns (forward + backward).
    Transformer captures global dependencies across the full session.

    This is what separates your system from static snapshot models —
    depression manifests as a pattern over time, not a single moment.
    """

    def __init__(
        self,
        acoustic_dim=120,       # MFCC mean vector dimension
        text_dim=768,           # DistilBERT embedding dimension
        visual_dim=64,          # Vision Mamba pooled embedding
        hidden_dim=128,         # BiLSTM hidden size
        n_heads=4,              # Transformer attention heads
        n_transformer_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.acoustic_dim = acoustic_dim
        self.text_dim = text_dim
        self.visual_dim = visual_dim

        # Total input dimension per time step
        self.input_dim = acoustic_dim + text_dim + visual_dim  # 952

        # Input normalization
        self.input_norm = nn.LayerNorm(self.input_dim)

        # Input projection to hidden dim
        self.input_proj = nn.Linear(self.input_dim, hidden_dim)

        # BiLSTM — captures local temporal patterns
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        # Project BiLSTM output back to hidden_dim
        self.bilstm_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # Transformer Encoder — captures global session dependencies
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_transformer_layers
        )

        self.output_norm = nn.LayerNorm(hidden_dim)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        """
        x: (batch, seq_len, input_dim) — sequence of multimodal vectors
        returns:
            temporal_out : (batch, seq_len, hidden_dim) — full sequence
            pooled       : (batch, hidden_dim) — session-level representation
        """
        x = self.input_norm(x)
        x = self.input_proj(x)                      # (B, T, hidden_dim)

        # BiLSTM
        lstm_out, _ = self.bilstm(x)                # (B, T, hidden_dim*2)
        lstm_out = self.bilstm_proj(lstm_out)        # (B, T, hidden_dim)

        # Residual connection
        lstm_out = lstm_out + x

        # Transformer
        transformer_out = self.transformer(lstm_out) # (B, T, hidden_dim)
        transformer_out = self.output_norm(transformer_out)

        # Mean pooling for session-level embedding
        pooled = transformer_out.mean(dim=1)         # (B, hidden_dim)

        return transformer_out, pooled

    def encode_session(self, acoustic_vectors, text_vectors, visual_vectors):
        """
        Convenience method — takes numpy arrays from Modules 2, 3, 4
        and returns temporal + pooled embeddings.

        acoustic_vectors : (T, acoustic_dim) — MFCC mean per turn
        text_vectors     : (T, text_dim)     — transformer embedding per turn
        visual_vectors   : (T, visual_dim)   — Mamba pooled per segment
        """
        T = min(len(acoustic_vectors), len(text_vectors), len(visual_vectors))
        if T == 0:
            print("[Module 5] Warning: Empty input sequences.")
            return None, np.zeros(self.hidden_dim)

        # Align all sequences to same length T
        a = np.array(acoustic_vectors[:T])   # (T, acoustic_dim)
        t = np.array(text_vectors[:T])       # (T, text_dim)
        v = np.array(visual_vectors[:T])     # (T, visual_dim)

        # Concatenate modalities
        combined = np.concatenate([a, t, v], axis=-1)  # (T, 952)
        x = torch.tensor(combined, dtype=torch.float32).unsqueeze(0)  # (1, T, 952)

        with torch.no_grad():
            temporal_out, pooled = self.forward(x)

        temporal_np = temporal_out.squeeze(0).numpy()  # (T, hidden_dim)
        pooled_np = pooled.squeeze(0).numpy()          # (hidden_dim,)

        print(f"[Module 5] Input sequence length     : {T} turns")
        print(f"[Module 5] Combined input dim        : {combined.shape[-1]}")
        print(f"[Module 5] Temporal output shape     : {temporal_np.shape}")
        print(f"[Module 5] Pooled session embedding  : {pooled_np.shape}")

        return temporal_np, pooled_np


class DepressionTrajectoryAnalyzer:
    """
    Analyzes how the depression signal evolves across conversation turns.
    This is the component that feeds into your Dialogue Policy Controller
    (Module 7) — it tells the policy whether depression is increasing,
    stable, or decreasing as the conversation progresses.
    """

    def __init__(self, window_size=3):
        self.window_size = window_size

    def compute_trajectory(self, temporal_embeddings):
        """
        Compute depression signal trajectory from temporal embeddings.
        Uses embedding norm as a proxy for depression signal strength
        until the full classifier is trained.

        Returns trajectory vector and trend direction.
        """
        if temporal_embeddings is None or len(temporal_embeddings) == 0:
            return [], "unknown"

        # Embedding norm as signal strength proxy
        norms = np.linalg.norm(temporal_embeddings, axis=-1)  # (T,)

        # Smooth with rolling window
        smoothed = np.convolve(
            norms,
            np.ones(self.window_size) / self.window_size,
            mode='valid'
        )

        # Compute trend (slope of smoothed signal)
        if len(smoothed) >= 2:
            x = np.arange(len(smoothed))
            slope = np.polyfit(x, smoothed, 1)[0]

            if slope > 0.01:
                trend = "increasing"
            elif slope < -0.01:
                trend = "decreasing"
            else:
                trend = "stable"
        else:
            trend = "stable"

        return smoothed.tolist(), trend

    def get_policy_signal(self, temporal_embeddings, current_severity=0.5):
        """
        Produces a signal for Module 7 Dialogue Policy Controller.

        Returns a dict with:
        - trend       : increasing / stable / decreasing
        - volatility  : how much the signal is changing
        - current_norm: current depression signal strength
        - recommendation: suggested next dialogue strategy
        """
        trajectory, trend = self.compute_trajectory(temporal_embeddings)

        if not trajectory:
            return {
                "trend": "unknown",
                "volatility": 0.0,
                "current_norm": 0.0,
                "recommendation": "open_probe"
            }

        volatility = float(np.std(trajectory))
        current_norm = float(trajectory[-1]) if trajectory else 0.0

        # Policy recommendation logic
        if trend == "increasing" and current_severity > 0.6:
            recommendation = "probe_deeper"
        elif trend == "increasing" and current_severity > 0.8:
            recommendation = "escalate"
        elif volatility > 2.0:
            recommendation = "empathy_response"
        elif trend == "stable" and current_severity < 0.3:
            recommendation = "close_screening"
        else:
            recommendation = "open_probe"

        return {
            "trend": trend,
            "volatility": round(volatility, 4),
            "current_norm": round(current_norm, 4),
            "recommendation": recommendation
        }