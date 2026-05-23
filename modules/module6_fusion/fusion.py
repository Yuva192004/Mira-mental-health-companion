import torch
import torch.nn as nn
import numpy as np


class CrossModalAttention(nn.Module):
    """
    Computes attention between two modalities.

    Query from modality A attends over keys/values from modality B.
    This tells the model: given what I know from modality A,
    which parts of modality B are most relevant right now?

    This is the mechanism that lets your system dynamically weight:
    - speech over text when vocal affect is strong
    - text over face when words are clinically significant
    - face over speech when the user goes quiet but looks distressed
    """

    def __init__(self, dim_a, dim_b, hidden_dim=128, n_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        # Project both modalities to same hidden dim
        self.proj_a = nn.Linear(dim_a, hidden_dim)
        self.proj_b = nn.Linear(dim_b, hidden_dim)

        # Q from A, K and V from B
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.scale = self.head_dim ** -0.5

    def forward(self, a, b):
        """
        a: (batch, dim_a) — query modality
        b: (batch, dim_b) — key/value modality
        returns: (batch, hidden_dim) — attended representation
        """
        # Project to hidden dim and add sequence dim
        a_h = self.proj_a(a).unsqueeze(1)    # (B, 1, hidden_dim)
        b_h = self.proj_b(b).unsqueeze(1)    # (B, 1, hidden_dim)

        Q = self.q_proj(a_h)                 # (B, 1, hidden_dim)
        K = self.k_proj(b_h)                 # (B, 1, hidden_dim)
        V = self.v_proj(b_h)                 # (B, 1, hidden_dim)

        # Reshape for multi-head attention
        B = Q.shape[0]
        Q = Q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, V)          # (B, n_heads, 1, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, 1, self.hidden_dim)
        out = self.out_proj(out).squeeze(1)  # (B, hidden_dim)

        return self.norm(out), attn.squeeze(2).squeeze(2)  # out + weights


class CrossModalAttentionFusion(nn.Module):
    """
    Fuses speech, text, and visual embeddings using cross-modal attention.

    Three attention passes:
    1. Speech → Text  : how acoustic affect shapes text interpretation
    2. Text → Visual  : how language relates to facial expression
    3. Visual → Speech: how face affects speech interpretation

    Then all attended representations are concatenated and projected
    into a unified depression representation with a live severity score.

    This is your paper's core technical contribution.
    """

    def __init__(
        self,
        acoustic_dim=128,    # from Module 5 pooled temporal embedding
        text_dim=768,        # from Module 3 DistilBERT embedding
        visual_dim=64,       # from Module 4 Vision Mamba pooled embedding
        hidden_dim=128,
        n_heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.acoustic_dim = acoustic_dim
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim

        # Three cross-modal attention pairs
        self.speech_to_text = CrossModalAttention(acoustic_dim, text_dim, hidden_dim, n_heads)
        self.text_to_visual = CrossModalAttention(text_dim, visual_dim, hidden_dim, n_heads)
        self.visual_to_speech = CrossModalAttention(visual_dim, acoustic_dim, hidden_dim, n_heads)

        # Self-attention within each modality
        self.speech_self = nn.Linear(acoustic_dim, hidden_dim)
        self.text_self = nn.Linear(text_dim, hidden_dim)
        self.visual_self = nn.Linear(visual_dim, hidden_dim)

        # Modality importance gating
        # Learns which modality to trust most for this session
        self.modality_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, 3),
            nn.Softmax(dim=-1)
        )

        # Final fusion projection
        # Input: 3 cross-modal + 3 self = 6 * hidden_dim
        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_dim * 6, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        # Depression severity head
        self.severity_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()           # output in [0, 1]
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, acoustic, text, visual):
        """
        acoustic : (batch, acoustic_dim)
        text     : (batch, text_dim)
        visual   : (batch, visual_dim)

        returns:
            fused_repr   : (batch, hidden_dim) unified depression representation
            severity     : (batch, 1) depression probability [0, 1]
            attn_weights : dict of attention weights per modality pair
            gate_weights : (batch, 3) modality importance weights
        """
        # Self projections
        s_self = torch.relu(self.speech_self(acoustic))   # (B, hidden_dim)
        t_self = torch.relu(self.text_self(text))          # (B, hidden_dim)
        v_self = torch.relu(self.visual_self(visual))      # (B, hidden_dim)

        # Cross-modal attended representations
        s2t, w_s2t = self.speech_to_text(acoustic, text)   # speech queries text
        t2v, w_t2v = self.text_to_visual(text, visual)     # text queries visual
        v2s, w_v2s = self.visual_to_speech(visual, acoustic) # visual queries speech

        # Modality importance gating
        gate_input = torch.cat([s_self, t_self, v_self], dim=-1)  # (B, hidden_dim*3)
        gate_weights = self.modality_gate(gate_input)              # (B, 3)

        # Concatenate all representations
        all_repr = torch.cat([s_self, t_self, v_self, s2t, t2v, v2s], dim=-1)  # (B, hidden_dim*6)

        # Fuse into unified representation
        fused = self.fusion_proj(all_repr)       # (B, hidden_dim)
        fused = self.output_norm(fused)

        # Depression severity score
        severity = self.severity_head(fused)     # (B, 1)

        attn_weights = {
            "speech_to_text": w_s2t.detach().numpy(),
            "text_to_visual": w_t2v.detach().numpy(),
            "visual_to_speech": w_v2s.detach().numpy(),
        }

        return fused, severity, attn_weights, gate_weights

    def fuse(self, acoustic_np, text_np, visual_np):
        """
        Convenience method — takes numpy arrays, returns numpy outputs.
        Used by downstream modules (7, 8, 9).
        """
        acoustic = torch.tensor(acoustic_np, dtype=torch.float32).unsqueeze(0)
        text = torch.tensor(text_np, dtype=torch.float32).unsqueeze(0)
        visual = torch.tensor(visual_np, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            fused, severity, attn_weights, gate_weights = self.forward(
                acoustic, text, visual
            )

        severity_score = float(severity.squeeze())
        gate_np = gate_weights.squeeze().numpy()

        print(f"[Module 6] Fused representation shape : {fused.shape[1]}")
        print(f"[Module 6] Depression severity score  : {severity_score:.4f}")
        print(f"[Module 6] Modality gate weights:")
        print(f"           Speech : {gate_np[0]:.4f}")
        print(f"           Text   : {gate_np[1]:.4f}")
        print(f"           Visual : {gate_np[2]:.4f}")

        dominant = ["Speech", "Text", "Visual"][int(np.argmax(gate_np))]
        print(f"[Module 6] Dominant modality          : {dominant}")

        return {
            "fused_repr": fused.squeeze(0).numpy(),    # (hidden_dim,)
            "severity_score": severity_score,           # float [0, 1]
            "attn_weights": attn_weights,
            "gate_weights": gate_np,                    # (3,)
            "dominant_modality": dominant
        }