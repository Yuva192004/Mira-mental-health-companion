import numpy as np
import torch
import torch.nn as nn


class MambaBlock(nn.Module):
    """
    Simplified Mamba-inspired State Space Model block.

    Full Mamba requires custom CUDA kernels not available on CPU.
    This implements the core SSM recurrence in pure PyTorch —
    functionally equivalent for CPU-based prototyping.
    Replace with the official mamba-ssm package when GPU is available.

    Key idea: processes sequences with linear complexity O(T)
    unlike Transformers which are O(T²). Critical for long video sequences.
    """

    def __init__(self, d_model=64, d_state=16, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state

        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)

        # SSM parameters
        self.x_proj = nn.Linear(self.d_inner, d_state * 2)
        self.dt_proj = nn.Linear(d_state, self.d_inner)

        # State space parameters A, B, C
        A = torch.arange(1, d_state + 1).float().unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        returns: (batch, seq_len, d_model)
        """
        residual = x
        B, T, D = x.shape

        # Split into main and gate
        xz = self.in_proj(x)                        # (B, T, d_inner*2)
        x_main, z = xz.chunk(2, dim=-1)             # each (B, T, d_inner)
        x_main = torch.nn.functional.silu(x_main)

        # SSM recurrence (simplified linear recurrence)
        A = -torch.exp(self.A_log)                   # (d_inner, d_state)
        BC = self.x_proj(x_main)                     # (B, T, d_state*2)
        B_ssm, C_ssm = BC.chunk(2, dim=-1)           # each (B, T, d_state)

        # Sequential state update
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device)
        ys = []
        for t in range(T):
            dA = torch.exp(A.unsqueeze(0))           # (1, d_inner, d_state)
            dB = B_ssm[:, t, :].unsqueeze(1)         # (B, 1, d_state)
            h = h * dA + x_main[:, t, :].unsqueeze(-1) * dB
            y = (h * C_ssm[:, t, :].unsqueeze(1)).sum(-1)  # (B, d_inner)
            ys.append(y)

        y = torch.stack(ys, dim=1)                   # (B, T, d_inner)
        y = y + x_main * self.D.unsqueeze(0).unsqueeze(0)

        # Gating
        y = y * torch.nn.functional.silu(z)
        y = self.out_proj(y)                         # (B, T, d_model)

        return self.norm(y + residual)


class VisionMambaEncoder:
    """
    Encodes frame-level facial features into temporal visual embeddings
    using the Mamba state space model architecture.

    Input  : sequence of frame feature vectors from FaceAnalyzer
    Output : (T, d_model) temporal embedding sequence
             + session-level pooled embedding (d_model,)
    """

    def __init__(self, input_dim=7, d_model=64, n_layers=2, d_state=16):
        """
        input_dim: number of scalar features per frame
                   (ear, mar, brow, yaw, pitch + 2 ear channels = 7)
        d_model  : hidden dimension of Mamba blocks
        n_layers : number of stacked Mamba blocks
        """
        self.d_model = d_model

        # Input embedding
        self.input_proj = nn.Linear(input_dim, d_model)

        # Stack of Mamba blocks
        self.mamba_blocks = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.model = nn.Sequential()  # placeholder for eval mode

    def _frames_to_tensor(self, frame_features):
        """
        Convert list of frame dicts to a feature matrix.
        Uses 7 scalar features per frame (not raw landmarks —
        those are saved for future fine-tuning).
        """
        vectors = []
        for f in frame_features:
            vec = [
                f["left_ear"],
                f["right_ear"],
                f["avg_ear"],
                f["mar"],
                f["brow_raise"],
                f["yaw"],
                f["pitch"],
            ]
            vectors.append(vec)
        return torch.tensor(vectors, dtype=torch.float32).unsqueeze(0)  # (1, T, 7)

    def encode(self, frame_features):
        """
        Encode frame sequence through Mamba blocks.
        Returns temporal embeddings and pooled session embedding.
        """
        if not frame_features:
            print("[Module 4] Warning: Empty frame features.")
            return None, np.zeros(self.d_model)

        print(f"[Module 4] Encoding {len(frame_features)} frames through Mamba...")

        x = self._frames_to_tensor(frame_features)  # (1, T, 7)

        with torch.no_grad():
            # Project input to model dimension
            x = self.input_proj(x)                  # (1, T, d_model)

            # Pass through Mamba blocks
            for block in self.mamba_blocks:
                x = block(x)                        # (1, T, d_model)

            x = self.norm(x)

        temporal_embeddings = x.squeeze(0).numpy()  # (T, d_model)
        pooled_embedding = temporal_embeddings.mean(axis=0)  # (d_model,)

        print(f"[Module 4] Temporal embeddings shape : {temporal_embeddings.shape}")
        print(f"[Module 4] Pooled embedding shape    : {pooled_embedding.shape}")

        return temporal_embeddings, pooled_embedding