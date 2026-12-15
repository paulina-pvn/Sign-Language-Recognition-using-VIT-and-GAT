"""Lightweight pose-only encoder inspired by keypoint Transformer research."""

import torch
import torch.nn as nn


class PoseTransformer(nn.Module):
    """Classify a sign from a sequence of MediaPipe hand-keypoint frames.

    The current cache contains 21 MediaPipe hand landmarks with x/y/z
    coordinates per frame. This is a project-specific pose-only baseline; it
    does not reproduce the WLASL-alt/OpenPose preprocessing used by Woods and
    Rana (2023).
    """

    def __init__(
        self,
        num_classes,
        num_landmarks=21,
        coordinate_dims=3,
        max_frames=8,
        hidden_dim=128,
        attention_heads=4,
        dropout=0.2,
    ):
        super().__init__()
        if hidden_dim % attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")

        self.num_landmarks = num_landmarks
        self.coordinate_dims = coordinate_dims
        self.max_frames = max_frames
        self.frame_projection = nn.Linear(num_landmarks * coordinate_dims, hidden_dim)
        self.class_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, max_frames + 1, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=attention_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, _frames, keypoints):
        # keypoints: [batch, time, 21 landmarks, 3 coordinates]
        batch, time, landmarks, dims = keypoints.shape
        if landmarks != self.num_landmarks or dims != self.coordinate_dims:
            raise ValueError(
                f"Expected keypoints [..., {self.num_landmarks}, {self.coordinate_dims}], "
                f"received [..., {landmarks}, {dims}]"
            )
        if time > self.max_frames:
            raise ValueError(f"Received {time} frames; maximum is {self.max_frames}")

        frame_features = self.frame_projection(keypoints.reshape(batch, time, -1))
        cls = self.class_token.expand(batch, -1, -1)
        tokens = torch.cat((cls, frame_features), dim=1)
        tokens = tokens + self.position_embedding[:, : time + 1]

        # MediaPipe writes all-zero landmarks when no hand is detected. Ignore
        # those frames, while keeping one token valid for entirely missing clips.
        valid_frames = keypoints.abs().sum(dim=(2, 3)) > 0
        missing_clip = ~valid_frames.any(dim=1)
        if missing_clip.any():
            valid_frames[missing_clip, 0] = True
        padding_mask = torch.cat(
            (
                torch.zeros(batch, 1, dtype=torch.bool, device=keypoints.device),
                ~valid_frames,
            ),
            dim=1,
        )

        encoded = self.encoder(tokens, src_key_padding_mask=padding_mask)
        return self.classifier(self.norm(encoded[:, 0]))
