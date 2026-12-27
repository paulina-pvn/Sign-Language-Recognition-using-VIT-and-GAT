import torch
import torch.nn as nn
import timm


class ViTBranch(nn.Module):

    def __init__(self, unfreeze_last_blocks=1, pretrained=True):

        super().__init__()

        # Load pretrained ViT
        self.vit = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained
        )

        # Start from ImageNet-pretrained features, then fine-tune only the
        # requested final transformer blocks to limit overfitting and cost.
        for param in self.vit.parameters():
            param.requires_grad = False

        blocks = list(self.vit.blocks)
        unfreeze_last_blocks = max(0, min(int(unfreeze_last_blocks), len(blocks)))
        for block in blocks[-unfreeze_last_blocks:] if unfreeze_last_blocks else []:
            for param in block.parameters():
                param.requires_grad = True
        if unfreeze_last_blocks:
            for param in self.vit.norm.parameters():
                param.requires_grad = True

        self.unfreeze_last_blocks = unfreeze_last_blocks

        # Remove classification head
        self.vit.reset_classifier(0)

        # Temporal attention across frames
        self.temporal_attention = nn.Sequential(
            nn.Linear(768, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # Projection for fusion with GAT features
        self.proj = nn.Linear(768, 512)

    def forward(self, x):

        # Input shape: [B, T, C, H, W]
        B, T, C, H, W = x.shape

        # Merge batch and time
        x = x.view(B * T, C, H, W)

        # Extract features from ViT
        features = self.vit(x)  # [B*T, 768]

        # Restore time dimension
        features = features.view(B, T, -1)  # [B, T, 768]

        # Temporal attention weights
        weights = self.temporal_attention(features)
        weights = torch.softmax(weights, dim=1)

        # Weighted temporal pooling
        features = (features * weights).sum(dim=1)  # [B, 768]

        # Projection layer
        features = self.proj(features)  # [B, 512]

        return features
