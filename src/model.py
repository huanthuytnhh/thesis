"""
model.py
--------
DeepfakeDetector — hybrid dual-stream architecture.

4 cấu hình ablation:
    A: EfficientNetB0 only        (spatial stream)
    B: DCT 8x8 only               (frequency stream)
    C: Hybrid A + B               (concat)
    D: Hybrid C + VietEKYC        (fine-tune từ C)

Tác giả: Nguyễn Ngọc Thanh
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

try:
    from .dct_module import DCTFeatureExtractor
except ImportError:
    from dct_module import DCTFeatureExtractor


class DeepfakeDetector(nn.Module):
    """
    Hybrid deepfake detector kết hợp EfficientNetB0 + DCT 8x8.
    """

    SPATIAL_DIM = 1280   # EfficientNetB0 output
    DCT_DIM     = 48     # DCT module output

    def __init__(self, config: str = 'A', num_classes: int = 2):
        """
        Args:
            config: 'A' | 'B' | 'C' | 'D'
            num_classes: 2 (real/fake)
        """
        super().__init__()
        assert config in ('A', 'B', 'C', 'D'), \
            f"config phải là A/B/C/D, nhận được: {config}"

        self.config = config

        # --- Spatial stream ---
        backbone = models.efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        # Lấy tất cả trừ classifier cuối
        self.spatial_encoder = nn.Sequential(
            *list(backbone.children())[:-1]
        )  # Output: (B, 1280, 1, 1)

        # --- Frequency stream ---
        self.dct_module = DCTFeatureExtractor()

        # --- Xác định input dim cho classifier ---
        if config == 'A':
            in_dim = self.SPATIAL_DIM
        elif config == 'B':
            in_dim = self.DCT_DIM
        else:  # C hoặc D
            in_dim = self.SPATIAL_DIM + self.DCT_DIM  # 1328

        # --- MLP Classifier ---
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        # Config D: freeze encoder, chỉ train classifier
        if config == 'D':
            self._freeze_encoder()

    def _freeze_encoder(self):
        """Freeze spatial encoder để fine-tune chỉ classifier."""
        for param in self.spatial_encoder.parameters():
            param.requires_grad = False
        print("Spatial encoder đã được freeze (Config D).")

    def _get_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.spatial_encoder(x)           # (B, 1280, 1, 1)
        return feat.view(feat.size(0), -1)        # (B, 1280)

    def _get_dct_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.dct_module(x)                 # (B, 48)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.config == 'A':
            features = self._get_spatial_features(x)

        elif self.config == 'B':
            features = self._get_dct_features(x)

        else:  # C hoặc D
            spatial = self._get_spatial_features(x)   # (B, 1280)
            freq    = self._get_dct_features(x)        # (B, 48)
            features = torch.cat([spatial, freq], dim=1)  # (B, 1328)

        return self.classifier(features)

    def get_feature_dim(self) -> int:
        """Trả về số chiều feature trước classifier."""
        if self.config == 'A':
            return self.SPATIAL_DIM
        elif self.config == 'B':
            return self.DCT_DIM
        else:
            return self.SPATIAL_DIM + self.DCT_DIM


def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}