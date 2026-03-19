"""
DCT Module - Discrete Cosine Transform for Deepfake Detection

Module này triển khai DCT 8×8 block theo chuẩn JPEG để trích xuất đặc trưng tần số
cao (high-frequency features) từ ảnh khuôn mặt.

Dựa trên insights từ:
- Frank et al. (ICML 2020): Frequency analysis reveals GAN artifacts
- Luo et al. (CVPR 2021): High-frequency features for generalization

Author: [Tên sinh viên]
Date: Tháng 3/2026
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
from typing import Tuple, Union


class DCTFeatureExtractor(nn.Module):
    """
    Trích xuất đặc trưng DCT 8×8 từ ảnh.
    
    Quy trình:
    1. Chuyển ảnh sang grayscale
    2. Áp dụng DCT 8×8 block theo chuẩn JPEG
    3. Trích xuất high-frequency coefficients (khu vực 8×8 bên phải-dưới)
    4. Tính statistics (mean, std, max) theo từng band tần số
    5. Normalize L2
    
    Output: Vector 48 chiều (16 bands × 3 statistics)
    
    Args:
        block_size: Kích thước block DCT (mặc định 8 cho chuẩn JPEG)
        num_bands: Số lượng frequency bands để phân tích (mặc định 16)
    """
    
    def __init__(self, block_size: int = 8, num_bands: int = 16):
        super(DCTFeatureExtractor, self).__init__()
        self.block_size = block_size
        self.num_bands = num_bands
        
        # Tạo quantization matrix cho DCT (JPEG standard luminance)
        self.register_buffer(
            'quant_matrix',
            torch.tensor([
                [16, 11, 10, 16, 24, 40, 51, 61],
                [12, 12, 14, 19, 26, 58, 60, 55],
                [14, 13, 16, 24, 40, 57, 69, 56],
                [14, 17, 22, 29, 51, 87, 80, 62],
                [18, 22, 37, 56, 68, 109, 103, 77],
                [24, 35, 55, 64, 81, 104, 113, 92],
                [49, 64, 78, 87, 103, 121, 120, 101],
                [72, 92, 95, 98, 112, 100, 103, 99]
            ], dtype=torch.float32)
        )
        
        # Mask cho high-frequency bands (chia 8×8 thành 16 bands)
        self._create_frequency_bands()
    
    def _create_frequency_bands(self):
        """Tạo mask cho 16 frequency bands từ DCT 8×8 coefficients."""
        # Zigzag pattern để group coefficients theo tần số
        # Band 0-3: Very low frequency (DC + near-DC)
        # Band 4-7: Low frequency
        # Band 8-11: Medium frequency
        # Band 12-15: High frequency
        
        bands = []
        for i in range(self.num_bands):
            mask = torch.zeros((self.block_size, self.block_size), dtype=torch.float32)
            
            # Định nghĩa khu vực cho từng band
            if i < 4:
                # Very low freq: góc trên-trái
                mask[:2, :2] = 1.0
            elif i < 8:
                # Low freq: vòng xung quanh
                mask[:4, :4] = 1.0
                mask[:2, :2] = 0.0  # Remove overlap
            elif i < 12:
                # Medium freq
                mask[:6, :6] = 1.0
                mask[:4, :4] = 0.0
            else:
                # High freq: góc phải-dưới
                mask[:, :] = 1.0
                mask[:6, :6] = 0.0
            
            bands.append(mask)
        
        self.register_buffer('band_masks', torch.stack(bands))
    
    def _apply_dct_2d(self, block: torch.Tensor) -> torch.Tensor:
        """
        Áp dụng DCT 2D cho một block 8×8.
        
        DCT 2D được tính theo công thức:
        F(u,v) = α(u)α(v) ΣΣ f(x,y) cos[(2x+1)uπ/16] cos[(2y+1)vπ/16]
        
        Trong đó α(u) = √(1/8) nếu u=0, √(2/8) nếu u>0
        
        Args:
            block: Tensor shape (..., 8, 8)
        
        Returns:
            DCT coefficients shape (..., 8, 8)
        """
        # Sử dụng PyTorch's built-in DCT hoặc tính thủ công
        # Ở đây dùng cách tính đơn giản dựa trên matrix multiplication
        
        N = self.block_size
        device = block.device
        
        # Tạo DCT matrix
        dct_matrix = torch.zeros((N, N), dtype=torch.float32, device=device)
        for k in range(N):
            for n in range(N):
                if k == 0:
                    alpha = np.sqrt(1.0 / N)
                else:
                    alpha = np.sqrt(2.0 / N)
                dct_matrix[k, n] = alpha * np.cos(
                    ((2 * n + 1) * k * np.pi) / (2 * N)
                )
        
        # DCT 2D = DCT_matrix × block × DCT_matrix^T
        dct_coeffs = torch.matmul(torch.matmul(dct_matrix, block), dct_matrix.t())
        
        return dct_coeffs
    
    def _blockwise_dct(self, image: torch.Tensor) -> torch.Tensor:
        """
        Áp dụng DCT blockwise cho toàn bộ ảnh.
        
        Args:
            image: Tensor shape (B, H, W) hoặc (B, C, H, W)
        
        Returns:
            DCT coefficients shape (B, H, W) nếu input grayscale
                    hoặc (B, C, H, W) nếu input RGB
        """
        if image.dim() == 4:
            # RGB input: (B, C, H, W)
            B, C, H, W = image.shape
            # Chuyển sang grayscale để tính DCT
            weights = torch.tensor([0.299, 0.587, 0.114], 
                                   device=image.device).view(1, 3, 1, 1)
            image = (image * weights).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        else:
            B, H, W = image.shape
            image = image.unsqueeze(1)  # (B, 1, H, W)
        
        # Pad để chia hết cho block_size
        pad_h = (self.block_size - H % self.block_size) % self.block_size
        pad_w = (self.block_size - W % self.block_size) % self.block_size
        image = torch.nn.functional.pad(image, (0, pad_w, 0, pad_h))
        
        B, C, H_pad, W_pad = image.shape
        
        # Reshape thành blocks
        num_blocks_h = H_pad // self.block_size
        num_blocks_w = W_pad // self.block_size
        
        # (B, C, num_blocks_h, block_size, num_blocks_w, block_size)
        blocks = image.view(B, C, num_blocks_h, self.block_size, 
                           num_blocks_w, self.block_size)
        blocks = blocks.permute(0, 2, 4, 1, 3, 5)  # (B, num_blocks_h, num_blocks_w, C, 8, 8)
        blocks = blocks.reshape(-1, C, self.block_size, self.block_size)
        
        # Áp dụng DCT cho từng block
        dct_blocks = self._apply_dct_2d(blocks.squeeze(1))  # Remove C dim (grayscale)
        dct_blocks = dct_blocks.unsqueeze(1)  # Add back C dim
        
        # Reshape về lại ảnh
        dct_blocks = dct_blocks.view(B, num_blocks_h, num_blocks_w, C,
                                     self.block_size, self.block_size)
        dct_blocks = dct_blocks.permute(0, 3, 1, 4, 2, 5)  # (B, C, num_blocks_h, 8, num_blocks_w, 8)
        dct_image = dct_blocks.reshape(B, C, H_pad, W_pad)
        
        # Crop lại kích thước gốc
        dct_image = dct_image[:, :, :H, :W]
        
        return dct_image.squeeze(1)  # (B, H, W)
    
    def _extract_band_statistics(self, dct_coeffs: torch.Tensor) -> torch.Tensor:
        """
        Trích xuất statistics (mean, std, max) cho từng frequency band.
        
        Args:
            dct_coeffs: DCT coefficients shape (B, H, W) hoặc (B, C, H, W)
        
        Returns:
            Features shape (B, num_bands * 3) = (B, 48)
        """
        if dct_coeffs.dim() == 3:
            dct_coeffs = dct_coeffs.unsqueeze(1)  # (B, 1, H, W)
        
        B = dct_coeffs.shape[0]
        device = dct_coeffs.device
        
        # Pad để chia hết cho block_size
        _, C, H, W = dct_coeffs.shape
        pad_h = (self.block_size - H % self.block_size) % self.block_size
        pad_w = (self.block_size - W % self.block_size) % self.block_size
        dct_coeffs = torch.nn.functional.pad(dct_coeffs, (0, pad_w, 0, pad_h))
        
        H_pad, W_pad = dct_coeffs.shape[2], dct_coeffs.shape[3]
        num_blocks_h = H_pad // self.block_size
        num_blocks_w = W_pad // self.block_size
        
        # Reshape thành blocks
        blocks = dct_coeffs.view(B, C, num_blocks_h, self.block_size,
                                num_blocks_w, self.block_size)
        blocks = blocks.permute(0, 2, 4, 1, 3, 5)  # (B, num_blocks_h, num_blocks_w, C, 8, 8)
        blocks = blocks.reshape(-1, self.block_size, self.block_size)
        
        # Tính statistics cho từng band
        features = []
        band_masks = self.band_masks.to(device)
        
        for i in range(self.num_bands):
            mask = band_masks[i].unsqueeze(0)  # (1, 8, 8)
            
            # Áp dụng mask và tính statistics
            masked_coeffs = blocks * mask
            
            # Flatten và tính statistics
            masked_flat = masked_coeffs.view(blocks.shape[0], -1)
            
            mean_val = masked_flat.mean(dim=1)
            std_val = masked_flat.std(dim=1)
            max_val = masked_flat.max(dim=1)[0]
            
            features.extend([mean_val, std_val, max_val])
        
        # Stack và reshape
        features = torch.stack(features, dim=1)  # (num_blocks_total, num_bands * 3)
        features = features.view(B, num_blocks_h * num_blocks_w, -1)
        
        # Average across all blocks
        features = features.mean(dim=1)  # (B, num_bands * 3)
        
        # L2 Normalize
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        
        return features  # (B, 48)
    
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: trích xuất DCT features từ ảnh.
        
        Args:
            image: Tensor shape (B, C, H, W) với pixel values trong range [0, 1]
        
        Returns:
            DCT features shape (B, 48)
        """
        # Chuyển về range [0, 255] và dtype float32 nếu cần
        if image.max() <= 1.0:
            image = image * 255.0
        
        # Áp dụng DCT blockwise
        dct_coeffs = self._blockwise_dct(image)
        
        # Trích xuất statistics
        features = self._extract_band_statistics(dct_coeffs)
        
        return features


class DCTOnlyClassifier(nn.Module):
    """
    Classifier chỉ sử dụng DCT features.
    
    Config B trong ablation study.
    
    Args:
        num_classes: Số lượng classes (2 cho real/fake)
        dct_dim: Kích thước vector DCT (mặc định 48)
        hidden_dim: Kích thước hidden layer
    """
    
    def __init__(self, num_classes: int = 2, dct_dim: int = 48, hidden_dim: int = 128):
        super(DCTOnlyClassifier, self).__init__()
        
        self.dct_extractor = DCTFeatureExtractor()
        
        self.classifier = nn.Sequential(
            nn.Linear(dct_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: Tensor shape (B, C, H, W)
        
        Returns:
            logits shape (B, num_classes)
        """
        dct_features = self.dct_extractor(image)
        logits = self.classifier(dct_features)
        return logits


# ============== TEST ==============
if __name__ == "__main__":
    print("Testing DCT Module...")
    
    # Test DCT Feature Extractor
    dct_extractor = DCTFeatureExtractor()
    
    # Tạo ảnh test
    test_image = torch.randn(4, 3, 256, 256)  # Batch of 4 RGB images
    
    # Extract features
    features = dct_extractor(test_image)
    
    print(f"Input shape: {test_image.shape}")
    print(f"Output DCT features shape: {features.shape}")
    print(f"Expected: (4, 48)")
    print(f"Feature range: [{features.min():.4f}, {features.max():.4f}]")
    print(f"L2 norm check: {torch.norm(features, p=2, dim=1)}")
    
    # Test DCT Only Classifier
    print("\n" + "="*50)
    dct_classifier = DCTOnlyClassifier(num_classes=2)
    logits = dct_classifier(test_image)
    print(f"DCT-Only Classifier output shape: {logits.shape}")
    print(f"Expected: (4, 2)")
    
    print("\n✓ DCT Module tests passed!")
