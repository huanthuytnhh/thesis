---
title: VietEKYC Deepfake Detector
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
---

# VietEKYC Deepfake Detector

Hệ thống phát hiện khuôn mặt giả mạo (deepfake) cho eKYC sử dụng phân tích tần số DCT kết hợp Deep Learning.

## Mô hình

- **Spatial Stream:** EfficientNetB0 pretrained trên ImageNet
- **Frequency Stream:** DCT 8×8 block (JPEG-standard)
- **Hybrid:** Kết hợp cả hai streams

## Sử dụng

```python
from src.model import DeepfakeDetector

model = DeepfakeDetector(config='C', num_classes=2)
model.load_state_dict(torch.load('checkpoints/model_C.pth'))
model.eval()

# Inference
output = model(input_tensor)
```

## Yêu cầu

- Python 3.8+
- PyTorch 2.0+
- 2GB+ VRAM cho inference

## License

MIT License
