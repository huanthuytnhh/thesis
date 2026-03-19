# Deepfake Detection for eKYC System

> Đồ án tốt nghiệp: Phát hiện khuôn mặt giả mạo (Deepfake) trong hệ thống eKYC sử dụng phân tích tần số (DCT) kết hợp Deep Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Tổng quan

Dự án này tập trung vào việc phát triển một hệ thống phát hiện khuôn mặt giả mạo (deepfake) cho hệ thống eKYC (Electronic Know Your Customer). Hệ thống kết hợp:

- **Spatial Features:** EfficientNetB0 pretrained trên ImageNet để trích xuất đặc trưng không gian
- **Frequency Features:** DCT (Discrete Cosine Transform) 8×8 block để trích xuất đặc trưng tần số cao
- **Hybrid Architecture:** Kết hợp cả hai loại đặc trưng để cải thiện độ chính xác và khả năng tổng quát

## Môi trường làm việc

Dự án sử dụng **2 môi trường tách biệt:**

| Môi trường | Mục đích | Lưu gì |
|---|---|---|
| **GitHub** | Version control code + kết quả | `src/`, `configs/`, `notebooks/`, `results/` |
| **Kaggle** | Tải data, xử lý, training | Dataset FF++, checkpoints tạm |
| **HF Hub** | Model weights cuối cùng | `model_C.pth`, `model_D.pth` |

> **Lưu ý:** `data/` và `checkpoints/` **KHÔNG** nằm trong GitHub repo. Toàn bộ data và training chạy trên Kaggle (GPU T4 miễn phí).

## Cấu trúc thư mục (GitHub repo)

```
thesis-deepfake-ekyc/
├── src/                        # Source code chính
│   ├── __init__.py
│   ├── model.py               # DeepfakeDetector: spatial, dct, hybrid
│   ├── dct_module.py          # DCT 8×8 implementation theo chuẩn JPEG
│   ├── dataset.py             # PyTorch Dataset cho FF++ và VietEKYC
│   ├── train.py               # Training loop với two-phase freeze/unfreeze
│   └── evaluate.py            # Evaluation metrics và visualization
│
├── configs/                    # Hyperparameters từng cấu hình
│   ├── config_A.yaml          # EfficientNetB0 only (baseline)
│   ├── config_B.yaml          # DCT only (ablation)
│   ├── config_C.yaml          # Hybrid A+B (main model)
│   └── config_D.yaml          # C + VietEKYC fine-tune
│
├── notebooks/                  # Jupyter notebooks thí nghiệm
│   ├── 01_baseline.ipynb          # Baseline training (Config A)
│   ├── 02_dct_ablation.ipynb      # DCT ablation study (Configs B, C)
│   ├── 03_robustness_test.ipynb   # JPEG compression robustness
│   └── 04_inference_demo.ipynb    # Demo inference
│
├── scripts/                    # Utility scripts
│   ├── extract_frames.py          # Extract frames từ video
│   ├── crop_faces.py              # Crop faces dùng InsightFace
│   └── kaggle_setup.ipynb         # Kaggle environment + FF++ download
│
├── app/                        # Hugging Face Spaces deployment
│   ├── app.py                 # Gradio app
│   ├── requirements.txt
│   └── README.md              # HF Spaces metadata (YAML header)
│
├── results/                    # Kết quả thí nghiệm (COMMIT sau khi train)
│   ├── ablation_table.csv
│   ├── jpeg_robustness.csv
│   ├── confusion_matrix_*.png
│   ├── roc_curve_*.png
│   ├── training_curves_*.png
│   └── inference_time_benchmark.csv
│
├── notes/
│   └── paper_notes.md
│
├── consent_forms/              # gitignored — chỉ giữ README
├── .gitignore
├── .gitattributes
├── requirements.txt
├── LICENSE
└── README.md
```

## Cấu trúc Kaggle (khi training)

```
/kaggle/
├── input/                              # READ ONLY — mount từ ngoài
│   ├── faceforensics-and-faceforensics/
│   │   └── ff++.py                     # Script tải FF++
│   ├── ffpp-c23-200/                   # Dataset đã tải (tạo 1 lần)
│   └── thesis-deepfake-ekyc/           # GitHub repo mount vào
│       ├── src/
│       └── configs/
│
└── working/                            # Vùng làm việc
    ├── data/                           # Tạm — mất khi session kết thúc
    │   ├── raw/ffpp_videos/
    │   ├── faces/ffpp/
    │   └── dataset/ffpp/train|val|test/
    │
    └── output/                         # Bền vững — tồn tại sau session
        ├── checkpoints/model_*.pth
        └── results/*.csv, *.png
```

## Quy trình làm việc

```
1. MÁY TÍNH — Viết/sửa code
   └── git push → GitHub

2. KAGGLE — Mở notebook, chạy training
   ├── !git clone thesis-deepfake-ekyc (lấy code mới nhất)
   ├── Mount Kaggle Dataset ffpp-c23-200 (data đã tải sẵn)
   ├── Xử lý: extract_frames → crop_faces → split
   ├── Train model → checkpoint lưu vào output/
   └── Download results về máy

3. MÁY TÍNH — Commit kết quả
   ├── Copy results/*.csv, *.png vào repo
   └── git push → GitHub có kết quả

4. HF HUB — Push model weights
   └── Upload model_C.pth → dùng cho HF Spaces demo
```

## Các cấu hình thử nghiệm

| Config | Mô tả | Expected F1 | Inference Time | YAML |
|--------|-------|-------------|----------------|------|
| A | EfficientNetB0 only | ~0.85 | ~45ms | `configs/config_A.yaml` |
| B | DCT only | ~0.70 | ~8ms | `configs/config_B.yaml` |
| C | Hybrid (A+B) | ~0.88 | ~53ms | `configs/config_C.yaml` |
| D | C + VietEKYC fine-tune | ~0.86* | ~53ms | `configs/config_D.yaml` |

*Đo trên VietEKYC test set

## Sử dụng

### Training trên Kaggle

```python
# Trong Kaggle notebook:
import sys
sys.path.append('/kaggle/input/thesis-deepfake-ekyc')

from src.train import train
from src.model import DeepfakeDetector

# Train Config A (baseline)
# Xem chi tiết tham số: configs/config_A.yaml
!python /kaggle/input/thesis-deepfake-ekyc/src/train.py \
    --config A \
    --data_dir /kaggle/working/data/dataset/ffpp \
    --output_dir /kaggle/working/output/checkpoints
```

### Fine-tune Config D

```bash
# Two-phase training: Phase 1 freeze encoder → Phase 2 unfreeze
python src/train.py --config C \
    --data_dir /kaggle/working/data/dataset/viet \
    --pretrained /kaggle/working/output/checkpoints/model_C.pth \
    --phase1_epochs 3 \
    --phase2_epochs 5 \
    --lr 5e-5 \
    --output_dir /kaggle/working/output/checkpoints
```

### Evaluation

```bash
python src/evaluate.py \
    --model_path /kaggle/working/output/checkpoints/model_C.pth \
    --data_dir /kaggle/working/data/dataset/ffpp \
    --config C \
    --output_dir /kaggle/working/output/results
```

### Inference

```python
from src.model import DeepfakeDetector
from src.dct_module import DCTFeatureExtractor
import torch
from PIL import Image
from torchvision import transforms

# Load model
model = DeepfakeDetector(config='C', num_classes=2)
model.load_state_dict(torch.load('checkpoints/model_C.pth'))
model.eval()

# Preprocess image
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

image = Image.open('test_image.jpg')
input_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(input_tensor)
    prob = torch.softmax(output, dim=1)
    pred = torch.argmax(prob, dim=1)
    
print(f"Prediction: {'Fake' if pred.item() == 1 else 'Real'}")
print(f"Confidence: {prob.max().item():.4f}")
```

## Dataset

### FaceForensics++ (FF++)

- **Source:** [github.com/ondyari/FaceForensics](https://github.com/ondyari/FaceForensics)
- **Subset:** Original + Deepfakes + FaceSwap
- **Compression:** c23 (high quality)
- **Số lượng:**
  - Real: 200 video × 30 frame = 6,000 ảnh
  - Fake: (Deepfakes 200 + FaceSwap 200) × 30 = 12,000 ảnh
  - Tổng: ~18,000 ảnh (trước khi chia train/val/test)
- **License:** Academic use only (cần xin quyền)
- **Tải về:** Dùng `ff++.py` trên Kaggle — xem `scripts/kaggle_setup.ipynb`

### VietEKYC (Tự thu thập)

- **Số tình nguyện viên:** 10-15 người
- **Dữ liệu:** Selfie + Video 5 giây
- **Consent:** Form ký đầy đủ
- **Fake generation:** InsightFace Roop + StyleGAN3
- **Anonymization:** Đổi tên file, xóa EXIF metadata

## Kết quả mong đợi

### Baseline (Config A)
- Accuracy: ~86%
- F1-Score: ~85%
- AUC-ROC: ~90%

### Hybrid (Config C)
- Accuracy: ~89% (+3%)
- F1-Score: ~88% (+3%)
- AUC-ROC: ~93% (+3%)

### Robustness (JPEG Compression)

| Quality | Config A F1 | Config C F1 |
|---------|-------------|-------------|
| 70 | ~0.83 | ~0.86 |
| 50 | ~0.78 | ~0.83 |
| 30 | ~0.70 | ~0.78 |

## Tiến độ

### Giai đoạn 0: Chuẩn bị (Tuần 1)
- [x] Đọc và tóm tắt 2 papers nền tảng
- [x] Tạo GitHub repo và cấu trúc thư mục
- [x] Setup môi trường Kaggle
- [ ] Xin quyền tải FF++ dataset

### Giai đoạn 1: Dữ liệu (Tuần 2-3)
- [ ] Tải FF++ subset (original, Deepfakes, FaceSwap, c23)
- [ ] Extract frames (30 frames/video)
- [ ] Crop faces 256×256 dùng InsightFace
- [ ] Chia train/val/test (70/15/15)
- [ ] Thu thập VietEKYC dataset
- [ ] Generate fake dùng Roop + StyleGAN3

### Giai đoạn 2: Baseline Model (Tuần 4)
- [ ] Train Config A: EfficientNetB0 only
- [ ] Target: Val F1 ≥ 0.75
- [ ] Evaluation: Accuracy, Precision, Recall, F1, AUC-ROC

### Giai đoạn 3: DCT Module + Ablation (Tuần 5)
- [ ] Implement DCT 8×8 module
- [ ] Train Config B: DCT only
- [ ] Train Config C: Hybrid (A+B)
- [ ] JPEG robustness test (quality 30/50/70)
- [ ] Fine-tune Config D trên VietEKYC

## Tài liệu tham khảo

1. Frank et al. (2020). "Leveraging Frequency Analysis for Deep Fake Image Recognition." ICML.
2. Luo, Y., Yan, Q., Song, J., Chen, L., Wang, X., Zhang, W., Shen, C., & Yu, N. (2021). "Generalizing Face Forgery Detection with High-frequency Features." CVPR 2021. https://arxiv.org/abs/2103.12376
3. Rossler et al. (2019). "FaceForensics++: Learning to Detect Manipulated Facial Images." ICCV.

## License

MIT License - Xem [LICENSE](LICENSE) để biết thêm chi tiết.

## Liên hệ

- **Author:** [Tên sinh viên]
- **Email:** [email@example.com]
- **Institution:** [Tên trường]

---

**Lưu ý:** Dự án này chỉ phục vụ mục đích học thuật. Không sử dụng cho mục đích xâm phạm quyền riêng tư hoặc lừa đảo.
