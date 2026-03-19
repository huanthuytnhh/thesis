# Paper Notes — Deepfake Detection (Frequency Domain)
Người viết: Nguyễn Ngọc Thanh
Cập nhật: 19/03/2026
Mục đích: Nền tảng lý thuyết cho DCT 8×8 Frequency Stream trong đồ án

---

## PAPER 1 — Frank et al., ICML 2020

**Tên đầy đủ:** Leveraging Frequency Analysis for Deep Fake Image Recognition
**Tác giả:** Joel Frank, Thorsten Eisenhofer, Lea Schönherr, Asja Fischer,
             Dorothea Kolossa, Thorsten Holz
**Venue:** ICML 2020 (International Conference on Machine Learning)
**Link:** https://arxiv.org/abs/2003.08685
**Code:** https://github.com/RUB-SysSec/GANDCTAnalysis

---

### Ý 1 — GAN để lại artifact rõ rệt trong miền tần số

**Quan sát cốt lõi:**
Ảnh sinh bởi GAN chứa các artifact nghiêm trọng và có thể nhận biết được
trong không gian tần số (DCT/FFT), trong khi toàn bộ nghiên cứu trước đó
chỉ phân tích trong miền pixel (spatial domain).

**Bằng chứng cụ thể trong paper:**
Tác giả visualize DCT spectrum của ảnh thật (FFHQ dataset) và ảnh fake
(StyleGAN, ProGAN, SNGAN...) — sự khác biệt nhìn thấy bằng mắt thường:
ảnh GAN có các "vân" (grid pattern) đều đặn ở tần số trung-cao, trong khi
ảnh thật có spectrum mịn hơn và ngẫu nhiên hơn.

**Tại sao trước đây bị bỏ qua:**
Hầu hết detector deepfake trước 2020 dùng CNN trực tiếp trên RGB — CNN
học implicit spatial features mà không có cơ chế để explicitly quan sát
frequency domain. Đây là blind spot có hệ thống.

**Liên quan trực tiếp đến đồ án:**
→ Đây là justification chính cho việc xây nhánh DCT 8×8 song song với
  EfficientNetB0. Nhánh EfficientNetB0 học spatial features, nhánh DCT
  học frequency artifacts — hai luồng bổ sung cho nhau, không redundant.

---

### Ý 2 — Artifact do upsampling, mang tính cấu trúc và hệ thống

**Nguyên nhân gốc rễ:**
Tất cả kiến trúc GAN đều cần bước upsampling để tăng resolution từ
latent vector nhỏ lên ảnh đầu ra kích thước lớn. Các phương pháp
upsampling phổ biến — transposed convolution, bilinear interpolation +
conv, nearest neighbor + conv — đều tạo ra pattern tần số đặc trưng
do tính chất toán học của chúng.

**Tại sao đây là vấn đề cơ bản, không phải lỗi ngẫu nhiên:**
Upsampling bằng transposed convolution với stride s tạo ra pattern lặp
lại với chu kỳ s trong frequency domain — được gọi là "checkerboard
artifact". Vì mọi GAN đều dùng upsampling, mọi ảnh GAN đều có artifact
này ở các mức độ khác nhau, bất kể kiến trúc generator cụ thể là gì.

**Hệ quả quan trọng cho đồ án:**
Artifact này xuất hiện nhất quán trên:
- Nhiều kiến trúc GAN khác nhau (StyleGAN, ProGAN, SNGAN, CycleGAN...)
- Nhiều dataset khác nhau (CelebA, FFHQ, LSUN...)
- Nhiều resolution khác nhau (128px, 256px, 1024px)

→ Điều này có nghĩa là detector học từ frequency domain có khả năng
  generalize tốt hơn detector học từ pixel domain — đây là argument
  quan trọng cần đưa vào Chương 2 của báo cáo.

**Lưu ý khi viết báo cáo:**
Deepfake video (face-swap) hơi khác GAN synthesis — artifact một phần
đến từ blending boundary và JPEG re-encoding, không chỉ từ upsampling
thuần túy. Cần thừa nhận điều này trong phần Limitations.

---

### Ý 3 — Dùng biểu diễn tần số để detect deepfake, vượt SOTA

**Phương pháp cụ thể:**
Tác giả không dùng CNN phức tạp. Họ dùng DCT spectrum (tức là magnitude
của DCT 2D toàn ảnh) làm feature, sau đó train một classifier đơn giản
(logistic regression hoặc shallow CNN). Kết quả đã vượt các phương pháp
dùng deep CNN phức tạp hơn nhiều tại thời điểm 2020.

**Kết quả định lượng (từ paper):**
- AUC > 0.99 trên within-dataset evaluation
- Tổng quát tốt hơn các phương pháp pixel-based trong cross-dataset
- Thời gian inference nhanh hơn đáng kể vì feature extraction đơn giản

**Sự khác biệt giữa paper và implement trong đồ án:**
| Tiêu chí | Frank et al. 2020 | Đồ án này |
|---|---|---|
| Input cho frequency branch | DCT toàn ảnh (global) | DCT theo block 8×8 (local, chuẩn JPEG) |
| Feature | Raw DCT magnitude | Mean + Std + Max của high-freq coefficients |
| Classifier | Logistic Regression / shallow CNN | MLP concat với EfficientNetB0 |
| Mục tiêu | GAN-generated images (synthetic) | Deepfake video (face-swap trong eKYC) |

→ Đây chính là "điểm khác biệt" cần trình bày khi hội đồng hỏi:
  "Implementation của bạn khác paper gốc như thế nào?"

---

### Tóm tắt đóng góp của paper vào đồ án

1. Cung cấp justification lý thuyết cho toàn bộ Frequency Stream.
2. Chứng minh frequency features có giá trị độc lập với spatial features.
3. Là citation bắt buộc tại đầu Section 3.2 (DCT Module) trong báo cáo.

**Câu trích dẫn gợi ý cho báo cáo:**
"Frank et al. [2020] chứng minh rằng ảnh GAN chứa artifact có cấu trúc
trong miền tần số do quá trình upsampling, và các artifact này có thể
được khai thác để phân biệt ảnh thật/giả với hiệu quả vượt các phương
pháp dựa trên pixel tại thời điểm công bố."

---
---

## PAPER 2 — Luo et al., CVPR 2021

**Tên đầy đủ:** Generalizing Face Forgery Detection with High-frequency Features
**Tác giả:** Yuchen Luo, Qi Yan, Jie Song, Liangwei Chen, Xing Wang,
             Weiwei Zhang, Chunhua Shen, Nenghai Yu
**Venue:** CVPR 2021 (Conference on Computer Vision and Pattern Recognition)
**Link:** https://arxiv.org/abs/2103.12376
**Code:** https://github.com/crywang/face-forgery-detection

---

### Ý 1 — CNN bị overfit vào texture đặc thù của từng phương pháp giả mạo

**Vấn đề được phát hiện (và đây là contribution lớn nhất):**
Hầu hết CNN detector deepfake đạt accuracy rất cao (>99%) trong
within-database evaluation — tức là train và test trên cùng một
phương pháp giả mạo. Nhưng khi test cross-database (train trên
FaceForensics++, test trên DFDC chẳng hạn), accuracy sụp đổ xuống
gần mức random (~50-60%).

**Tại sao xảy ra — phân tích Grad-CAM:**
Luo et al. dùng Grad-CAM để visualize vùng mà model tập trung khi
phân loại. Kết quả đáng lo ngại:
- Train trên Face2Face → model học tập trung vào vùng miệng
  (vì Face2Face chủ yếu thay đổi miệng khi reenact)
- Khi test trên FaceSwap (thay đổi toàn bộ khuôn mặt) → model
  "bị mù", không biết nhìn vào đâu
- Kết luận: model học shortcut (texture pattern đặc thù của
  từng algorithm) thay vì học dấu hiệu forgery tổng quát.

**Liên quan đến đồ án — điểm quan trọng:**
FaceForensics++ có 4 phương pháp giả mạo, đồ án dùng Deepfakes
và FaceSwap để train, rồi test trên VietEKYC-Deepfake. Đây chính
là cross-domain scenario mà Luo et al. cảnh báo.

→ Argument cho việc dùng high-frequency features: nếu nhánh DCT
  của đồ án học frequency artifacts thay vì spatial texture thì
  nó có khả năng generalize sang VietEKYC tốt hơn spatial-only
  model. Đây là hypothesis cho thí nghiệm Cấu hình D.

---

### Ý 2 — High-frequency noise loại bỏ texture, phơi bày dấu vết giả mạo

**SRM filters là gì:**
Spatial Rich Model (SRM) filters là bộ lọc được thiết kế trong lĩnh
vực steganalysis (phát hiện thông tin ẩn trong ảnh) để trích xuất
nhiễu tần số cao. SRM không phải là một filter đơn lẻ mà là một tập
30 filter, mỗi filter bắt một loại high-frequency residual khác nhau.

**Tại sao SRM hiệu quả hơn edge detector thông thường:**
- SRM được thiết kế để bắt statistical inconsistency — sự không đồng
  nhất thống kê giữa các vùng ảnh.
- Ảnh thật: camera noise lan đều và tự nhiên trên toàn ảnh.
- Ảnh deepfake: vùng khuôn mặt được synthesize/blend có noise pattern
  khác với background — SRM bắt được sự gián đoạn này.

**Khác biệt giữa SRM (paper) và DCT 8×8 (đồ án):**
| Tiêu chí | SRM (Luo et al.) | DCT 8×8 (đồ án) |
|---|---|---|
| Loại filter | 30 high-pass filters cố định | Biến đổi DCT 2D theo block JPEG |
| Cơ sở | Steganalysis literature | JPEG compression standard |
| Output | 30-channel feature map | Vector thống kê 48 chiều |
| Giải thích | Khó giải thích trực quan | Dễ giải thích (liên quan JPEG) |
| Complexity | Cao hơn | Thấp hơn, phù hợp đồ án cá nhân |

→ Trong báo cáo cần giải thích lý do chọn DCT thay vì SRM:
  "DCT 8×8 được chọn vì liên hệ trực tiếp với chuẩn nén JPEG —
  phương thức nén phổ biến nhất trong ảnh eKYC — đồng thời đơn
  giản hơn SRM và dễ giải thích trước hội đồng."

---

### Ý 3 — Ba module chuyên biệt trong kiến trúc two-stream

**Kiến trúc tổng thể:**
Two-stream network gồm RGB Stream (Xception backbone) và
High-Frequency Stream (SRM extraction + CNN), với 3 module
kết nối hai luồng:

**Module 1 — Multi-scale High-Frequency Extraction:**
SRM không chỉ áp dụng một lần lên input ảnh mà được áp dụng
tại nhiều scale trong feature pyramid. Lý do: forgery artifact
tồn tại ở nhiều mức độ chi tiết — coarse level (blending boundary)
và fine level (noise inconsistency). Chỉ nhìn ở một scale sẽ bỏ sót.

**Module 2 — Residual-Guided Spatial Attention:**
SRM noise map được dùng để tạo attention weight cho RGB stream —
thay vì để RGB stream tự quyết định nhìn vào đâu, noise map
"chỉ điểm" cho nó tập trung vào vùng có forgery. Điều này giải
quyết trực tiếp vấn đề Grad-CAM phát hiện ở Ý 1.

**Module 3 — Dual Cross-Modality Attention (DCMA):**
Hai stream không chạy hoàn toàn độc lập. DCMA cho phép:
- RGB features hỏi HF features: "Vùng pixel này có frequency
  anomaly không?"
- HF features hỏi RGB features: "Frequency anomaly này có tương
  ứng với vùng khuôn mặt hay không?"
Tương tác hai chiều này giúp tránh false positive (noise tự nhiên
không phải forgery) và false negative (forgery tinh vi).

**Kết quả định lượng (cross-database):**
- Vượt Xception: +8.5% AUC trong cross-database setting
- Vượt Face X-ray: +4.2% AUC
- Đặc biệt hiệu quả với các phương pháp deepfake chưa thấy khi train

**Điểm quan trọng: đồ án không implement đủ 3 module này**
Đây là limitation cần thừa nhận thẳng trong báo cáo:
"Do hạn chế thời gian và tài nguyên, đồ án implement kiến trúc
two-stream đơn giản hóa: concat feature thay vì DCMA, và không
dùng residual-guided attention. Đây là hướng cải tiến tiếp theo."

---

### Tóm tắt đóng góp của paper vào đồ án

1. Cung cấp justification cho two-stream architecture (spatial + frequency).
2. Giải thích tại sao frequency features giúp generalization
   — lý thuyết nền cho thí nghiệm cross-domain Cấu hình D.
3. Cung cấp benchmark để so sánh: đồ án có thể đối chiếu kết quả
   ablation của mình với bảng so sánh trong paper này.

**Câu trích dẫn gợi ý cho báo cáo:**
"Luo et al. [CVPR 2021] chỉ ra rằng CNN detector deepfake bị overfit
vào texture đặc thù của từng phương pháp giả mạo, trong khi đặc trưng
tần số cao mang tính tổng quát hơn. Đây là cơ sở lý thuyết cho kiến
trúc hybrid spatial + frequency được đề xuất trong đồ án."

---
---

## SO SÁNH HAI PAPER — Điểm giống và khác nhau

| Tiêu chí | Frank et al. 2020 | Luo et al. 2021 |
|---|---|---|
| Bài toán chính | GAN image detection | Face forgery generalization |
| Insight cốt lõi | GAN có frequency artifact | CNN overfit vào texture |
| Frequency tool | DCT spectrum (global) | SRM filters (local, multi-scale) |
| Architecture | Simple classifier on freq features | Complex two-stream + 3 modules |
| Đóng góp chính | Chứng minh frequency domain hữu ích | Giải quyết cross-dataset problem |
| Dùng để justify | Tại sao cần nhánh DCT | Tại sao hybrid tốt hơn single-stream |

---

## ÁP DỤNG VÀO ĐỒ ÁN — Mapping lý thuyết → implementation

| Lý thuyết từ paper | Implement trong đồ án |
|---|---|
| GAN artifact trong DCT (Frank 2020) | Trích hệ số high-freq DCT 8×8 |
| Frequency features bổ sung spatial (Frank 2020) | Concat 48-dim DCT vector với 1280-dim EfficientNetB0 |
| Two-stream architecture (Luo 2021) | Dual-stream: Spatial Stream + Frequency Stream |
| Cross-domain generalization (Luo 2021) | Cấu hình D: test trên VietEKYC sau khi train FF++ |
| Multi-scale extraction (Luo 2021) | Không implement — ghi là future work |
| DCMA attention (Luo 2021) | Không implement — simplify thành concat |

---

## CÂU HỎI HỘI ĐỒNG DỰ KIẾN — từ 2 paper này

**Câu 1:** "Tại sao bạn dùng DCT 8×8 thay vì SRM filters như Luo et al.?"
Trả lời: DCT 8×8 liên hệ trực tiếp với chuẩn JPEG — phương thức
nén phổ biến nhất của ảnh eKYC và ảnh CCCD. Deepfake video được
lưu và truyền qua JPEG compression nhiều lần, nên artifact JPEG là
tín hiệu thực tế và có thể giải thích được. SRM phức tạp hơn và
không có lý do domain-specific rõ ràng trong bài toán eKYC.

**Câu 2:** "Frank et al. dùng DCT toàn ảnh, bạn dùng block 8×8 — khác nhau gì?"
Trả lời: DCT toàn ảnh (global) capture được frequency pattern tổng
thể nhưng mất thông tin vị trí không gian (spatial locality). DCT
8×8 (local) giữ được thông tin vị trí — artifact có thể tập trung
ở một vùng nhất định của khuôn mặt (ví dụ đường biên blend). Ngoài
ra, block 8×8 đúng chuẩn JPEG compression — phù hợp hơn với bài
toán eKYC nơi ảnh thường được nén.

**Câu 3:** "Kết quả của bạn có generalize được không, hay chỉ tốt trên FF++?"
Trả lời: Đây là câu hỏi mà Luo et al. đặt ra. Cấu hình D trong
ablation study của đồ án trực tiếp kiểm tra điều này — train trên
FF++, fine-tune và test trên VietEKYC. Kết quả Cấu hình D sẽ cho
thấy mức độ generalization thực tế. Nếu F1 giảm đáng kể từ FF++
sang VietEKYC, đây là hạn chế được thừa nhận và là hướng cải
tiến bằng cách implement attention mechanism như Luo et al.

---

## THAM KHẢO BỔ SUNG (đọc nếu có thêm thời gian)

- Rossler et al. 2019 — FaceForensics++ dataset paper
  https://arxiv.org/abs/1901.08971
  (Cần đọc phần dataset description để viết Chương 2)

- Deng et al. 2019 — ArcFace paper
  https://arxiv.org/abs/1801.07698
  (Cho phần Face Matching — chỉ cần đọc Abstract + Experiments)

- Soukupova & Cech 2016 — EAR paper
  https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf
  (Công thức EAR — chỉ cần Section 2, 1 trang)