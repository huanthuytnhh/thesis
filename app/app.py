"""
Deepfake Detection App for Hugging Face Spaces
Deploy tại: https://huggingface.co/spaces/{username}/deepfake-ekyc
"""

import gradio as gr
import torch
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

# Import model (sẽ được load từ checkpoint)
import sys
sys.path.append('../src')
from model import DeepfakeDetector

# Constants
MODEL_PATH = "checkpoints/best_model.pth"  # Sẽ được upload cùng app
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = None

def load_model():
    """Load trained model"""
    global model
    if model is None:
        model = DeepfakeDetector(config='A', num_classes=2)
        if os.path.exists(MODEL_PATH):
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(DEVICE)
            model.eval()
    return model

def preprocess_frame(frame):
    """Preprocess frame for model"""
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    return transform(pil_img).unsqueeze(0)

def predict_image(image):
    """Predict single image"""
    try:
        model = load_model()
        
        # Preprocess
        input_tensor = preprocess_image(image).to(DEVICE)
        
        # Predict
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred].item()
        
        label = "FAKE" if pred == 1 else "REAL"
        
        return {
            "prediction": label,
            "confidence": f"{confidence:.2%}",
            "real_probability": f"{probs[0][0].item():.2%}",
            "fake_probability": f"{probs[0][1].item():.2%}"
        }
    except Exception as e:
        return {"error": str(e)}

def preprocess_image(image):
    """Preprocess uploaded image"""
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image)
    else:
        pil_img = image
    
    return transform(pil_img).unsqueeze(0)

def predict_video(video_path, sample_rate=5):
    """Predict on video"""
    try:
        model = load_model()
        
        cap = cv2.VideoCapture(video_path)
        frame_preds = []
        frame_confs = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_rate == 0:
                input_tensor = preprocess_frame(frame).to(DEVICE)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.softmax(output, dim=1)
                    pred = torch.argmax(probs, dim=1).item()
                    conf = probs[0][pred].item()
                
                frame_preds.append(pred)
                frame_confs.append(conf)
            
            frame_count += 1
        
        cap.release()
        
        # Aggregate
        fake_ratio = np.mean(frame_preds)
        final_pred = "FAKE" if fake_ratio > 0.5 else "REAL"
        avg_conf = np.mean(frame_confs)
        
        return {
            "prediction": final_pred,
            "confidence": f"{avg_conf:.2%}",
            "frames_analyzed": len(frame_preds),
            "fake_frame_ratio": f"{fake_ratio:.2%}",
            "video_fps": int(cap.get(cv2.CAP_PROP_FPS))
        }
    except Exception as e:
        return {"error": str(e)}

# Gradio Interface
def create_interface():
    with gr.Blocks(title="Deepfake Detection for eKYC") as demo:
        gr.Markdown("""
        # 🔍 Deepfake Detection for eKYC
        
        **Phát hiện khuôn mặt giả mạo (Deepfake) trong video eKYC**
        
        ### Mô hình:
        - **Cơ sở**: EfficientNet-B0 + DCT Analysis
        - **Kích thước input**: 224×224
        - **Tập huấn luyện**: FaceForensics++ + VietEKYC
        """)
        
        with gr.Tab("📷 Image Detection"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(
                        label="Upload Image",
                        type="pil"
                    )
                    image_btn = gr.Button("Analyze", variant="primary")
                
                with gr.Column():
                    image_output = gr.JSON(label="Results")
            
            gr.Markdown("""
            **Hướng dẫn:**
            1. Upload ảnh khuôn mặt cần kiểm tra
            2. Click "Analyze"
            3. Xem kết quả dự đoán
            """)
        
        with gr.Tab("🎥 Video Detection"):
            with gr.Row():
                with gr.Column():
                    video_input = gr.Video(label="Upload Video")
                    sample_rate = gr.Slider(
                        minimum=1, maximum=30, value=5, step=1,
                        label="Sample every N frames"
                    )
                    video_btn = gr.Button("Analyze", variant="primary")
                
                with gr.Column():
                    video_output = gr.JSON(label="Results")
            
            gr.Markdown("""
            **Hướng dẫn:**
            1. Upload video cần kiểm tra
            2. Chọn tần suất lấy mẫu frames
            3. Click "Analyze"
            4. Xem kết quả tổng hợp
            """)
        
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
            ### Thông tin dự án
            
            **Tên đồ án:** Phát hiện Deepfake trong hệ thống eKYC sử dụng DCT và Deep Learning
            
            **Tác giả:** [Your Name]
            
            **Trường:** UIT - Đại học Quốc gia TP.HCM
            
            **Công nghệ:**
            - PyTorch
            - DCT (Discrete Cosine Transform)
            - EfficientNet
            - InsightFace
            
            **GitHub:** [github.com/username/thesis-deepfake-ekyc](https://github.com)
            """)
        
        # Event handlers
        image_btn.click(
            fn=predict_image,
            inputs=image_input,
            outputs=image_output
        )
        
        video_btn.click(
            fn=predict_video,
            inputs=[video_input, sample_rate],
            outputs=video_output
        )
    
    return demo

if __name__ == "__main__":
    demo = create_interface()
    demo.launch()