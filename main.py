import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
import numpy as np
import tempfile
import os

# ---------------------------
# Model definition (same as training)
# ---------------------------
class VideoClassifier(nn.Module):
    def __init__(self, backbone="resnet50", temporal="lstm", num_classes=2, hidden_dim=512, bidirectional=True):
        super(VideoClassifier, self).__init__()

        if backbone == "resnet50":
            base = models.resnet50(pretrained=False)
            self.backbone = nn.Sequential(*list(base.children())[:-2])
            latent_dim = 2048
        else:
            raise ValueError("Unsupported backbone")

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        if temporal == "lstm":
            self.temporal = nn.LSTM(latent_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
            feat_dim = hidden_dim * (2 if bidirectional else 1)
        else:
            raise ValueError("Unsupported temporal model")

        self.dp = nn.Dropout(0.4)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.shape
        x = x.view(batch_size * seq_len, c, h, w)
        fmap = self.backbone(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_len, -1)
        x, _ = self.temporal(x)
        x = torch.mean(x, dim=1)
        out = self.fc(self.dp(x))
        return out


# ---------------------------
# Load model
# ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = VideoClassifier(backbone="resnet50", temporal="lstm", bidirectional=True)
model.load_state_dict(torch.load("video_classification_model_resnet_lstm_bidirectional_20.pth", map_location=device))
model.to(device)
model.eval()

# ---------------------------
# Preprocessing
# ---------------------------
im_size = 112
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((im_size, im_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

def process_video(video_path, sequence_length=20):
    frames = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < sequence_length:
        step = 1
    else:
        step = total_frames // sequence_length

    count = 0
    for i in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = transform(frame)
        frames.append(frame)
        count += 1
        if count >= sequence_length:
            break
    cap.release()

    frames = torch.stack(frames).unsqueeze(0)  # [1, seq_len, C, H, W]
    return frames


# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🎥 Deepfake Detection App")
st.write("Upload a video and the model will classify it as **REAL** or **FAKE**.")

uploaded_file = st.file_uploader("Upload a video (.mp4)", type=["mp4"])

if uploaded_file is not None:
    # Save temp file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    tfile.close()  # ✅ close so Windows unlocks it

    # Show uploaded video
    st.video(tfile.name)

    st.write("⏳ Processing video...")
    video_tensor = process_video(tfile.name).to(device)

    with torch.no_grad():
        outputs = model(video_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        pred = np.argmax(probs)

    label_map = {0: "FAKE", 1: "REAL"}
    st.subheader(f"✅ Prediction: {label_map[pred]}")
    st.write(f"Confidence: {probs[pred]*100:.2f}%")

    # ❌ Removed os.unlink so video keeps playing
    st.info("Note: Temporary video file is kept so it can play in the browser.")
