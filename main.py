from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
import soundfile as sf
import io

class CheckAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
genres = torch.load("labels.pth", map_location="cpu")
index_to_label = {ind: lab for ind, lab in enumerate(genres)}
model = CheckAudio()
model.load_state_dict(torch.load("model.pth", map_location=torch.device("cpu")))
model.to(device)
model.eval()
transform = transforms.MelSpectrogram(sample_rate=22050, n_mels=64)
max_len = 660000
mel_len = 500

def preprocess_audio(waveform, transform, max_len=660000, mel_len=500):
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.tensor(waveform).unsqueeze(0)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[1] > max_len:
        waveform = waveform[:, :max_len]
    elif waveform.shape[1] < max_len:
        waveform = F.pad(waveform, (0, max_len - waveform.shape[1]))
    mel = transform(waveform)
    if mel.shape[2] > mel_len:
        mel = mel[:, :, :mel_len]
    elif mel.shape[2] < mel_len:
        mel = F.pad(mel, (0, mel_len - mel.shape[2]))
    return mel

check_audio = FastAPI(title="Audio Genre Classifier")

@check_audio.post("/predict/")
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Файл не получен")
        wf, sr = sf.read(io.BytesIO(data), dtype="float32")
        wf = torch.tensor(wf).T
        mel = preprocess_audio(wf, transform).unsqueeze(0).to(device)
        with torch.no_grad():
            y_pred = model(mel)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            pred_class = index_to_label[pred_ind]
        return {"index": pred_ind, "genre": pred_class}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(check_audio, host="127.0.0.1", port=8000)
