import io, json, os
from pathlib import Path

import torch, torch.nn as nn, torchvision
from torchvision import transforms as T
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException

BASE = Path(os.environ.get("MODEL_DIR", "/app"))
app = FastAPI(title="Food-101 classifier")

ckpt = torch.load(BASE / "model.pt", map_location="cpu")
CLASSES = ckpt["classes"]
model = torchvision.models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()
torch.set_num_threads(max(1, os.cpu_count() or 1))

tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@app.get("/accuracy")
def accuracy():
    return json.loads((BASE / "metrics.json").read_text())


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        im = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "not an image")
    with torch.inference_mode():
        p = torch.softmax(model(tf(im).unsqueeze(0)), 1)[0]
    c = int(p.argmax())
    return {"label": CLASSES[c], "confidence": round(float(p[c]), 4)}
