import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

# ---------------- Config ----------------
DATA_DIR = "dataset"  # your dataset folder with class subfolders
MODEL_PATH = "cattle_breed_resnet50.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE}")

# ---------------- Load Class Names ----------------
CLASS_NAMES = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
NUM_CLASSES = len(CLASS_NAMES)
if NUM_CLASSES == 0:
    raise Exception("❌ No class folders found in dataset directory.")

# ---------------- Load Model ----------------
def load_model(model_path, num_classes, device):
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, nn.Module):
        model = checkpoint.to(device)
    elif isinstance(checkpoint, dict):
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        try:
            model.load_state_dict(checkpoint)
        except RuntimeError:
            model.load_state_dict(checkpoint, strict=False)
        model = model.to(device)
    else:
        raise Exception("❌ Unknown checkpoint type.")

    model.eval()
    return model

model = load_model(MODEL_PATH, NUM_CLASSES, DEVICE)

# ---------------- Image Transform ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# ---------------- Prediction ----------------
def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, idx = torch.max(probs, 1)
    breed = CLASS_NAMES[idx.item()]
    confidence = conf.item()
    return breed, confidence
