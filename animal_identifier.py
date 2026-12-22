# predict_resnet50_safe_v3.py - Robust cattle breed prediction using ResNet50

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import os
import sys

# ----------------- Config -----------------
# Default paths (can override via CLI)
DATA_DIR = "dataset"  # dataset folder with class subfolders
MODEL_PATH = "cattle_breed_resnet50.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE}")

# ----------------- Load Class Names -----------------
if not os.path.exists(DATA_DIR):
    sys.exit(f"❌ Dataset path does not exist: {DATA_DIR}")

CLASS_NAMES = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
NUM_CLASSES = len(CLASS_NAMES)
if NUM_CLASSES == 0:
    sys.exit("❌ No class folders found in dataset directory.")

# ----------------- Load Model -----------------
def load_model(model_path, num_classes, device):
    if not os.path.exists(model_path):
        sys.exit(f"❌ Model file not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, nn.Module):
        print("✅ Full model loaded from checkpoint.")
        model = checkpoint.to(device)

    elif isinstance(checkpoint, dict):
        print("✅ Loading ResNet50 with state_dict...")
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        try:
            model.load_state_dict(checkpoint)
            print("✅ state_dict loaded successfully.")
        except RuntimeError as e:
            print(f"⚠️ state_dict mismatch: {e}")
            print("⚠️ Retrying with strict=False...")
            model.load_state_dict(checkpoint, strict=False)
            print("✅ Loaded partially with strict=False.")
        model = model.to(device)

    else:
        sys.exit("❌ Unknown checkpoint type. Cannot load model.")

    model.eval()
    return model

model = load_model(MODEL_PATH, NUM_CLASSES, DEVICE)

# ----------------- Image Transform -----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# ----------------- Prediction -----------------
def predict_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        conf, idx = torch.max(probabilities, 1)

    return CLASS_NAMES[idx.item()], conf.item()

# ----------------- Visualization -----------------
def show_prediction(image_path, breed, confidence):
    try:
        img = Image.open(image_path)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Predicted: {breed} ({confidence*100:.2f}%)")
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not display image: {e}")

# ----------------- Main -----------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_resnet50_safe_v3.py <image_path>")
        sys.exit(1)

    IMAGE_PATH = sys.argv[1]

    try:
        breed, conf = predict_image(IMAGE_PATH)
        print(f"🎯 Predicted Breed: {breed}")
        print(f"📊 Confidence: {conf*100:.2f}%")

        # Show image only if running locally
        if os.environ.get("DISPLAY"):  
            show_prediction(IMAGE_PATH, breed, conf)

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
