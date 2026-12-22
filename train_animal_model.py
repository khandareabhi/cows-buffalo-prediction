# train_animal_model_progress.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50, ResNet50_Weights
import os
import time
from tqdm import tqdm  # for progress bar

# ----------------- Get dataset path from user -----------------
DATA_DIR = input("Enter the full path of your dataset folder: ").strip()
if not os.path.exists(DATA_DIR):
    raise Exception(f"Path does not exist: {DATA_DIR}")

BATCH_SIZE = 16
EPOCHS = 10

LEARNING_RATE = 0.001
NUM_CLASSES = len(os.listdir(DATA_DIR))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------- Transforms -----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.Lambda(lambda img: img.convert("RGB")),  # Convert to RGB
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# Dataset & DataLoader
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ----------------- Model -----------------
model = resnet50(weights=ResNet50_Weights.DEFAULT)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Replace the last FC layer
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

# Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

# ----------------- Training -----------------
start_time = time.time()

for epoch in range(EPOCHS):
    running_loss = 0.0
    progress_bar = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{EPOCHS}]", leave=False)
    
    for inputs, labels in progress_bar:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss = running_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {epoch_loss:.4f}")

end_time = time.time()
total_time = end_time - start_time
print(f"✅ Training complete. Total time: {total_time/60:.2f} minutes")

# Save model
MODEL_SAVE_PATH = "cattle_breed_resnet50.pth"
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"✅ Model saved as '{MODEL_SAVE_PATH}'")
