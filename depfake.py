# ================================
# 🔥 DEEPFAKE DETECTION (STABLE + FAST + TB STYLE)
# ================================

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# ================================
# TRANSFORMS (IMPORTANT FOR ACCURACY)
# ================================
train_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

val_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# ================================
# DATASET
# ================================
class DeepFakeDataset(Dataset):
    def __init__(self, root_dir, transform):
        self.data = datasets.ImageFolder(root=root_dir, transform=transform)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, label = self.data[idx]
        return img, label

# ================================
# PATH
# ================================
base_path = "/content/drive/MyDrive/Deepfake/Dataset"

train_ds = DeepFakeDataset(os.path.join(base_path, "Train"), train_tf)
val_ds = DeepFakeDataset(os.path.join(base_path, "Validation"), val_tf)
test_ds = DeepFakeDataset(os.path.join(base_path, "Test"), val_tf)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

# ================================
# MODEL (TB STYLE ENSEMBLE)
# ================================
class DeepFakeModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.eff = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=0)
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=0)

        self.fc = nn.Sequential(
            nn.Linear(1280 + 768, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        f1 = self.eff(x)
        f2 = self.swin(x)

        x = torch.cat([f1, f2], dim=1)
        return self.fc(x)

model = DeepFakeModel().to(device)

# ================================
# TRAIN SETUP
# ================================
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

scaler = torch.cuda.amp.GradScaler()

# ================================
# EVALUATION
# ================================
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total

# ================================
# TRAIN FUNCTION
# ================================
def train_model(model, train_loader, val_loader, epochs=10):
    best_acc = 0

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        val_acc = evaluate(model, val_loader)

        print(f"Epoch {epoch+1} | Loss {total_loss:.4f} | Train {train_acc:.4f} | Val {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best.pth")

        scheduler.step()

# ================================
# TRAIN
# ================================
train_model(model, train_loader, val_loader, epochs=10)

# ================================
# TEST
# ================================
model.load_state_dict(torch.load("best.pth"))
model.eval()

y_true, y_pred, y_prob = [], [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)

        probs = torch.softmax(outputs, dim=1)[:,1].cpu().numpy()
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        y_true.extend(labels.numpy())
        y_pred.extend(preds)
        y_prob.extend(probs)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1:", f1_score(y_true, y_pred))
print("AUC:", roc_auc_score(y_true, y_prob))

# ================================
# CONFUSION MATRIX
# ================================
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ================================
# ROC CURVE
# ================================
fpr, tpr, _ = roc_curve(y_true, y_prob)

plt.figure()
plt.plot(fpr, tpr, label="AUC = %.2f" % roc_auc_score(y_true, y_prob))
plt.plot([0,1],[0,1],'--')
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()
plt.show()




# =======================================================================
# ================================
# 🔥 FULL DEEPFAKE DETECTION (ONE CELL)
# ================================

# INSTALL
!pip install -q torch==2.2.2 torchvision==0.17.2 timm==0.9.12 pillow==10.4.0 numpy==1.26.4

# IMPORTS
import os
import torch
import torch.nn as nn
import timm
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score
from PIL import Image
from google.colab import drive, files

# DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# MOUNT DRIVE
drive.mount('/content/drive')

# ================================
# TRANSFORMS
# ================================
train_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

val_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# ================================
# DATASET
# ================================
class DeepFakeDataset(Dataset):
    def __init__(self, root_dir, transform):
        self.data = datasets.ImageFolder(root=root_dir, transform=transform)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# PATH
base_path = "/content/drive/MyDrive/Deepfake/Dataset"

train_ds = DeepFakeDataset(os.path.join(base_path, "Train"), train_tf)
val_ds = DeepFakeDataset(os.path.join(base_path, "Validation"), val_tf)
test_ds = DeepFakeDataset(os.path.join(base_path, "Test"), val_tf)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)
test_loader = DataLoader(test_ds, batch_size=32)

# ================================
# MODEL
# ================================
class DeepFakeModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.eff = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=0)
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, num_classes=0)

        self.fc = nn.Sequential(
            nn.Linear(1280 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        f1 = self.eff(x)
        f2 = self.swin(x)
        return self.fc(torch.cat([f1, f2], dim=1))

model = DeepFakeModel().to(device)

# ================================
# TRAIN SETUP
# ================================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
scaler = torch.cuda.amp.GradScaler()

# ================================
# FUNCTIONS
# ================================
def evaluate(loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    return correct / total


def train(epochs=10):
    best = 0

    for ep in range(epochs):
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                out = model(x)
                loss = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        val_acc = evaluate(val_loader)

        print(f"Epoch {ep+1} | Loss {total_loss:.4f} | Val Acc {val_acc:.4f}")

        if val_acc > best:
            best = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': train_ds.data.classes
            }, "/content/deepfake_model.pth")

        scheduler.step()

# ================================
# TRAIN
# ================================
train(10)

# ================================
# LOAD BEST MODEL
# ================================
checkpoint = torch.load("/content/deepfake_model.pth")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# ================================
# TEST
# ================================
y_true, y_pred = [], []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        out = model(x)
        pred = out.argmax(1).cpu()

        y_true.extend(y.numpy())
        y_pred.extend(pred.numpy())

print("Test Accuracy:", accuracy_score(y_true, y_pred))

# ================================
# PREDICT FUNCTION
# ================================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

class_names = checkpoint['class_names']

def predict(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img)
        prob = torch.softmax(out, dim=1)
        pred = prob.argmax(1).item()

    return class_names[pred], float(prob[0][pred])

# ================================
# TEST SINGLE IMAGE
# ================================
# Put any image path here
# print(predict("/content/sample.jpg"))

# ================================
# DOWNLOAD MODEL
# ================================
files.download("/content/deepfake_model.pth")

# ======================================================================================================================================================================
# ================================
# 🔥 INSTALL
# ================================
!pip install -q torch==2.2.2 torchvision==0.17.2 timm==0.9.12 gradio pillow numpy

# ================================
# IMPORTS
# ================================
import gradio as gr
import torch
import torch.nn as nn
import timm
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

# ================================
# DEVICE
# ================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================
# MODEL (SAME AS TRAINED)
# ================================
class DeepFakeModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.eff = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=0)
        self.swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=0)

        self.fc = nn.Sequential(
            nn.Linear(1280 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        f1 = self.eff(x)
        f2 = self.swin(x)
        return self.fc(torch.cat([f1, f2], dim=1))

# ================================
# LOAD MODEL
# ================================
model = DeepFakeModel().to(device)

checkpoint = torch.load("/content/deepfake_model.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

class_names = checkpoint['class_names']

# ================================
# TRANSFORM
# ================================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# ================================
# GRAD-CAM FUNCTION (PYTORCH)
# ================================
def generate_gradcam(model, image_tensor):

    image_tensor.requires_grad = True

    # Forward
    output = model(image_tensor)
    pred_class = output.argmax(dim=1)

    # Backward
    model.zero_grad()
    output[0, pred_class].backward()

    # Get gradients from EfficientNet last layer
    gradients = image_tensor.grad.data[0].cpu().numpy()

    # Create heatmap (simple but effective)
    heatmap = np.mean(np.abs(gradients), axis=0)

    heatmap = np.maximum(heatmap, 0)
    heatmap /= (heatmap.max() + 1e-8)

    return heatmap

# ================================
# PREDICTION FUNCTION
# ================================
def predict_deepfake(image):

    orig = image.copy()

    img = Image.fromarray(image).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    label = class_names[pred]
    confidence = float(probs[0][pred]) * 100

    # Grad-CAM
    heatmap = generate_gradcam(model, img_tensor.clone())

    heatmap = cv2.resize(heatmap, (orig.shape[1], orig.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(orig, 0.6, heatmap_color, 0.4, 0)

    return label, round(confidence, 2), overlay

# ================================
# GRADIO UI
# ================================
interface = gr.Interface(
    fn=predict_deepfake,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=[
        gr.Label(label="Prediction"),
        gr.Number(label="Confidence (%)"),
        gr.Image(label="Heatmap (Explainability)")
    ],
    title="Deepfake Detection System",
    description="Upload an image to detect whether it is REAL or FAKE using deep learning with explainability (Grad-CAM)."
)

interface.launch(share=True)
