import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt



import torch
import torchvision
print(torch.__version__)          # es. 2.4.0+cu121 o 2.5.0
print(torchvision.__version__)    # es. 0.19.0 o 0.20.0
# ────────────────────────────────────────────────
# CONFIGURAZIONE
# ────────────────────────────────────────────────

DATA_DIR = "pet"                  # cartella che contiene cat/ e dog/
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 8
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Usiamo device: {DEVICE}")

# ────────────────────────────────────────────────
# Trasformazioni (data augmentation + normalizzazione)
# ────────────────────────────────────────────────

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ────────────────────────────────────────────────
# Carichiamo tutto il dataset
# ────────────────────────────────────────────────

full_dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=train_transform
)

# Controlliamo quante immagini e classi abbiamo
print(f"Immagini totali trovate: {len(full_dataset)}")
print(f"Classi: {full_dataset.classes}")           # dovrebbe essere ['cat', 'dog']

# Split: 80% train, 10% validation, 10% test
train_size = int(0.8 * len(full_dataset))
val_size   = int(0.1 * len(full_dataset))
test_size  = len(full_dataset) - train_size - val_size

train_ds, val_ds, test_ds = random_split(
    full_dataset,
    [train_size, val_size, test_size]
)

# Applichiamo la trasformazione di test solo a validation e test
val_ds.dataset.transform = test_transform
test_ds.dataset.transform = test_transform

# ────────────────────────────────────────────────
# DataLoader
# ────────────────────────────────────────────────

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

# ────────────────────────────────────────────────
# Modello (ResNet18 pre-addestrato – ottimo compromesso)
# ────────────────────────────────────────────────

model = models.resnet18(weights="IMAGENET1K_V1")
# Congeliamo i layer convoluzionali (transfer learning)
for param in model.parameters():
    param.requires_grad = False

# Sostituiamo l'ultimo layer
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)          # 2 classi: cat / dog

model = model.to(DEVICE)

# ────────────────────────────────────────────────
# Loss, optimizer, scheduler
# ────────────────────────────────────────────────

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)   # solo i parametri del fc
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)

# ────────────────────────────────────────────────
# Funzione di training + validation
# ────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), correct / total


# ────────────────────────────────────────────────
# Ciclo di training principale
# ────────────────────────────────────────────────

best_acc = 0.0

for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
    val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    scheduler.step()

    # Salviamo il modello migliore
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_model_cats_dogs.pth")
        print("→ Modello migliorato salvato!")

print("\nAllenamento terminato. Migliore accuracy su validation:", best_acc)

# ────────────────────────────────────────────────
# Test finale
# ────────────────────────────────────────────────

test_loss, test_acc = validate(model, test_loader, criterion, DEVICE)
print(f"\nRisultati sul TEST set:\nLoss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")