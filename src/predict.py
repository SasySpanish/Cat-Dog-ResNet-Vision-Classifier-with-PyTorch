import torch
from torchvision import models, transforms
from PIL import Image
import sys

# ────────────────────────────────────────────────
# CONFIGURAZIONE
# ────────────────────────────────────────────────

MODEL_PATH = "best_model_cats_dogs.pth"          # o percorso completo
IMG_SIZE = 224                                   # deve essere lo stesso usato nel training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ['gatto', 'cane']                  # ordine: 0 = cat, 1 = dog (come in ImageFolder)

# ────────────────────────────────────────────────
# Trasformazioni (stesse del test set!)
# ────────────────────────────────────────────────

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ────────────────────────────────────────────────
# Carica il modello
# ────────────────────────────────────────────────

model = models.resnet18(weights=None)            # non carichiamo pesi pretrained qui
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, 2)      # 2 classi

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()                                     # modalità inference (no dropout, batchnorm fixed)

print("Modello caricato con successo!")

# ────────────────────────────────────────────────
# Funzione di predizione
# ────────────────────────────────────────────────

def predict_image(image_path):
    try:
        # Apri immagine
        img = Image.open(image_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0)   # aggiungi batch dimension
        img_tensor = img_tensor.to(DEVICE)

        with torch.no_grad():
            output = model(img_tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item() * 100

        label = CLASS_NAMES[predicted_class]
        print(f"\nImmagine: {image_path}")
        print(f"Predizione: {label.upper()} ({confidence:.2f}%)")
        print(f"Probabilità: gatto {probabilities[0]:.4f} | cane {probabilities[1]:.4f}")

    except Exception as e:
        print(f"Errore: {e}")

# ────────────────────────────────────────────────
# Esecuzione
# ────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python predict.py percorso/alla/tua/foto.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    predict_image(image_path)