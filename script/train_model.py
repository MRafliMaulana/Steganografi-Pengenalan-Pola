import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Pastikan folder root proyek masuk ke sys.path agar import 'src' selalu berhasil
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.model_cnn import CLASSES, CharPatternCNN
from src.preprocessing import preprocess_image

# ==========================================
# KONFIGURASI TRAINING
# ==========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATASET_DIR = BASE_DIR / "dataset_final"
SCENARIO_DIR = BASE_DIR / "dataset_uji_skenario" / "citra_ekstrem"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

EPOCHS = 35
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# DATASET PYTORCH
# ==========================================
class PatternDataset(Dataset):
    def __init__(self, split_dir: Path, augment: bool = False):
        self.samples = []
        for idx, cls_name in enumerate(CLASSES):
            cls_dir = split_dir / cls_name
            for img_path in sorted(cls_dir.glob("*.png")):
                self.samples.append((img_path, idx))

        self.augment = augment
        self.aug_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomAffine(
                degrees=12,
                translate=(0.08, 0.08),
                scale=(0.90, 1.10),
                fill=0,
            ),
            transforms.ToTensor(),  # otomatis normalisasi ke [0.0, 1.0]
        ])
        self.base_transform = transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as im:
            proc_28 = preprocess_image(im)

        if self.augment:
            tensor = self.aug_transform(proc_28)
        else:
            tensor = self.base_transform(proc_28)
        return tensor, label, str(img_path)


# ==========================================
# TRAINING & EVALUASI
# ==========================================
def evaluate_loader(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs, all_paths = [], [], [], []

    with torch.no_grad():
        for x, y, paths in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.max(dim=1).values.cpu().numpy())
            all_paths.extend(paths)

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, np.array(all_labels), np.array(all_preds), np.array(all_probs), all_paths


def save_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Grafik Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc")
    ax2.set_title("Grafik Akurasi (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_curve.png", dpi=150)
    plt.close()


def save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES
    )
    plt.title(f"Confusion Matrix Data Uji (Test Set: {len(y_true)} Citra)")
    plt.xlabel("Prediksi Model")
    plt.ylabel("Label Sebenarnya")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def save_preprocessing_examples(paths, y_true, y_pred, probs):
    """Simpan bukti visual Asli vs Preprocessing 28x28 + Tebakan untuk Bab 4 Laporan."""
    chosen_indices = []
    for cls_idx in range(len(CLASSES)):
        idx_list = [i for i, lbl in enumerate(y_true) if lbl == cls_idx]
        if idx_list:
            chosen_indices.append(random.choice(idx_list))

    n = len(chosen_indices)
    fig, axes = plt.subplots(n, 2, figsize=(6, n * 1.9))
    fig.suptitle("Bukti Citra Asli vs Preprocessing (28x28) & Prediksi", fontsize=12, fontweight="bold")

    for row, idx in enumerate(chosen_indices):
        with Image.open(paths[idx]) as im:
            proc = preprocess_image(im)
            axes[row, 0].imshow(im)
            axes[row, 0].set_title(f"Asli (Label: {CLASSES[y_true[idx]]})", fontsize=9)
            axes[row, 0].axis("off")

            axes[row, 1].imshow(proc, cmap="gray")
            status = "BENAR" if y_true[idx] == y_pred[idx] else "SALAH"
            axes[row, 1].set_title(
                f"28x28 -> Pred: {CLASSES[y_pred[idx]]} ({probs[idx]*100:.1f}%) [{status}]",
                fontsize=9,
            )
            axes[row, 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(OUTPUT_DIR / "contoh_preprocessing.png", dpi=150)
    plt.close()


def test_extreme_scenarios(model):
    if not SCENARIO_DIR.exists():
        return
    print("\n--- Uji Skenario Citra Ekstrem (Latar Ramai & Transparan) ---")
    model.eval()
    to_tensor = transforms.ToTensor()
    with torch.no_grad():
        for img_path in sorted(SCENARIO_DIR.glob("*.png")):
            with Image.open(img_path) as im:
                proc = preprocess_image(im)
            x = to_tensor(proc).unsqueeze(0).to(DEVICE)
            probs = torch.softmax(model(x), dim=1)[0]
            pred_idx = torch.argmax(probs).item()
            conf = probs[pred_idx].item() * 100
            print(f"  {img_path.name:28s} -> Prediksi: {CLASSES[pred_idx]:7s} ({conf:.2f}%)")


def main():
    print(f"Menjalankan training pada device: {DEVICE}")
    train_ds = PatternDataset(DATASET_DIR / "train", augment=True)
    val_ds = PatternDataset(DATASET_DIR / "val", augment=False)
    test_ds = PatternDataset(DATASET_DIR / "test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = CharPatternCNN(num_classes=len(CLASSES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    best_val_acc = 0.0
    best_model_path = MODEL_DIR / "cnn_char_model.pth"
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, correct = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = running_loss / len(train_ds)
        train_acc = correct / len(train_ds)
        val_loss, val_acc, _, _, _, _ = evaluate_loader(model, val_loader, criterion)
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"model_state_dict": model.state_dict(), "classes": CLASSES},
                best_model_path,
            )

        if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%"
            )

    # Muat model terbaik lalu uji di Test Set
    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, y_true, y_pred, probs, paths = evaluate_loader(
        model, test_loader, criterion
    )

    print(f"\n=== HASIL EVALUASI TEST SET ({len(y_true)} Citra) ===")
    print(f"Test Accuracy : {test_acc * 100:.2f}%")
    print(f"Test Loss     : {test_loss:.4f}\n")

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    print(report)

    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    save_training_curves(history)
    save_confusion_matrix(y_true, y_pred)
    save_preprocessing_examples(paths, y_true, y_pred, probs)
    test_extreme_scenarios(model)

    print(f"\nModel terbaik tersimpan di : {best_model_path}")
    print(f"Grafik & bukti laporan di  : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()