import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "dataset_final" / "train"
OUT_PREVIEW = BASE_DIR / "preview_dataset.png"

CLASSES = ["0", "1", "2", "3", "4", "A", "B", "C", "D", "E", "Lainnya"]

fig, axes = plt.subplots(len(CLASSES), 5, figsize=(10, 18))
fig.suptitle("Sampel Dataset Final (11 Kelas: 0-4, A-E, dan Lainnya)", fontsize=14, fontweight="bold")

for row_idx, cls in enumerate(CLASSES):
    cls_dir = TRAIN_DIR / cls
    imgs = sorted(list(cls_dir.glob("*.png")))
    samples = random.sample(imgs, min(5, len(imgs)))

    for col_idx in range(5):
        ax = axes[row_idx, col_idx]
        if col_idx < len(samples):
            im = Image.open(samples[col_idx])
            ax.imshow(im)
            tag = samples[col_idx].stem.split("_")[-1]
            ax.set_title(f"{cls} ({tag})", fontsize=8)
        ax.axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(OUT_PREVIEW, dpi=150)
print(f"Preview berhasil disimpan di: {OUT_PREVIEW}")