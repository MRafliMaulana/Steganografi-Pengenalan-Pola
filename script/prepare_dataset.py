import json
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ==========================================
# KONFIGURASI UTAMA
# ==========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CHARS_DIR = BASE_DIR / "dataset_raw" / "English"
RAW_NATURAL_DIR = BASE_DIR / "dataset_raw" / "natural_images"

OUT_DATASET_DIR = BASE_DIR / "dataset_final"
OUT_SCENARIO_DIR = BASE_DIR / "dataset_uji_skenario"

TARGET_SIZE = (128, 128)
SAMPLES_PER_CLASS = 120  # 84 train, 18 val, 18 test
SPLIT_RATIO = (0.70, 0.15, 0.15)  # train, val, test

# Pemetaan standar Chars74K (Sample001..Sample015) untuk 10 kelas utama
CHARS74K_MAP = {
    "0": ["Sample001", "0"],
    "1": ["Sample002", "1"],
    "2": ["Sample003", "2"],
    "3": ["Sample004", "3"],
    "4": ["Sample005", "4"],
    "A": ["Sample011", "A"],
    "B": ["Sample012", "B"],
    "C": ["Sample013", "C"],
    "D": ["Sample014", "D"],
    "E": ["Sample015", "E"],
}

# Karakter di luar ruang lingkup: 5-9 (Sample006-010), F-Z (Sample016-036), a-z (Sample037-062)
EXCLUDED_SAMPLE_NUMS = list(range(6, 11)) + list(range(16, 63))
OOD_TEST_SAMPLES = {
    10: "9",
    36: "Z",
    46: "j",
}

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ==========================================
# FUNGSI BANTUAN CITRA & WARNA
# ==========================================
def find_class_folder(root_dir: Path, candidates: list[str]) -> Path | None:
    """Mencari folder kelas secara rekursif."""
    for candidate in candidates:
        for dirpath, dirnames, _ in os.walk(root_dir):
            if candidate in dirnames:
                return Path(dirpath) / candidate
    return None


def list_images(folder: Path) -> list[Path]:
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
    )


def luminance(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def random_contrasting_colors() -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    while True:
        fg = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        bg = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        if abs(luminance(fg) - luminance(bg)) >= 95:
            return fg, bg


def extract_foreground_mask(img: Image.Image) -> np.ndarray:
    gray = np.array(img.convert("L").resize(TARGET_SIZE, Image.Resampling.LANCZOS), dtype=np.float32)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_median = np.median(border)
    if bg_median > 127:
        mask = (255.0 - gray) / 255.0
    else:
        mask = gray / 255.0
    return np.clip(mask, 0.0, 1.0)


def apply_variation(img: Image.Image, mode: str) -> Image.Image:
    mask = extract_foreground_mask(img)

    if mode == "original":
        return img.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)

    fg, bg = random_contrasting_colors()

    if mode == "transparent":
        while luminance(fg) > 200:
            fg = (random.randint(0, 200), random.randint(0, 200), random.randint(0, 200))
        rgba = np.zeros((TARGET_SIZE[1], TARGET_SIZE[0], 4), dtype=np.uint8)
        rgba[..., 0] = fg[0]
        rgba[..., 1] = fg[1]
        rgba[..., 2] = fg[2]
        rgba[..., 3] = (mask * 255.0).astype(np.uint8)
        return Image.fromarray(rgba)

    fg_arr = np.array(fg, dtype=np.float32).reshape(1, 1, 3)
    bg_arr = np.array(bg, dtype=np.float32).reshape(1, 1, 3)
    mask_3d = mask[..., np.newaxis]
    blended = (fg_arr * mask_3d + bg_arr * (1.0 - mask_3d)).astype(np.uint8)
    out = Image.fromarray(blended)

    if mode == "rotated":
        angle = random.choice([-1, 1]) * random.uniform(6.0, 12.0)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=bg)

    return out


def make_noisy_bg_char(img: Image.Image) -> Image.Image:
    mask = extract_foreground_mask(img)
    bg_img = Image.new("RGB", TARGET_SIZE, (235, 235, 235))
    draw = ImageDraw.Draw(bg_img)

    for _ in range(18):
        c = (random.randint(150, 230), random.randint(150, 230), random.randint(150, 230))
        x1, y1 = random.randint(0, 128), random.randint(0, 128)
        x2, y2 = random.randint(0, 128), random.randint(0, 128)
        draw.line((x1, y1, x2, y2), fill=c, width=2)

    fg = (random.randint(10, 60), random.randint(10, 60), random.randint(10, 60))
    bg_arr = np.array(bg_img, dtype=np.float32)
    fg_arr = np.array(fg, dtype=np.float32).reshape(1, 1, 3)
    mask_3d = mask[..., np.newaxis]
    blended = (fg_arr * mask_3d + bg_arr * (1.0 - mask_3d)).astype(np.uint8)
    out = Image.fromarray(blended)
    return out.rotate(random.uniform(-22, 22), resample=Image.Resampling.BICUBIC, fillcolor=(220, 220, 220))


def split_items(items: list) -> tuple[list, list, list]:
    n = len(items)
    n_train = int(round(n * SPLIT_RATIO[0]))
    n_val = int(round(n * SPLIT_RATIO[1]))
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


# ==========================================
# PROSES UTAMA
# ==========================================
def build_dataset():
    if OUT_DATASET_DIR.exists():
        shutil.rmtree(OUT_DATASET_DIR)
    if OUT_SCENARIO_DIR.exists():
        shutil.rmtree(OUT_SCENARIO_DIR)

    summary_rows = []
    scenario_char_pool = []

    # 1. PROSES 10 KELAS KARAKTER UTAMA (0-4 dan A-E)
    print("Memproses 10 kelas karakter utama (0-4 dan A-E)...")
    for label, candidates in CHARS74K_MAP.items():
        folder = find_class_folder(RAW_CHARS_DIR, candidates)
        if folder is None:
            raise FileNotFoundError(
                f"Folder untuk kelas '{label}' ({candidates}) tidak ditemukan di {RAW_CHARS_DIR}"
            )

        all_files = list_images(folder)
        chosen = random.sample(all_files, SAMPLES_PER_CLASS)
        remaining = [f for f in all_files if f not in chosen]
        if remaining:
            scenario_char_pool.append((label, random.choice(remaining)))

        n_orig = int(SAMPLES_PER_CLASS * 0.40)
        n_color = int(SAMPLES_PER_CLASS * 0.40)
        n_trans = int(SAMPLES_PER_CLASS * 0.10)
        n_rot = SAMPLES_PER_CLASS - (n_orig + n_color + n_trans)

        modes = (
            ["original"] * n_orig
            + ["color"] * n_color
            + ["transparent"] * n_trans
            + ["rotated"] * n_rot
        )
        random.shuffle(modes)

        paired = list(zip(chosen, modes))
        random.shuffle(paired)
        train_set, val_set, test_set = split_items(paired)

        for split_name, subset in [("train", train_set), ("val", val_set), ("test", test_set)]:
            dst_dir = OUT_DATASET_DIR / split_name / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            for idx, (img_path, mode) in enumerate(subset, start=1):
                with Image.open(img_path) as im:
                    processed = apply_variation(im, mode)
                    out_name = f"{label}_{split_name}_{idx:03d}_{mode}.png"
                    processed.save(dst_dir / out_name, format="PNG")

        summary_rows.append((label, len(train_set), len(val_set), len(test_set), SAMPLES_PER_CLASS))
        print(f"  [OK] Kelas '{label}': train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")

    # 2. PROSES KELAS 'Lainnya' (NATURAL IMAGES + KARAKTER DI LUAR RUANG LINGKUP)
    print("\nMemproses kelas 'Lainnya' (Natural Images + Karakter Luar Ruang Lingkup 5-9, F-Z, a-z)...")
    subfolders = [
        p for p in RAW_NATURAL_DIR.rglob("*")
        if p.is_dir() and len(list_images(p)) >= 10
    ]
    if not subfolders:
        raise FileNotFoundError(f"Tidak ditemukan subfolder gambar yang valid di {RAW_NATURAL_DIR}.")

    per_cat = math.ceil(SAMPLES_PER_CLASS / len(subfolders))
    lainnya_nat_files = []
    stego_cover_candidates = []

    for sub in sorted(subfolders):
        imgs = list_images(sub)
        random.shuffle(imgs)
        lainnya_nat_files.extend(imgs[:per_cat])
        if len(imgs) > per_cat:
            stego_cover_candidates.append((sub.name, imgs[per_cat]))

    random.shuffle(lainnya_nat_files)
    lainnya_nat_files = lainnya_nat_files[:SAMPLES_PER_CLASS]
    train_nat, val_nat, test_nat = split_items(lainnya_nat_files)

    # Kumpulkan karakter di luar ruang lingkup (3 sampel per karakter: 2 train, 1 val/test bergantian)
    train_ood, val_ood, test_ood = [], [], []
    ood_scenario_files = []
    mode_choices = ["original", "original", "color", "color", "transparent", "rotated"]

    for idx_ex, num in enumerate(EXCLUDED_SAMPLE_NUMS):
        folder = find_class_folder(RAW_CHARS_DIR, [f"Sample{num:03d}"])
        if folder is None:
            continue
        imgs = list_images(folder)
        if len(imgs) < 4:
            continue
        picked = random.sample(imgs, 4)
        train_ood.append((picked[0], random.choice(mode_choices)))
        train_ood.append((picked[1], random.choice(mode_choices)))
        if idx_ex % 2 == 0:
            val_ood.append((picked[2], random.choice(mode_choices)))
        else:
            test_ood.append((picked[2], random.choice(mode_choices)))

        if num in OOD_TEST_SAMPLES:
            ood_scenario_files.append((OOD_TEST_SAMPLES[num], picked[3]))

    # Simpan semua sampel 'Lainnya'
    for split_name, nat_subset, ood_subset in [
        ("train", train_nat, train_ood),
        ("val", val_nat, val_ood),
        ("test", test_nat, test_ood),
    ]:
        dst_dir = OUT_DATASET_DIR / split_name / "Lainnya"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for idx, img_path in enumerate(nat_subset, start=1):
            with Image.open(img_path) as im:
                processed = im.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)
                processed.save(dst_dir / f"Lainnya_{split_name}_nat_{idx:03d}.png", format="PNG")
        for idx, (img_path, mode) in enumerate(ood_subset, start=1):
            with Image.open(img_path) as im:
                processed = apply_variation(im, mode)
                processed.save(dst_dir / f"Lainnya_{split_name}_ood_{idx:03d}_{mode}.png", format="PNG")

    total_train_l = len(train_nat) + len(train_ood)
    total_val_l = len(val_nat) + len(val_ood)
    total_test_l = len(test_nat) + len(test_ood)
    total_l = total_train_l + total_val_l + total_test_l
    summary_rows.append(("Lainnya", total_train_l, total_val_l, total_test_l, total_l))
    print(
        f"  [OK] Kelas 'Lainnya': train={total_train_l}, val={total_val_l}, test={total_test_l} "
        f"(Natural={len(lainnya_nat_files)} + Luar Kelas={len(train_ood)+len(val_ood)+len(test_ood)})"
    )

    # 3. BUAT DATASET UJI SKENARIO
    print("\nMembuat folder dataset_uji_skenario/...")
    ext_dir = OUT_SCENARIO_DIR / "citra_ekstrem"
    stego_dir = OUT_SCENARIO_DIR / "stego_cover"
    ext_dir.mkdir(parents=True, exist_ok=True)
    stego_dir.mkdir(parents=True, exist_ok=True)

    for label, img_path in scenario_char_pool[:5]:
        with Image.open(img_path) as im:
            make_noisy_bg_char(im).save(ext_dir / f"uji_latar_ramai_{label}.png", format="PNG")

    for label, img_path in scenario_char_pool[5:8]:
        with Image.open(img_path) as im:
            apply_variation(im, "transparent").save(ext_dir / f"uji_transparan_{label}.png", format="PNG")

    for char_name, img_path in ood_scenario_files:
        with Image.open(img_path) as im:
            im.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS).save(
                ext_dir / f"uji_luar_kelas_{char_name}.png", format="PNG"
            )

    for idx, (cat_name, img_path) in enumerate(stego_cover_candidates[:5], start=1):
        with Image.open(img_path) as im:
            im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS).save(
                stego_dir / f"cover_{idx:02d}_{cat_name}.png", format="PNG"
            )

    teks_uji = [
        {"input": "A", "kategori_harapan": "Huruf", "catatan": "Huruf kapital valid"},
        {"input": "e", "kategori_harapan": "Huruf", "catatan": "Huruf kecil valid"},
        {"input": "0", "kategori_harapan": "Angka", "catatan": "Edge case: angka nol (0 vs O)"},
        {"input": "O", "kategori_harapan": "Huruf", "catatan": "Edge case: huruf O kapital (O vs 0)"},
        {"input": "1", "kategori_harapan": "Angka", "catatan": "Edge case: angka satu (1 vs l)"},
        {"input": "l", "kategori_harapan": "Huruf", "catatan": "Edge case: huruf L kecil (l vs 1)"},
        {"input": "4", "kategori_harapan": "Angka", "catatan": "Angka valid"},
        {"input": "  B  ", "kategori_harapan": "Huruf", "catatan": "Uji penanganan whitespace"},
        {"input": "  3\n", "kategori_harapan": "Angka", "catatan": "Uji penanganan spasi dan newline"},
        {"input": "@", "kategori_harapan": "Simbol/Lainnya", "catatan": "Karakter simbol non-alfanumerik"},
        {"input": "#", "kategori_harapan": "Simbol/Lainnya", "catatan": "Karakter simbol"},
        {"input": "", "kategori_harapan": "Invalid/Kosong", "catatan": "Edge case: string kosong"},
        {"input": "   ", "kategori_harapan": "Invalid/Kosong", "catatan": "Edge case: hanya spasi"},
        {"input": "A1", "kategori_harapan": "Campuran (>1 karakter)", "catatan": "Uji validasi panjang > 1 karakter"},
        {"input": "Halo123!", "kategori_harapan": "Campuran/Teks", "catatan": "Uji ekstraksi huruf, angka, dan simbol"},
    ]
    with open(OUT_SCENARIO_DIR / "teks_uji.json", "w", encoding="utf-8") as f:
        json.dump(teks_uji, f, indent=2, ensure_ascii=False)

    csv_path = OUT_DATASET_DIR / "dataset_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("Kelas,Train,Validation,Test,Total\n")
        for row in summary_rows:
            f.write(f"{row[0]},{row[1]},{row[2]},{row[3]},{row[4]}\n")

    print(f"\nSELESAI! Dataset final tersimpan di: {OUT_DATASET_DIR}")
    print(f"Ringkasan tabel laporan tersimpan di: {csv_path}")


if __name__ == "__main__":
    build_dataset()