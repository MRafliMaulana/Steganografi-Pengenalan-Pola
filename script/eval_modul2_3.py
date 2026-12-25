import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.model_cnn import CLASSES, CharPatternCNN
from src.preprocessing import handle_transparency, preprocess_image
from src.steganography import (
    embed_message_lsb,
    extract_message_lsb,
    simulate_crop_attack,
    simulate_jpeg_attack,
)
from src.text_pattern import analyze_text_input

SCENARIO_DIR = BASE_DIR / "dataset_uji_skenario"
TEST_DIR = BASE_DIR / "dataset_final" / "test"
MODEL_PATH = BASE_DIR / "models" / "cnn_char_model.pth"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def run_text_evaluation():
    print("=" * 60)
    print("1. PENGUJIAN MODUL POLA TEKS (EDGE CASES)")
    print("=" * 60)
    with open(SCENARIO_DIR / "teks_uji.json", "r", encoding="utf-8") as f:
        cases = json.load(f)

    correct = 0
    rows = []
    for item in cases:
        res = analyze_text_input(item["input"])
        expected = item["kategori_harapan"]
        pred = res["kategori"]
        # Cocokkan kategori utama (termasuk variasi 'Campuran/Teks')
        is_match = (pred == expected) or (
            "Campuran" in expected and "Campuran" in pred
        )
        if is_match:
            correct += 1
        status = "BENAR" if is_match else "SALAH"
        rows.append([
            item["input"], res["cleaned_input"], expected, pred,
            res["ascii_code"], status, item["catatan"]
        ])
        print(
            f"  Input: {repr(item['input']):12s} | Harapan: {expected:22s} | "
            f"Hasil: {pred:22s} | [{status}]"
        )

    acc = (correct / len(cases)) * 100
    print(f"\nAkurasi Pengujian Pola Teks: {correct}/{len(cases)} ({acc:.2f}%)")

    csv_out = OUTPUT_DIR / "hasil_uji_teks.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Input Asli", "Setelah Strip", "Harapan", "Hasil Sistem", "ASCII", "Status", "Catatan"])
        writer.writerows(rows)
    print(f"Tabel tersimpan di: {csv_out}\n")


def run_stego_evaluation():
    print("=" * 60)
    print("2. PENGUJIAN MODUL STEGANOGRAFI LSB & SERANGAN")
    print("=" * 60)
    cover_files = sorted((SCENARIO_DIR / "stego_cover").glob("*.png"))
    cover_path = cover_files[0]
    cover_img = Image.open(cover_path)

    secret_msg = "Pengenalan Pola 2026: Pesan rahasia aman di bit LSB!"
    stego_img, metrics = embed_message_lsb(cover_img, secret_msg)
    stego_out_path = OUTPUT_DIR / "contoh_stego_output.png"
    stego_img.save(stego_out_path, format="PNG")

    # Uji ekstraksi dari file PNG yang disimpan
    ext_ok = extract_message_lsb(Image.open(stego_out_path))
    ext_plain = extract_message_lsb(cover_img)

    print(f"  Citra Cover         : {cover_path.name} ({cover_img.size[0]}x{cover_img.size[1]})")
    print(f"  Kapasitas Maksimal  : {metrics['max_chars']} karakter ({metrics['max_bits']} bit)")
    print(f"  Bit Terpakai        : {metrics['used_bits']} bit ({metrics['payload_chars']} karakter)")
    print(f"  Selisih Piksel Maks : ±{metrics['max_pixel_diff']}")
    print(f"  MSE                 : {metrics['mse']:.6f}")
    print(f"  PSNR                : {metrics['psnr_db']:.2f} dB")
    print(f"  Ekstraksi PNG Stego : {ext_ok['has_message']} -> '{ext_ok['message']}'")
    print(f"  Deteksi Citra Polos : {ext_plain['has_message']} -> {ext_plain['status']}")

    # Simpan visualisasi Asli vs Stego vs Peta Selisih Piksel (diperbesar 255x agar terlihat)
    orig_arr = np.array(handle_transparency(cover_img), dtype=np.int16)
    stego_arr = np.array(handle_transparency(stego_img), dtype=np.int16)
    diff_map = np.clip(np.abs(orig_arr - stego_arr) * 255, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(cover_img)
    axes[0].set_title("Citra Asli (Cover PNG)")
    axes[1].imshow(stego_img)
    axes[1].set_title(f"Citra Stego\nPSNR: {metrics['psnr_db']:.2f} dB | MSE: {metrics['mse']:.5f}")
    axes[2].imshow(diff_map)
    axes[2].set_title(f"Peta Selisih Piksel (x255)\nMaks Selisih: ±{metrics['max_pixel_diff']}")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "perbandingan_stego.png", dpi=150)
    plt.close()

    # Uji Skenario Kerusakan: Kompresi JPEG & Cropping
    _, res_jpg95 = simulate_jpeg_attack(stego_img, quality=95)
    _, res_jpg75 = simulate_jpeg_attack(stego_img, quality=75)
    _, res_crop = simulate_crop_attack(stego_img, crop_percent=0.10)

    print("\n  --- Uji Ketahanan (Serangan) ---")
    print(f"  Simpan ulang .JPG (Q=95) : Berhasil={res_jpg95['has_message']} | {res_jpg95['status']}")
    print(f"  Simpan ulang .JPG (Q=75) : Berhasil={res_jpg75['has_message']} | {res_jpg75['status']}")
    print(f"  Cropping 10% tepi        : Berhasil={res_crop['has_message']} | {res_crop['status']}")

    # Eksperimen Bab 5: Pengaruh Panjang Pesan terhadap Nilai PSNR
    lengths = [10, 50, 150, 500, 1500, 5000, 10000, 20000]
    psnrs, mses = [], []
    print("\n  --- Pengaruh Panjang Pesan vs PSNR ---")
    for length in lengths:
        if length > metrics["max_chars"]:
            continue
        msg = "A" * length
        _, m = embed_message_lsb(cover_img, msg)
        psnrs.append(m["psnr_db"])
        mses.append(m["mse"])
        print(f"  Panjang {length:5d} kar -> MSE: {m['mse']:.6f} | PSNR: {m['psnr_db']:.2f} dB")

    plt.figure(figsize=(7, 4))
    plt.plot(lengths[: len(psnrs)], psnrs, marker="o", linewidth=2)
    plt.title("Pengaruh Panjang Pesan terhadap Nilai PSNR (Citra 256x256)")
    plt.xlabel("Panjang Pesan (Karakter)")
    plt.ylabel("PSNR (dB)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "psnr_vs_panjang_pesan.png", dpi=150)
    plt.close()
    print(f"Grafik steganografi tersimpan di: {OUTPUT_DIR}\n")


def run_integrated_stego_cnn_test():
    print("=" * 60)
    print("3. PENGUJIAN TERINTEGRASI (CITRA KARAKTER + PESAN STEGO -> CNN)")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model = CharPatternCNN(num_classes=len(CLASSES)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    to_tensor = transforms.ToTensor()

    sample_classes = ["0", "1", "3", "A", "B", "E", "Lainnya"]
    for cls in sample_classes:
        img_path = sorted((TEST_DIR / cls).glob("*.png"))[0]
        orig_img = Image.open(img_path)
        pesan = f"Kode rahasia kelas {cls}"
        stego_img, m = embed_message_lsb(orig_img, pesan)

        # Prediksi pada Citra Asli & Citra Stego
        with torch.no_grad():
            x_orig = to_tensor(preprocess_image(orig_img)).unsqueeze(0).to(device)
            x_stego = to_tensor(preprocess_image(stego_img)).unsqueeze(0).to(device)
            p_orig = torch.softmax(model(x_orig), dim=1)[0]
            p_stego = torch.softmax(model(x_stego), dim=1)[0]

        pred_o = CLASSES[torch.argmax(p_orig).item()]
        pred_s = CLASSES[torch.argmax(p_stego).item()]
        conf_s = p_stego.max().item() * 100
        ext = extract_message_lsb(stego_img)

        print(
            f"  Kelas '{cls:7s}' | Asli->{pred_o:7s} | Stego->{pred_s:7s} ({conf_s:5.1f}%) | "
            f"PSNR: {m['psnr_db']:.1f} dB | Pesan Utuh: {ext['message'] == pesan}"
        )


if __name__ == "__main__":
    run_text_evaluation()
    run_stego_evaluation()
    run_integrated_stego_cnn_test()