import io
import math

import numpy as np
from PIL import Image

from src.preprocessing import handle_transparency

MAGIC_HEADER = b"STG1|"
DELIMITER = b"|END#"


def get_capacity_info(img: Image.Image) -> dict:
    """Menghitung kapasitas maksimal penyisipan LSB 1-bit pada 3 kanal RGB."""
    rgb = handle_transparency(img)
    w, h = rgb.size
    total_bits = w * h * 3
    overhead_bytes = len(MAGIC_HEADER) + len(DELIMITER)
    max_chars = max(0, (total_bits // 8) - overhead_bytes)
    return {
        "width": w,
        "height": h,
        "total_bits": total_bits,
        "max_bytes_payload": total_bits // 8,
        "max_chars": max_chars,
    }


def compute_image_metrics(orig_img: Image.Image, stego_img: Image.Image) -> dict:
    """Menghitung selisih piksel maksimum, jumlah piksel berubah, MSE, dan PSNR (dB)."""
    orig_arr = np.array(handle_transparency(orig_img), dtype=np.float64)
    stego_arr = np.array(handle_transparency(stego_img), dtype=np.float64)

    if orig_arr.shape != stego_arr.shape:
        raise ValueError("Dimensi citra asli dan citra stego tidak sama.")

    diff = np.abs(orig_arr - stego_arr)
    max_pixel_diff = int(diff.max())
    changed_channels = int(np.count_nonzero(diff))
    mse = float(np.mean((orig_arr - stego_arr) ** 2))
    psnr = float("inf") if mse == 0 else float(10.0 * math.log10((255.0 ** 2) / mse))

    return {
        "max_pixel_diff": max_pixel_diff,
        "changed_channels": changed_channels,
        "total_channels": int(orig_arr.size),
        "mse": mse,
        "psnr_db": psnr,
    }


def embed_message_lsb(cover_img: Image.Image, message: str) -> tuple[Image.Image, dict]:
    """Menyisipkan pesan teks (UTF-8 8-bit) + header & delimiter ke bit LSB citra RGB."""
    if not message:
        raise ValueError("Pesan yang akan disisipkan tidak boleh kosong.")

    rgb_img = handle_transparency(cover_img)
    arr = np.array(rgb_img, dtype=np.uint8)
    flat = arr.flatten()

    payload_bytes = MAGIC_HEADER + message.encode("utf-8") + DELIMITER
    bits = np.unpackbits(np.frombuffer(payload_bytes, dtype=np.uint8))

    if len(bits) > flat.size:
        cap = get_capacity_info(rgb_img)["max_chars"]
        raise ValueError(
            f"Pesan terlalu panjang ({len(message.encode('utf-8'))} byte). "
            f"Kapasitas maksimal citra ini hanya {cap} karakter."
        )

    stego_flat = flat.copy()
    stego_flat[: len(bits)] = (stego_flat[: len(bits)] & 0xFE) | bits
    stego_arr = stego_flat.reshape(arr.shape)
    stego_img = Image.fromarray(stego_arr)

    metrics = compute_image_metrics(rgb_img, stego_img)
    cap_info = get_capacity_info(rgb_img)
    metrics.update({
        "used_bits": int(len(bits)),
        "max_bits": cap_info["total_bits"],
        "max_chars": cap_info["max_chars"],
        "payload_chars": len(message),
    })
    return stego_img, metrics


def extract_message_lsb(img: Image.Image) -> dict:
    """
    Mendeteksi keberadaan pesan steganografi LSB dan mengekstraknya kembali.
    Mengembalikan status deteksi agar bisa membedakan citra stego vs citra polos/rusak.
    """
    rgb_img = handle_transparency(img)
    flat = np.array(rgb_img, dtype=np.uint8).flatten()
    lsb_bits = flat & 1
    raw_bytes = np.packbits(lsb_bits).tobytes()

    if not raw_bytes.startswith(MAGIC_HEADER):
        return {
            "has_message": False,
            "message": None,
            "status": "Tidak ditemukan header steganografi (citra polos atau bit pesan telah rusak).",
        }

    end_idx = raw_bytes.find(DELIMITER, len(MAGIC_HEADER))
    if end_idx == -1:
        return {
            "has_message": False,
            "message": None,
            "status": "Header ditemukan, tetapi delimiter akhir rusak/terpotong.",
        }

    msg_bytes = raw_bytes[len(MAGIC_HEADER) : end_idx]
    try:
        decoded = msg_bytes.decode("utf-8")
        return {
            "has_message": True,
            "message": decoded,
            "status": "Pesan steganografi berhasil dideteksi dan diekstrak utuh.",
        }
    except UnicodeDecodeError:
        return {
            "has_message": False,
            "message": None,
            "status": "Struktur bit rusak sehingga gagal didekode sebagai teks UTF-8.",
        }


def simulate_jpeg_attack(stego_img: Image.Image, quality: int = 90) -> tuple[Image.Image, dict]:
    """Simulasi penyimpanan ulang citra stego ke format lossy .jpg."""
    buf = io.BytesIO()
    handle_transparency(stego_img).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    jpg_img = Image.open(buf).convert("RGB")
    result = extract_message_lsb(jpg_img)
    return jpg_img, result


def simulate_crop_attack(stego_img: Image.Image, crop_percent: float = 0.10) -> tuple[Image.Image, dict]:
    """Simulasi pemotongan (cropping) tepi citra stego."""
    rgb = handle_transparency(stego_img)
    w, h = rgb.size
    dx = max(1, int(w * crop_percent))
    dy = max(1, int(h * crop_percent))
    cropped = rgb.crop((dx, dy, w - dx, h - dy))
    result = extract_message_lsb(cropped)
    return cropped, result