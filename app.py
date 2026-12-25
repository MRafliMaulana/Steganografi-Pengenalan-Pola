import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.model_cnn import CLASSES, CharPatternCNN
from src.preprocessing import handle_transparency, preprocess_image
from src.steganography import (
    embed_message_lsb,
    extract_message_lsb,
    get_capacity_info,
    simulate_crop_attack,
    simulate_jpeg_attack,
)
from src.text_pattern import analyze_text_input

# ==========================================
# KONFIGURASI HALAMAN & PATH
# ==========================================
st.set_page_config(
    page_title="Sistem Pengenalan Pola & Steganografi",
    page_icon="🔍",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cnn_char_model.pth"
TEST_DIR = BASE_DIR / "dataset_final" / "test"
SCENARIO_DIR = BASE_DIR / "dataset_uji_skenario"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# FUNGSI BANTUAN & LOAD MODEL
# ==========================================
@st.cache_resource
def load_cnn_model():
    model = CharPatternCNN(num_classes=len(CLASSES)).to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def predict_character(img: Image.Image, conf_threshold: float = 70.0):
    model = load_cnn_model()
    steps = preprocess_image(img, return_steps=True)
    tensor = transforms.ToTensor()(steps["final_28x28"]).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_label = CLASSES[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0

    # Tolak prediksi karakter jika confidence di bawah threshold (anti-OOD)
    if pred_label != "Lainnya" and confidence < conf_threshold:
        pred_label = "Lainnya"
        group = f"Lainnya (Confidence < {conf_threshold:.0f}%)"
    elif pred_label in {"0", "1", "2", "3", "4"}:
        group = "Angka (0–4)"
    elif pred_label in {"A", "B", "C", "D", "E"}:
        group = "Huruf (A–E)"
    else:
        group = "Lainnya (Di Luar 0–4 / A–E)"

    prob_df = pd.DataFrame({
        "Kelas": CLASSES,
        "Probabilitas (%)": np.round(probs * 100.0, 2),
    }).set_index("Kelas")

    return pred_label, group, confidence, steps, prob_df


def load_image_from_url(url: str) -> Image.Image:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return Image.open(io.BytesIO(resp.read()))


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def image_input_selector(key_prefix: str, sample_folders: list[tuple[str, Path]]) -> Image.Image | None:
    source = st.radio(
        "Sumber Citra:",
        ["Upload File Lokal", "Pilih Sampel Dataset", "URL Gambar"],
        horizontal=True,
        key=f"{key_prefix}_src",
    )

    if source == "Upload File Lokal":
        uploaded = st.file_uploader(
            "Unggah gambar (.png, .bmp, .jpg)",
            type=["png", "bmp", "jpg", "jpeg"],
            key=f"{key_prefix}_upload",
        )
        if uploaded is not None:
            return Image.open(uploaded)
        return None

    if source == "Pilih Sampel Dataset":
        options = {}
        for prefix_label, folder in sample_folders:
            if folder.exists():
                for p in sorted(folder.rglob("*.png"))[:50]:
                    rel = p.relative_to(folder)
                    options[f"[{prefix_label}] {rel}"] = p
        if not options:
            st.warning("Folder sampel tidak ditemukan.")
            return None
        chosen_key = st.selectbox("Pilih file sampel:", list(options.keys()), key=f"{key_prefix}_sample")
        return Image.open(options[chosen_key])

    url = st.text_input("Masukkan URL langsung ke file gambar:", key=f"{key_prefix}_url")
    if url:
        try:
            return load_image_from_url(url)
        except Exception as exc:
            st.error(f"Gagal memuat gambar dari URL: {exc}")
    return None


# ==========================================
# HEADER & SIDEBAR
# ==========================================
st.title("Sistem Pengenalan Pola Karakter & Steganografi Citra")
st.caption("Kelas Model: Angka (0–4), Huruf (A–E), dan Lainnya | Metode: CNN 28×28, ASCII/Regex, & Steganografi LSB")

with st.sidebar:
    st.header("Navigasi Modul")
    menu = st.radio(
        "Pilih Fitur Demo:",
        [
            "1. Pengenalan Citra (CNN) & Deteksi Stego",
            "2. Pengenalan Pola Teks (ASCII/Regex)",
            "3. Steganografi LSB (Sisip, Ekstrak & Serangan)",
            "4. Uji Terintegrasi (Karakter + Stego → CNN)",
        ],
    )
    st.divider()
    st.markdown(
        f"**Status Sistem**\n"
        f"- Device: `{DEVICE}`\n"
        f"- Jumlah Kelas: `{len(CLASSES)}`"
    )


# ==========================================
# MODUL 1: PENGENALAN CITRA (CNN) + DETEKSI PESAN STEGO
# ==========================================
if menu.startswith("1."):
    st.subheader("Modul 1: Pengenalan Pola Huruf/Angka (Citra) & Deteksi Sisipan Pesan")
    img = image_input_selector(
        "m1",
        [
            ("Uji Ekstrem", SCENARIO_DIR / "citra_ekstrem"),
            ("Test Set", TEST_DIR),
            ("Cover Stego", SCENARIO_DIR / "stego_cover"),
        ],
    )

    if img is not None:
        pred_label, group, conf, steps, prob_df = predict_character(img)
        stego_check = extract_message_lsb(img)

        col_pred, col_stego = st.columns(2)
        with col_pred:
            st.metric("Prediksi Model CNN", f"{pred_label} ({group})", f"Confidence: {conf:.2f}%")
        with col_stego:
            if stego_check["has_message"]:
                st.success(f"**Terdeteksi Pesan Steganografi LSB:** `{stego_check['message']}`")
            else:
                st.info("**Deteksi Steganografi:** Citra polos (tidak ditemukan sisipan pesan LSB).")

        st.markdown("#### Tahapan Preprocessing Citra")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.image(img, caption=f"Asli ({img.mode}, {img.size[0]}×{img.size[1]})")
        c2.image(steps["rgb_no_alpha"], caption="1. Tangani Transparan")
        c3.image(steps["grayscale"], caption="2. Grayscale")
        c4.image(steps["threshold"], caption="3. Threshold Otsu")
        c5.image(steps["final_28x28"], caption="4. Resize & Center 28×28")

        st.markdown("#### Distribusi Probabilitas 11 Kelas")
        st.bar_chart(prob_df)


# ==========================================
# MODUL 2: PENGENALAN POLA TEKS
# ==========================================
elif menu.startswith("2."):
    st.subheader("Modul 2: Pengenalan Pola Huruf/Angka pada Teks (ASCII & Regex)")

    st.markdown("**Quick Test Edge Cases:**")
    btn_cols = st.columns(7)
    presets = [
        ("0 (Nol)", "0"), ("O (Huruf)", "O"), ("1 (Satu)", "1"),
        ("l (L kecil)", "l"), ("Spasi ' B '", "  B  "), ("Kosong", ""), ("Campuran", "Halo123!"),
    ]
    if "text_input_val" not in st.session_state:
        st.session_state["text_input_val"] = "A"

    for col, (label_btn, val) in zip(btn_cols, presets):
        if col.button(label_btn):
            st.session_state["text_input_val"] = val

    raw_text = st.text_input(
        "Masukkan karakter atau teks (spasi di awal/akhir akan ikut diuji):",
        value=st.session_state["text_input_val"],
    )
    res = analyze_text_input(raw_text)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kategori Pola", res["kategori"])
    m2.metric("Tepat 1 Karakter?", "Ya" if res["is_single_char"] else "Tidak")
    m3.metric("Kode ASCII", str(res["ascii_code"]))
    m4.metric("Masuk Ruang Lingkup (0-4 / A-E)?", "Ya" if res["dalam_ruang_lingkup"] else "Di Luar")

    st.info(f"**Catatan Analisis:** {res['catatan']}")
    with st.expander("Detail Preprocessing & Ekstraksi Regex", expanded=True):
        st.json(res)

    st.divider()
    st.markdown("#### Evaluasi Batch dari `teks_uji.json`")
    teks_json_path = SCENARIO_DIR / "teks_uji.json"
    if teks_json_path.exists():
        with open(teks_json_path, "r", encoding="utf-8") as f:
            cases = json.load(f)
        rows = []
        for item in cases:
            r = analyze_text_input(item["input"])
            rows.append({
                "Input Asli": repr(item["input"]),
                "Setelah Strip": repr(r["cleaned_input"]),
                "Kategori Harapan": item["kategori_harapan"],
                "Hasil Sistem": r["kategori"],
                "ASCII": str(r["ascii_code"]),
                "Catatan": item["catatan"],
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)


# ==========================================
# MODUL 3: STEGANOGRAFI LSB
# ==========================================
elif menu.startswith("3."):
    st.subheader("Modul 3: Steganografi Citra LSB (Penyisipan, Ekstraksi & Uji Ketahanan)")
    tab_embed, tab_extract = st.tabs(["Sisipkan Pesan (Encode)", "Ekstrak Pesan & Uji Serangan (Decode)"])

    with tab_embed:
        cover_img = image_input_selector(
            "m3_embed",
            [
                ("Cover Stego", SCENARIO_DIR / "stego_cover"),
                ("Test Set", TEST_DIR),
            ],
        )

        if cover_img is not None:
            cap = get_capacity_info(cover_img)
            st.caption(
                f"Resolusi: `{cap['width']}×{cap['height']}` | "
                f"Kapasitas Maksimal: **{cap['max_chars']:,} karakter** ({cap['total_bits']:,} bit)"
            )
            secret_msg = st.text_area(
                "Tulis pesan rahasia yang akan disisipkan:",
                value="Pengenalan Pola 2026: Pesan rahasia aman di bit LSB!",
                max_chars=cap["max_chars"],
            )

            if st.button("Sisipkan Pesan ke Citra (LSB)", type="primary"):
                try:
                    stego_img, metrics = embed_message_lsb(cover_img, secret_msg)
                    st.session_state["last_cover_img"] = handle_transparency(cover_img)
                    st.session_state["last_stego_img"] = stego_img
                    st.session_state["last_metrics"] = metrics
                    st.session_state["last_secret_msg"] = secret_msg
                except Exception as exc:
                    st.error(str(exc))

        # Tampilkan hasil terakhir secara persisten agar tidak hilang saat tombol Download diklik
        if "last_stego_img" in st.session_state:
            stego_img = st.session_state["last_stego_img"]
            cover_clean = st.session_state["last_cover_img"]
            metrics = st.session_state["last_metrics"]

            st.success(f"Pesan berhasil disisipkan: `{st.session_state['last_secret_msg']}`")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Bit Terpakai", f"{metrics['used_bits']} / {metrics['max_bits']}")
            k2.metric("Selisih Piksel Maks", f"±{metrics['max_pixel_diff']}")
            k3.metric("MSE", f"{metrics['mse']:.6f}")
            k4.metric("PSNR", f"{metrics['psnr_db']:.2f} dB")

            orig_arr = np.array(cover_clean, dtype=np.int16)
            stego_arr = np.array(stego_img, dtype=np.int16)
            diff_map = np.clip(np.abs(orig_arr - stego_arr) * 255, 0, 255).astype(np.uint8)

            v1, v2, v3 = st.columns(3)
            v1.image(cover_clean, caption="Citra Asli (Cover)")
            v2.image(stego_img, caption="Citra Stego (Berisi Pesan)")
            v3.image(diff_map, caption="Peta Selisih Piksel (diperbesar 255×)")

            st.download_button(
                "Unduh Citra Stego (.PNG Lossless)",
                data=pil_to_png_bytes(stego_img),
                file_name="citra_stego.png",
                mime="image/png",
            )

    with tab_extract:
        decode_mode = st.radio(
            "Sumber Citra untuk Diekstrak:",
            ["Upload File Citra (.png / .bmp / .jpg)", "Gunakan Hasil Encode Terakhir"],
            horizontal=True,
        )

        target_img = None
        if decode_mode == "Gunakan Hasil Encode Terakhir":
            if "last_stego_img" in st.session_state:
                target_img = st.session_state["last_stego_img"]
            else:
                st.info("Belum ada hasil encode pada sesi ini. Silakan sisipkan pesan dulu di tab sebelah atau pilih mode Upload File.")
        else:
            up_stego = st.file_uploader(
                "Unggah citra stego untuk diekstrak pesannya:",
                type=["png", "bmp", "jpg", "jpeg"],
                key="m3_decode_up",
            )
            if up_stego is not None:
                target_img = Image.open(up_stego)

        if target_img is not None:
            ext = extract_message_lsb(target_img)
            c_img, c_res = st.columns([1, 2])
            c_img.image(target_img, caption=f"Citra Uji ({target_img.size[0]}×{target_img.size[1]})")
            with c_res:
                if ext["has_message"]:
                    st.success("Pesan steganografi berhasil diekstrak utuh!")
                    st.code(ext["message"], language="text")
                else:
                    st.warning(ext["status"])

            st.divider()
            st.markdown("#### Simulasi Serangan (Uji Kerusakan Pesan untuk Demo)")
            col_jpg, col_crop = st.columns(2)

            with col_jpg:
                jpg_q = st.slider("Kualitas Kompresi JPEG (%)", 50, 100, 90)
                if st.button("Simulasikan Simpan Ulang ke .JPG"):
                    jpg_img, jpg_res = simulate_jpeg_attack(target_img, quality=jpg_q)
                    st.image(jpg_img, caption=f"Setelah Kompresi JPEG (Q={jpg_q})")
                    if jpg_res["has_message"]:
                        st.success(f"Terekstrak: {jpg_res['message']}")
                    else:
                        st.error(f"Pesan Rusak! {jpg_res['status']}")

            with col_crop:
                crop_pct = st.slider("Persentase Pemotongan Tepi (%)", 5, 30, 10)
                if st.button("Simulasikan Pemotongan (Cropping)"):
                    crop_img, crop_res = simulate_crop_attack(target_img, crop_percent=crop_pct / 100.0)
                    st.image(crop_img, caption=f"Setelah Cropping {crop_pct}% per sisi")
                    if crop_res["has_message"]:
                        st.success(f"Terekstrak: {crop_res['message']}")
                    else:
                        st.error(f"Pesan Rusak! {crop_res['status']}")


# ==========================================
# MODUL 4: UJI TERINTEGRASI (KARAKTER + STEGO -> CNN)
# ==========================================
else:
    st.subheader("Modul 4: Pengujian Terintegrasi (Citra Karakter + Pesan Stego → Prediksi CNN)")
    st.write(
        "Modul ini otomatis mendeteksi pesan jika citra yang diunggah sudah ber-steganografi, "
        "dan dapat menyisipkan pesan baru lalu membuktikan model CNN tetap akurat mengenalinya."
    )

    char_img = image_input_selector(
        "m4_int",
        [
            ("Test Set", TEST_DIR),
            ("Uji Ekstrem", SCENARIO_DIR / "citra_ekstrem"),
        ],
    )

    if char_img is not None:
        # Deteksi langsung pesan & prediksi CNN sebelum menimpa apa pun
        existing_ext = extract_message_lsb(char_img)
        pred_o, grp_o, conf_o, _, _ = predict_character(char_img)

        if existing_ext["has_message"]:
            st.success(
                f"**Citra ini SUDAH berisi pesan steganografi LSB:** `{existing_ext['message']}` "
                f"| **Prediksi CNN:** `{pred_o}` ({grp_o}, {conf_o:.2f}%)"
            )
            st.caption("Jika Anda menekan tombol di bawah, pesan lama akan ditimpa dengan pesan baru di kotak input.")

        pesan_int = st.text_input(
            "Sisipkan pesan baru ke citra karakter ini:",
            value="Rahasia Tugas Pengenalan Pola!",
        )

        if st.button("Sisipkan Pesan Baru & Uji CNN", type="primary"):
            stego_char, metrics = embed_message_lsb(char_img, pesan_int)
            pred_s, grp_s, conf_s, _, _ = predict_character(stego_char)
            ext_s = extract_message_lsb(stego_char)

            c1, c2 = st.columns(2)
            with c1:
                st.image(handle_transparency(char_img), caption="Citra Asli (Sebelum Penyisipan Baru)", width=240)
                st.metric("Prediksi Citra Asli", f"{pred_o} ({grp_o})", f"Confidence: {conf_o:.2f}%")
            with c2:
                st.image(stego_char, caption=f"Citra Stego Baru (PSNR: {metrics['psnr_db']:.2f} dB)", width=240)
                st.metric("Prediksi Citra Stego", f"{pred_s} ({grp_s})", f"Confidence: {conf_s:.2f}%")

            if ext_s["has_message"] and ext_s["message"] == pesan_int:
                st.success(f"Ekstraksi Pesan Stego Utuh 100%: `{ext_s['message']}`")
            else:
                st.error(f"Ekstraksi gagal: {ext_s['status']}")

            st.download_button(
                "Unduh Citra Karakter Ber-Stego (.PNG)",
                data=pil_to_png_bytes(stego_char),
                file_name=f"stego_karakter_{pred_s}.png",
                mime="image/png",
            )