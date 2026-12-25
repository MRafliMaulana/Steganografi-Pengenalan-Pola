import re


CONFUSABLE_NOTES = {
    "0": "Angka nol (ASCII 48) — sering tertukar secara visual dengan huruf 'O' (ASCII 79).",
    "O": "Huruf O kapital (ASCII 79) — sering tertukar secara visual dengan angka '0' (ASCII 48).",
    "1": "Angka satu (ASCII 49) — sering tertukar secara visual dengan huruf 'l' (ASCII 108) atau 'I' (ASCII 73).",
    "l": "Huruf L kecil (ASCII 108) — sering tertukar secara visual dengan angka '1' (ASCII 49).",
    "I": "Huruf I kapital (ASCII 73) — sering tertukar secara visual dengan angka '1' atau 'l'.",
}

SCOPE_DIGITS = set("01234")
SCOPE_LETTERS = set("ABCDE")


def analyze_text_input(raw_text: str) -> dict:
    """
    Analisis pola karakter/teks berbasis preprocessing whitespace,
    validasi panjang 1 karakter, kode ASCII/Unicode, dan Regex.
    """
    cleaned = raw_text.strip()
    had_whitespace = raw_text != cleaned

    # 1. Edge case: string kosong atau hanya spasi/enter
    if len(cleaned) == 0:
        return {
            "raw_input": repr(raw_text),
            "cleaned_input": "",
            "had_whitespace": had_whitespace,
            "is_single_char": False,
            "kategori": "Invalid/Kosong",
            "ascii_code": None,
            "unicode_hex": None,
            "regex_match": "Kosong (^$)",
            "dalam_ruang_lingkup": False,
            "ekstraksi": {"huruf": [], "angka": [], "simbol": []},
            "catatan": "Input kosong atau hanya berisi whitespace (spasi/tab/newline).",
        }

    # 2. Kasus panjang > 1 karakter -> ekstrak pola huruf, angka, dan simbol
    if len(cleaned) > 1:
        huruf = re.findall(r"[A-Za-z]", cleaned)
        angka = re.findall(r"[0-9]", cleaned)
        simbol = re.findall(r"[^A-Za-z0-9\s]", cleaned)

        if huruf and not angka and not simbol:
            kategori = "Teks Huruf (>1 karakter)"
        elif angka and not huruf and not simbol:
            kategori = "Teks Angka (>1 karakter)"
        else:
            kategori = "Campuran (>1 karakter)"

        return {
            "raw_input": repr(raw_text),
            "cleaned_input": cleaned,
            "had_whitespace": had_whitespace,
            "is_single_char": False,
            "kategori": kategori,
            "ascii_code": [ord(c) for c in cleaned],
            "unicode_hex": [f"U+{ord(c):04X}" for c in cleaned],
            "regex_match": f"Huruf={len(huruf)}, Angka={len(angka)}, Simbol={len(simbol)}",
            "dalam_ruang_lingkup": False,
            "ekstraksi": {"huruf": huruf, "angka": angka, "simbol": simbol},
            "catatan": "Panjang input > 1 karakter; sistem mengekstrak seluruh komponen karakter via Regex.",
        }

    # 3. Kasus valid tepat 1 karakter
    ch = cleaned
    code = ord(ch)
    unicode_hex = f"U+{code:04X}"

    if re.fullmatch(r"[A-Za-z]", ch):
        kategori = "Huruf"
        regex_match = r"^[A-Za-z]$ (Alfabet)"
        in_scope = ch.upper() in SCOPE_LETTERS
    elif re.fullmatch(r"[0-9]", ch):
        kategori = "Angka"
        regex_match = r"^[0-9]$ (Numerik)"
        in_scope = ch in SCOPE_DIGITS
    else:
        kategori = "Simbol/Lainnya"
        regex_match = r"^[^A-Za-z0-9]$ (Non-Alfanumerik)"
        in_scope = False

    note = CONFUSABLE_NOTES.get(
        ch,
        f"Karakter tunggal valid terdeteksi sebagai {kategori} (ASCII {code}).",
    )

    return {
        "raw_input": repr(raw_text),
        "cleaned_input": ch,
        "had_whitespace": had_whitespace,
        "is_single_char": True,
        "kategori": kategori,
        "ascii_code": code,
        "unicode_hex": unicode_hex,
        "regex_match": regex_match,
        "dalam_ruang_lingkup": in_scope,
        "ekstraksi": {
            "huruf": [ch] if kategori == "Huruf" else [],
            "angka": [ch] if kategori == "Angka" else [],
            "simbol": [ch] if kategori == "Simbol/Lainnya" else [],
        },
        "catatan": note,
    }