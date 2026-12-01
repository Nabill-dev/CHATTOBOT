# ==============================================================
# app.py — Antarmuka Web Streamlit Chatbot Administrasi Kampus
#
# Dijalankan dengan: streamlit run src\app.py
# Menjalankan pengujian interaktif lokal untuk Sistem B,
# logging penilaian manual, dan pemantauan detail teknis.
# ==============================================================

import csv
import io
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# Tambahkan src ke path modul
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Sinkronkan Streamlit Secrets (jika ada) ke environment sebelum membaca config
try:
    if "MODE_BANK_SOAL_SAJA" in st.secrets:
        os.environ["MODE_BANK_SOAL_SAJA"] = str(st.secrets["MODE_BANK_SOAL_SAJA"])
except Exception:
    pass

from config import (
    ROOT, HASIL_DIR, KATALOG_CSV, TANGGAL_HARI_INI,
    ROUTER_AKTIF, ROUTER_CONFIDENCE_THRESHOLD, SEARCH_DISTANCE_THRESHOLD,
    SUSUNAN_AKTIF, is_mode_bank_soal_saja
)
from bot import jawab, get_chroma_collection, init_bank_soal_matcher
import importlib
import bot as _bot_mod

try:
    from bot import get_bank_soal_stats
except ImportError as _imp_err:
    print(f"[PERINGATAN] Gagal mengimpor get_bank_soal_stats dari bot ({_imp_err}); mencoba reload modul bot...")
    try:
        _bot_mod = importlib.reload(_bot_mod)
    except Exception as _rel_err:
        print(f"[PERINGATAN] Reload modul bot gagal: {_rel_err}")
    get_bank_soal_stats = getattr(_bot_mod, "get_bank_soal_stats", None)

MODE_CLOUD_AKTIF = is_mode_bank_soal_saja()
LABEL_MODE_AKTIF = "Bank Soal saja (cloud)" if MODE_CLOUD_AKTIF else "Lengkap (lokal)"

# --- Pengaturan Halaman Streamlit ---
st.set_page_config(
    page_title="Chatbot Administrasi Kampus — Prototipe",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# File path untuk log uji lokal
LOG_FILE_PATH = HASIL_DIR / "log_uji.csv"
LOG_COLUMNS = ["waktu", "pertanyaan", "sistem", "router", "keputusan", "sumber", "penilaian", "catatan"]


# ==============================================================
# FUNGSI UTILITAS & RESOURCE CACHING
# ==============================================================

@st.cache_resource(show_spinner="Memuat indeks Chroma DB dan Bank Soal...")
def muat_sumber_daya():
    """
    Memuat basis data Chroma dan pencocok Bank Soal sekali saja saat startup.
    Model embedding E5-small dan router IndoBERTweet dimuat secara lazy (on-demand)
    agar konsumsi memori startup dingin tetap rendah.
    """
    koleksi = get_chroma_collection()
    init_bank_soal_matcher()
    total_soal_bs = None
    total_variasi_bs = None
    if callable(get_bank_soal_stats):
        try:
            stats_bs = get_bank_soal_stats()
            total_soal_bs = stats_bs.get("jumlah_soal")
            total_variasi_bs = stats_bs.get("jumlah_variasi")
            print(f"[STARTUP] Bank Soal terbaca: {total_soal_bs} soal, {total_variasi_bs} variasi | Mode: {LABEL_MODE_AKTIF}")
        except Exception as _bs_err:
            print(f"[PERINGATAN] Gagal membaca statistik Bank Soal: {_bs_err}")
    else:
        print("[PERINGATAN] Fungsi get_bank_soal_stats tidak tersedia pada modul bot; Bank Soal Terbaca: tidak diketahui.")
    return {
        "status": "siap",
        "total_dokumen": koleksi.count(),
        "total_soal_bs": total_soal_bs,
        "total_variasi_bs": total_variasi_bs,
        "model_nama": "intfloat/multilingual-e5-small (lazy)",
    }


def hitung_dokumen_katalog() -> int:
    """Menghitung jumlah dokumen aktif di katalog_dokumen.csv."""
    if not KATALOG_CSV.exists():
        return 0
    try:
        import pandas as pd
        df = pd.read_csv(KATALOG_CSV)
        aktif = df[(df['status'].str.lower() == 'aktif') & (df['diverifikasi_admin'].str.lower() == 'ya')]
        return len(aktif)
    except Exception:
        return 0


def samarkan_data_pribadi(teks: str) -> str:
    """
    Menyamarkan data pribadi dasar sebelum disimpan ke berkas log:
      - NIM (8-12 digit angka berurutan)
      - Nomor HP (pola nomor telepon Indonesia)
      - Alamat Email
    """
    if not teks:
        return ""
    teks = re.sub(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', '[EMAIL]', teks)
    teks = re.sub(r'(\+62|62|08)[0-9]{8,12}\b', '[NO_HP]', teks)
    teks = re.sub(r'\b\d{8,12}\b', '[NIM]', teks)
    return teks


def simpan_ke_log(pertanyaan: str, sistem: str, router: str, keputusan: str, sumber: str, penilaian: str, catatan: str):
    """Menyimpan hasil penilaian manual ke berkas hasil/log_uji.csv."""
    HASIL_DIR.mkdir(parents=True, exist_ok=True)
    tulis_header = not LOG_FILE_PATH.exists() or LOG_FILE_PATH.stat().st_size == 0

    pertanyaan_samar = samarkan_data_pribadi(pertanyaan)
    catatan_samar = samarkan_data_pribadi(catatan)
    waktu_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LOG_FILE_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if tulis_header:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([
            waktu_str,
            pertanyaan_samar,
            sistem,
            router,
            keputusan,
            sumber,
            penilaian,
            catatan_samar,
        ])


def hapus_log_uji():
    """Menghapus isi berkas log_uji.csv."""
    if LOG_FILE_PATH.exists():
        LOG_FILE_PATH.unlink()


# ==============================================================
# PENGELOLAAN SESI & RIWAYAT CHAT PERSISTEN
# ==============================================================

RIWAYAT_DIR = HASIL_DIR / "riwayat_chat"
RIWAYAT_DIR.mkdir(parents=True, exist_ok=True)

PESAN_AWAL_DEFAULT = [
    {
        "role": "assistant",
        "content": (
            "Halo! Saya asisten virtual layanan administrasi kampus (Sistem B). "
            "Silakan ajukan pertanyaan seputar pembayaran perkuliahan, akun aplikasi, "
            "atau kegiatan mahasiswa baru. Mohon diingat untuk tidak memasukkan nomor telepon, "
            "kata sandi, atau data pribadi lainnya."
        ),
        "detail": None,
        "id": 0,
    }
]


def muat_daftar_sesi() -> list[dict]:
    """Memuat daftar ringkasan sesi percakapan dari disk JSON, diurutkan terbaru."""
    sesi_list = []
    if not RIWAYAT_DIR.exists():
        return sesi_list
    for f in RIWAYAT_DIR.glob("*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
                sesi_list.append({
                    "id": data.get("id", f.stem),
                    "judul": data.get("judul", "Percakapan"),
                    "waktu": data.get("waktu", ""),
                })
        except Exception:
            continue
    sesi_list.sort(key=lambda x: x.get("waktu", ""), reverse=True)
    return sesi_list


def simpan_sesi_disk(session_id: str, judul: str, messages: list[dict], waktu: str = None):
    """Menyimpan isi sesi percakapan ke disk JSON."""
    RIWAYAT_DIR.mkdir(parents=True, exist_ok=True)
    if not waktu:
        waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_path = RIWAYAT_DIR / f"{session_id}.json"
    data = {
        "id": session_id,
        "judul": judul,
        "waktu": waktu,
        "messages": messages,
    }
    with open(file_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)


def baca_sesi_disk(session_id: str) -> dict:
    """Membaca data sesi percakapan dari berkas JSON."""
    file_path = RIWAYAT_DIR / f"{session_id}.json"
    if file_path.exists():
        try:
            with open(file_path, "r", encoding="utf-8") as fp:
                return json.load(fp)
        except Exception:
            pass
    return None


def hapus_sesi_disk(session_id: str):
    """Menghapus satu berkas sesi dari disk."""
    file_path = RIWAYAT_DIR / f"{session_id}.json"
    if file_path.exists():
        try:
            file_path.unlink()
        except Exception:
            pass


def hapus_semua_sesi_disk():
    """Menghapus semua berkas sesi riwayat percakapan."""
    if RIWAYAT_DIR.exists():
        for f in RIWAYAT_DIR.glob("*.json"):
            try:
                f.unlink()
            except Exception:
                pass


# Inisialisasi model dan database
info_res = muat_sumber_daya()

# Inisialisasi Session State dasar sebelum sidebar dirender
if "current_session_id" not in st.session_state:
    new_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.session_state.current_session_id = new_id
    st.session_state.current_session_title = "Percakapan Baru"
    st.session_state.messages = list(PESAN_AWAL_DEFAULT)

if "messages" not in st.session_state:
    st.session_state.messages = list(PESAN_AWAL_DEFAULT)

if "penilaian_status" not in st.session_state:
    st.session_state.penilaian_status = {}

# ==============================================================
# SIDEBAR
# ==============================================================

with st.sidebar:
    st.title("🎓 Chatbot UBSI")

    # 1. Tombol Chat Baru (New Chat)
    if st.button("➕ Chat Baru", key="btn_new_chat", use_container_width=True, type="primary"):
        new_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.current_session_id = new_id
        st.session_state.current_session_title = "Percakapan Baru"
        st.session_state.messages = list(PESAN_AWAL_DEFAULT)
        st.session_state.penilaian_status = {}
        st.rerun()

    # 2. Riwayat Percakapan
    st.markdown("---")
    st.subheader("📜 Riwayat Chat")
    daftar_sesi = muat_daftar_sesi()
    if not daftar_sesi:
        st.caption("Belum ada riwayat percakapan tersimpan.")
    else:
        for sesi in daftar_sesi[:8]:  # Tampilkan 8 sesi terbaru
            sid = sesi["id"]
            judul_label = sesi["judul"]
            is_active = (sid == st.session_state.get("current_session_id"))

            col_s1, col_s2 = st.columns([5, 1])
            with col_s1:
                prefix = "👉 " if is_active else "💬 "
                if st.button(f"{prefix}{judul_label}", key=f"sesi_{sid}", use_container_width=True, disabled=is_active):
                    data_sesi = baca_sesi_disk(sid)
                    if data_sesi:
                        st.session_state.current_session_id = sid
                        st.session_state.current_session_title = data_sesi.get("judul", "Percakapan")
                        st.session_state.messages = data_sesi.get("messages", list(PESAN_AWAL_DEFAULT))
                        st.session_state.penilaian_status = {}
                        st.rerun()
            with col_s2:
                if st.button("🗑️", key=f"del_{sid}", help=f"Hapus sesi '{judul_label}'"):
                    hapus_sesi_disk(sid)
                    if sid == st.session_state.get("current_session_id"):
                        new_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                        st.session_state.current_session_id = new_id
                        st.session_state.current_session_title = "Percakapan Baru"
                        st.session_state.messages = list(PESAN_AWAL_DEFAULT)
                        st.session_state.penilaian_status = {}
                    st.rerun()

        if st.button("🧹 Bersihkan Semua Riwayat", key="btn_clear_all_history", use_container_width=True):
            hapus_semua_sesi_disk()
            new_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.current_session_id = new_id
            st.session_state.current_session_title = "Percakapan Baru"
            st.session_state.messages = list(PESAN_AWAL_DEFAULT)
            st.session_state.penilaian_status = {}
            st.rerun()

# Konfigurasi backend & susunan dikunci tetap ke Sistem B + V1 (Standar)
sistem_terpilih = "B (utama)"
router_aktif_pilihan = "cascade (otomatis)"
susunan_aktif_pilihan = "V1"
susunan_label_pilihan = "V1 (Standar)"


# ==============================================================
# AREA UTAMA (CHAT & BANNER)
# ==============================================================

# (v) Banner wajib di bagian paling atas
st.warning("⚠️ **Prototipe uji internal. Isi jawaban BELUM diverifikasi admin. Jangan memasukkan data pribadi.**")

judul_aktif = st.session_state.get("current_session_title", "Percakapan Layanan Administrasi Kampus")
st.markdown(f"### 💬 {judul_aktif}")
st.caption("Ajukan pertanyaan umum seputar biaya perkuliahan, jadwal kegiatan, akun aplikasi, atau prosedur administrasi.")

# Tampilkan Riwayat Pesan
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        # Tampilkan isi pesan satu kali secara utuh tanpa telemetri pengujian
        st.markdown(msg["content"])


# ==============================================================
# INPUT PENGGUNA
# ==============================================================

prompt = st.chat_input("Ketik pertanyaan Anda di sini...")

if prompt:
    # 1. Perbarui judul sesi jika masih berupa default 'Percakapan Baru'
    if st.session_state.get("current_session_title") == "Percakapan Baru":
        judul_bersih = prompt.replace("\n", " ").strip()
        st.session_state.current_session_title = judul_bersih[:25] + ("..." if len(judul_bersih) > 25 else "")

    # 2. Tampilkan pesan pengguna di antarmuka
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "detail": None,
        "id": len(st.session_state.messages),
    })

    # 3. Proses pertanyaan menggunakan Sistem B dengan router terpilih
    sistem_pakai = "B"
    with st.spinner("Memproses pertanyaan..."):
        try:
            hasil = jawab(prompt, sistem=sistem_pakai, router_mode=router_aktif_pilihan, susunan=susunan_aktif_pilihan)
            hasil["sistem_nama"] = sistem_terpilih
            hasil["router_pakai"] = router_aktif_pilihan
            hasil["susunan_label"] = susunan_label_pilihan
        except Exception as e:
            hasil = {
                "jawaban": f"Terjadi kesalahan saat memproses jawaban: {e}",
                "sumber": "",
                "kelas_router": "error",
                "keyakinan": 0.0,
                "peluang_eskalasi": 1.0,
                "keputusan_router": "teruskan",
                "jarak_terbaik": None,
                "tumpang_tindih_kata": None,
                "kata_isi": [],
                "keputusan": "teruskan_ke_staf",
                "alasan": str(e),
                "potongan_terpakai": [],
                "waktu_ms": 0.0,
                "sistem_nama": sistem_terpilih,
                "router_pakai": router_aktif_pilihan,
            }

    # 4. Simpan jawaban asisten ke riwayat percakapan
    st.session_state.messages.append({
        "role": "assistant",
        "content": hasil["jawaban"],
        "detail": hasil,
        "pertanyaan_asal": prompt,
        "id": len(st.session_state.messages),
    })

    # 5. Persistensikan sesi percakapan ke berkas JSON lokal
    simpan_sesi_disk(
        st.session_state.current_session_id,
        st.session_state.current_session_title,
        st.session_state.messages
    )

    # 6. Refresh tampilan agar pesan langsung tampil
    st.rerun()
