import os
import sys
from datetime import datetime
from string import Template

import cv2
import numpy as np

from PyQt5.QtCore import Qt, QRectF, QSize, QVariantAnimation, QEasingCurve
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QColor, QPainter, QPainterPath, QFontDatabase,
    QPen, QIcon
)
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFrame,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog, QMessageBox,
    QSizePolicy, QDialog, QTabWidget, QPlainTextEdit, QListWidget,
    QListWidgetItem, QStackedWidget, QLineEdit, QCheckBox
)


# ==========================================================
# 1. PROSES DETEKSI KEMATANGAN PISANG
# ==========================================================

# Piksel dengan V (kecerahan) sampai nilai ini dianggap hitam.
AMBANG_GELAP = 55

# Sisi terpanjang gambar disesuaikan ke ukuran ini (rasio aspek tetap).
# Gambar 3:2 tetap menjadi 600 × 400 seperti sebelumnya.
UKURAN_MAKS = 600

# Batas pemeriksaan "apakah objek ini pisang?". Ubah angkanya bila perlu.
BATAS_WARNA_MIN = 85.0     # % piksel objek yang harus masuk rentang warna pisang
BATAS_ASPEK_MIN = 1.25     # rasio sisi panjang : sisi pendek (bulat = 1,0)
BATAS_EXTENT_MAKS = 0.90   # luas objek : luas kotak miring (persegi = 1,0)
BATAS_SOLIDITAS_MIN = 0.40 # luas objek : luas cembung (makin kecil makin bergerigi)
BATAS_LUAS_MAKS = 0.90     # objek tidak boleh memenuhi hampir seluruh gambar

# Kulit pisang busuk yang menghitam sering tampak hitam pudar: saturasinya
# rendah dan kecerahannya sedikit di atas hitam pekat. Dua batas ini dipakai
# agar piksel seperti itu tetap terhitung sebagai warna "Hitam".
BATAS_HITAM_S = 70
BATAS_HITAM_V = 90

# MobileNetV2 dilatih dengan pisang kuning, sehingga pisang yang hampir hitam
# sering dikenali sebagai benda lain (misalnya hook atau ocarina). Objek tetap
# diterima sebagai pisang busuk bila hitam mendominasi dan bentuknya memanjang.
BATAS_GELAP_PISANG = 40.0  # % piksel hitam minimal pada objek
BATAS_ASPEK_GELAP = 1.4    # rasio sisi minimal agar tetap dianggap memanjang

# MobileNet juga sering salah pada sisir hijau yang belum matang. Bila model
# ragu tetapi objek jelas berupa sisir (hijau + kuning, dan terpecah menjadi
# beberapa pisang), pemeriksaan warna/bentuk boleh mengambil alih keputusan.
BATAS_HIJAU_MODEL_RAGU = 40.0  # % hijau minimal pada objek
BATAS_KUNING_MODEL_RAGU = 10.0 # % kuning minimal pada objek
BATAS_SISIR_MODEL_RAGU = 2     # jumlah pisang minimal hasil pemisahan sisir

# Klasifikasi kematangan tidak memakai "warna terbesar" mentah, karena hijau
# dan kuning bisa hampir seimbang (misalnya 44,9% vs 42,7%). Hijau baru
# menang bila unggul jelas; kuning yang nyata tetap dihitung matang.
BATAS_SELISIH_HIJAU = 6.0      # hijau harus unggul sekian poin atas kuning
BATAS_HIJAU_MIN = 24.0         # hijau harus cukup banyak untuk disebut belum matang
BATAS_KUNING_MIN = 12.0        # kuning cukup untuk disebut matang
BATAS_COKLAT_MIN = 30.0        # cokelat cukup untuk disebut terlalu matang
BATAS_HITAM_KUAT = 40.0        # hitam sangat dominan -> busuk
BATAS_HITAM_DEKAT = 35.0       # hitam jelas terbesar -> tetap busuk
BATAS_HIJAU_BUSUK = 5.0        # hijau hampir hilang baru boleh langsung busuk

# Pisang yang masih hijau sering punya kuning lebih banyak dari bayangannya.
# Hijau tetap menang sampai kuningnya melebihi hijau sejumlah ini.
BATAS_LEBIH_KUNING = 32.0      # hijau rendah: kuning boleh unggul 32 poin
BATAS_LEBIH_KUNING_HIJAU = 30.0  # hijau sedang: kuning maksimal unggul 30 poin
BATAS_HIJAU_SEDANG = 30.0      # batas pemakaian toleransi yang lebih ketat
BATAS_HIJAU_TINGGI = 45.0      # hijau tinggi dengan kuning hampir sama -> matang
BATAS_SELISIH_HAMPIR = 10.0    # "hampir sama" pada hijau tinggi

# Penyaring kotak YOLO agar buah lain (jeruk, apel, dan sebagainya) tidak ikut
# dihitung sebagai pisang. Kotak harus punya warna pisang dan/atau bentuk
# memanjang. Kotak kuning kecil atau hampir bulat masih diterima bila cukup
# kuning dan tidak besar, atau bila MobileNetV2 mengenalinya sebagai banana.
BATAS_HIJAU_KOTAK = 25.0
BATAS_KUNING_KOTAK = 25.0
BATAS_COKLAT_KOTAK = 25.0
BATAS_HITAM_KOTAK = 25.0
BATAS_ASPEK_PANJANG = 1.4
BATAS_ASPEK_PENDEK = 0.7
BATAS_MODEL_KOTAK = 0.15
# Kotak kuning kecil yang hampir bulat boleh tetap dihitung sebagai pisang,
# selama luasnya cuma bagian kecil dari citra (bukan buah lain yang bulat).
BATAS_KUNING_KECIL = 40.0
BATAS_SISI_KECIL = 80
BATAS_LUAS_KECIL = 0.03

# Gambar campuran (pisang + buah lain): kotak dengan keyakinan rendah mudah
# salah. Hanya kotak yang sangat yakin sebagai banana yang dipakai sebagai
# patokan; kotak lain harus berada di dalam area patokan itu untuk dihitung.
BATAS_GLOBAL_PISANG = 0.40     # kelas utama harus banana
BATAS_GLOBAL_BUAH_LAIN = 0.30  # kelas kedua adalah buah lain yang kuat
BATAS_KUAT_KOTAK = 0.50        # peluang banana pada kotak patokan
BATAS_IRISAN_PATOKAN = 0.50    # bagian kotak lemah yang harus beririsan dengan patokan

# Penyempurnaan bentuk pisang di dalam kotak YOLO. Kotak tetap dipakai sebagai
# penunjuk, tetapi tepian pisang diambil dari kontur hasil GrabCut supaya
# garisnya mengikuti lekuk buah, bukan kotak persegi.
AMBANG_YOLO_RENDAH = (0.15, 0.10, 0.05)  # ambang lanjutan untuk gambar campuran
GRABCUT_ITERASI = 3
BATAS_LUAS_KOTAK_MAKS = 0.35  # kotak sebesar ini sudah bukan satu buah pisang
BATAS_LUAS_LEMAH = 0.06       # Kotak lemah kecil yang masih boleh melengkapi
BATAS_KUNING_LEMAH = 50.0     # kotak lemah harus sangat kuning
BATAS_KUNING_KUAT = 60.0      # kotak sangat kuning -> kemungkinan besar pisang
BATAS_PELUANG_KUAT_ALT = 0.40 # peluang minimum jalur alternatif bukti pisang
BATAS_KONF_LEMAK_RAPI = 0.60  # YOLO sangat yakin, meski MobileNet ragu
BATAS_ISI_RENDAH = 50.0       # kotak kuat dengan isi pisang ini perlu diganti
BATAS_ISI_TINGGI = 70.0       # pengganti harus benar-benar berisi pisang
BATAS_JARAK_GANTI = 0.05      # jarak kotak pengganti terhadap kotak lama
BATAS_TOP_BUAH_LAIN = 0.60    # kelas utama bukan pisang dan sangat yakin
KELAS_BUAH_LAIN = {948, 950, 951, 953, 956, 957}  # apel, jeruk, lemon, nanas
BATAS_BENTUK_LUAS = 0.20      # kontur minimal 20% luas kotak
BATAS_BENTUK_ASPEK = 1.05
BATAS_BENTUK_SOLID = 0.50
BATAS_BENTUK_EXTENT = 0.95
# Pisang coklat yang saling menempel sering hanya menghasilkan satu kotak pada
# ambang normal. NMS berbasis kontur memilih kotak yang benar-benar berbeda.
BATAS_NMS_COKLAT = 0.50

# Satu pisang minimal seluas ini (% citra) agar bintik atau noise tidak ikut
# dihitung sebagai pisang tersendiri.
BATAS_LUAS_OBJEK = 2.0

# Pemisahan satu sisir menjadi beberapa pisang. Hanya objek besar (seluas
# minimal 25% citra) yang diperiksa sebagai sisir; objek kecil tetap dihitung
# satu pisang seperti sebelumnya. Garis batas antar-pisang adalah lembah
# gelap tipis, dicari dengan black-hat (kernel 19 x 19, ambang 18).
BATAS_SISIR_LUAS = 0.25    # bagian citra minimal agar objek diperiksa sebagai sisir
LEBAR_LEMBAH = 19          # ukuran kernel black-hat untuk menonjolkan lembah gelap
AMBANG_LEMBAH = 18.0       # selisih kecerahan minimal agar piksel dianggap lembah
BATAS_INTI_MIN = 0.03      # inti pisang minimal 3% luas objek
BATAS_INTI_GABUNG = 0.30   # inti di bawah 30% median digabung ke pisang tetangga

# Sisir yang sangat padat kadang masih menyisakan satu bagian besar berwarna
# hijau/campuran setelah pemisahan pertama. Bagian seperti ini diperiksa lagi
# dengan lembah yang lebih sensitif agar pisang hijau di dalamnya tidak ikut
# terhitung sebagai satu buah.
BATAS_LANJUT_MIN = 0.12    # bagian citra minimal untuk pemisahan lanjutan
BATAS_LANJUT_MAKS = 0.36   # bagian citra maksimal untuk pemisahan lanjutan
BATAS_HIJAU_LANJUT = 12.0  # persentase hijau minimal untuk pemisahan lanjutan

# Penghitungan jumlah pisang memakai YOLO yang sudah di-fine-tune dengan
# anotasi sendiri. MobileNet/classical tetap dipakai untuk menolak benda yang
# bukan pisang; YOLO hanya menghitung pisang setelah gambar diterima.
NAMA_MODEL_YOLO = "pisang_yolo.pt"
KONFIDENSI_YOLO = 0.25
KONFIDENSI_YOLO_TAMBAHAN = 0.15  # pisang tersembunyi yang masih diambil
IOU_YOLO = 0.40
_MODEL_YOLO = None

KLASIFIKASI_WARNA = {
    "Hijau": "Belum Matang",
    "Kuning": "Matang",
    "Cokelat": "Terlalu Matang",
    "Hitam": "Busuk",
}

# Warna yang dipakai sebagai penentu tampilan untuk setiap kelas.
PENENTU_KELAS = {
    "Belum Matang": "Hijau",
    "Matang": "Kuning",
    "Terlalu Matang": "Cokelat",
    "Busuk": "Hitam",
}


def klasifikasikan_warna(persen):
    """
    Menentukan kematangan satu pisang dari komposisi warnanya.

    Mengembalikan (kelas, warna_penentu). Urutan kematangan dipakai sebagai
    pertimbangan: hijau -> kuning -> cokelat -> hitam. Hijau yang nyata masih
    dihitung belum matang walaupun kuningnya lebih luas, kecuali hijau itu
    sudah tinggi dan kuningnya hampir sama banyak.
    """
    hijau = persen.get("Hijau", 0.0)
    kuning = persen.get("Kuning", 0.0)
    cokelat = persen.get("Cokelat", 0.0)
    hitam = persen.get("Hitam", 0.0)

    # Hitam yang jelas mendominasi berarti busuk. Hijau yang masih terlihat
    # menandakan bayangan pada kulit, jadi tidak langsung dianggap busuk.
    if (
        (
            (hitam >= BATAS_HITAM_KUAT
             and hitam >= cokelat + 10.0
             and hitam >= kuning + 20.0)
            or (hitam >= BATAS_HITAM_DEKAT
                and hitam >= cokelat + 10.0
                and hitam >= kuning + 3.0)
        )
        and hijau < BATAS_HIJAU_BUSUK
    ):
        return "Busuk", "Hitam"

    # Cokelat yang nyata, terutama bila kuningnya sudah tidak dominan,
    # menandakan pisang terlalu matang.
    if (
        cokelat >= BATAS_COKLAT_MIN
        and cokelat >= kuning - 15.0
        and cokelat + hitam >= 40.0
    ):
        return "Terlalu Matang", "Cokelat"

    # Hijau yang cukup banyak tetap belum matang walaupun kuningnya lebih
    # luas. Toleransi kuning sedikit lebih longgar pada pisang yang hijaunya
    # masih rendah; pada hijau sedang/sedang naik, batasnya diperketat agar
    # pisang yang sudah banyak menguning tetap dihitung matang.
    batas_kuning = (
        BATAS_LEBIH_KUNING
        if hijau < BATAS_HIJAU_SEDANG
        else BATAS_LEBIH_KUNING_HIJAU
    )
    # Pengecualian: bila hijau sudah tinggi dan kuningnya hampir sama,
    # kuning yang dipakai (pisang seperti ini sudah berubah warna).
    if (
        hijau >= BATAS_HIJAU_MIN
        and kuning <= hijau + batas_kuning
        and not (
            hijau >= BATAS_HIJAU_TINGGI
            and kuning >= hijau - BATAS_SELISIH_HAMPIR
        )
    ):
        return "Belum Matang", "Hijau"

    # Kuning yang cukup banyak dan tidak kalah jelas dari hijau -> matang.
    if kuning >= BATAS_KUNING_MIN and kuning >= hijau - BATAS_SELISIH_HIJAU:
        return "Matang", "Kuning"

    # Sisa pisang sangat gelap: masih ada hijau yang nyata, jadi belum matang.
    if hijau > 0.0 and hijau >= kuning and hijau >= cokelat:
        return "Belum Matang", "Hijau"

    warna = max(persen, key=persen.get)
    return KLASIFIKASI_WARNA[warna], warna


def penjelasan_warna(persen, warna):
    """Teks pendek untuk menjelaskan warna penentu pada hasil."""
    nilai = persen.get(warna, 0.0)
    teks = (
        f"Warna penentu {warna.lower()}, "
        f"{angka(nilai, 1)}% dari area pisang."
    )
    if warna == "Kuning":
        hijau = persen.get("Hijau", 0.0)
        if hijau > 0.0 and hijau >= nilai - BATAS_SELISIH_HIJAU:
            teks += (
                f" Hijau {angka(hijau, 1)}%, selisihnya hanya "
                f"{angka(abs(hijau - nilai), 1)} poin, jadi kuning yang dipakai."
            )
    return teks


# Rentang HSV untuk setiap warna. Hitam memakai dua rentang: hitam pekat dan
# hitam pudar (banyak pada kulit pisang busuk). Batas bawah V pada warna lain
# berada tepat di atas hitam pekat agar tidak tumpang tindih.
_V_MIN = AMBANG_GELAP + 1
RENTANG_WARNA = {
    "Hijau": [(np.array([35, 40, _V_MIN]), np.array([85, 255, 255]))],
    "Kuning": [(np.array([18, 50, _V_MIN]), np.array([34, 255, 255]))],
    "Cokelat": [(np.array([2, 40, _V_MIN]), np.array([17, 255, 200]))],
    "Hitam": [
        (np.array([0, 0, 0]), np.array([179, 255, AMBANG_GELAP])),
        (np.array([0, 0, 0]), np.array([179, BATAS_HITAM_S, BATAS_HITAM_V])),
    ],
}


class BukanPisang(ValueError):
    """Dilempar bila gambar tidak berisi pisang. Membawa alasan dan tahapan
    yang sudah dijalankan agar GUI tetap bisa menampilkannya."""

    def __init__(self, alasan, gambar, langkah):
        super().__init__(alasan)
        self.alasan = alasan
        self.gambar = gambar
        self.langkah = langkah


# ----------------------------------------------------------
# Model pengenal objek (MobileNetV2 hasil pelatihan ImageNet, format ONNX)
# Dibaca dengan cv2.dnn, jadi tidak perlu pustaka tambahan.
# Siapkan berkasnya dengan siapkan_model.py, lalu letakkan di folder
# yang sama dengan program ini. Bila berkas tidak ada, program tetap
# jalan dan hanya memakai pemeriksaan warna dan bentuk.
# ----------------------------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))
FILE_MODEL = os.path.join(FOLDER, "mobilenetv2-12.onnx")
FILE_LABEL = os.path.join(FOLDER, "imagenet_labels.txt")   # opsional

INDEKS_PISANG = 954     # nomor kelas "banana" pada ImageNet-1k
AMBANG_PELUANG = 0.15   # peluang "banana" di atas ini -> dianggap pisang
AMBANG_TOLAK = 0.05     # peluang "banana" di bawah ini -> dianggap bukan pisang
                        # (di antara keduanya, model dianggap ragu)
TOP_K = 5               # banana masuk lima besar -> dianggap pisang

RATA2 = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)

_cache = {}


def muat_model():
    """Memuat model sekali saja. Mengembalikan None bila tidak tersedia."""
    if "net" not in _cache:
        net = None
        if os.path.isfile(FILE_MODEL):
            try:
                net = cv2.dnn.readNetFromONNX(FILE_MODEL)
            except cv2.error:
                net = None
        _cache["net"] = net
    return _cache["net"]


def nama_kelas(indeks):
    """Nama kelas ImageNet (dari imagenet_labels.txt bila ada)."""
    if "label" not in _cache:
        daftar = []
        if os.path.isfile(FILE_LABEL):
            with open(FILE_LABEL, encoding="utf-8") as f:
                daftar = [b.strip() for b in f if b.strip()]
        _cache["label"] = daftar
    if indeks == INDEKS_PISANG:
        return "banana (pisang)"
    daftar = _cache["label"]
    return daftar[indeks] if indeks < len(daftar) else f"kelas #{indeks}"


def kenali_objek(gambar):
    """
    Menjalankan MobileNetV2 pada gambar BGR. Mengembalikan dict berisi
    lima kelas teratas dan peluang "banana", atau None bila model tidak ada.
    """
    net = muat_model()
    if net is None:
        return None
    try:
        # Skala 0..1, urutan RGB, lalu normalisasi ImageNet
        blob = cv2.dnn.blobFromImage(
            gambar, 1 / 255.0, (224, 224), (0, 0, 0), swapRB=True, crop=False
        )
        net.setInput((blob - RATA2) / STD)
        logit = np.asarray(net.forward(), dtype=np.float64).flatten()
    except cv2.error:
        return None

    if logit.size == 1001:           # sebagian model punya kelas "background"
        logit = logit[1:]
    if logit.min() >= 0 and abs(logit.sum() - 1.0) < 1e-3:
        peluang = logit              # keluaran model sudah berupa peluang
    else:
        e = np.exp(logit - logit.max())
        peluang = e / e.sum()        # logit -> peluang (softmax)

    urut = np.argsort(peluang)[::-1][:TOP_K]
    return {
        "top": [(int(i), float(peluang[i])) for i in urut],
        "peluang_pisang": float(peluang[INDEKS_PISANG]),
        "pisang_di_top": INDEKS_PISANG in urut,
        "kelas_top1": int(urut[0]),
        "peluang_top1": float(peluang[urut[0]]),
    }


def putuskan_pisang(pengenalan, alasan_bentuk, hitam=0.0, aspek=0.0):
    """
    Menggabungkan model dan pemeriksaan warna/bentuk.
    Mengembalikan (apakah_pisang, alasan_penolakan). Yang dilihat adalah
    peluang kelas "banana" itu sendiri, bukan seberapa yakin model pada kelas
    lain (peluang bisa terbagi, misalnya cucumber 56% + zucchini 43%).
      1. Peluang banana tinggi                 -> pisang.
      2. Hitam mendominasi dan objek memanjang -> pisang busuk, meskipun model
         salah mengenalinya karena dilatih pada pisang kuning. Bercak hitam
         membuat tepi objek bergerigi, jadi alasan "bentuk tidak beraturan"
         tidak menggugurkan pisang yang sudah jelas hitam dan memanjang.
      3. Peluang banana sangat rendah          -> bukan pisang.
      4. Di antaranya, atau model tidak ada    -> ikut pemeriksaan warna dan bentuk.
    """
    if pengenalan is not None:
        peluang = pengenalan["peluang_pisang"]
        if peluang >= AMBANG_PELUANG:
            return True, ""
        if (
            hitam >= BATAS_GELAP_PISANG
            and aspek >= BATAS_ASPEK_GELAP
            and all(
                alasan.startswith("Bentuknya terlalu tidak beraturan")
                for alasan in alasan_bentuk
            )
        ):
            return True, ""
        if peluang < AMBANG_TOLAK:
            nama = nama_kelas(pengenalan["kelas_top1"])
            return False, (
                f"Komputer mengenali objek ini sebagai {nama} "
                f"({angka(pengenalan['peluang_top1'] * 100, 0)}%), bukan pisang "
                f"(peluang pisang hanya {angka(peluang * 100, 1)}%)."
            )
        awalan = "Model tidak yakin. "
    else:
        awalan = ""

    if alasan_bentuk:
        return False, awalan + " ".join(alasan_bentuk)
    return True, ""


def ambang(kanal, batas, jenis):
    """
    Thresholding satu kanal dengan cv2.threshold, mengembalikan citra biner.
    THRESH_BINARY     : 255 jika nilai > batas, selain itu 0.
    THRESH_BINARY_INV : 255 jika nilai <= batas, selain itu 0.
    """
    _, biner = cv2.threshold(kanal, batas, 255, jenis)
    return biner


def ke_bgr(citra):
    """Citra satu kanal (mask, kanal H/S/V) diubah ke 3 kanal agar bisa ditampilkan."""
    if citra.ndim == 2:
        return cv2.cvtColor(citra, cv2.COLOR_GRAY2BGR)
    return citra.copy()


def info_mask(mask):
    """Teks jumlah dan persentase piksel putih pada sebuah mask."""
    n = cv2.countNonZero(mask)
    return f"Piksel putih: {angka(n, 0)} ({angka(n / mask.size * 100, 1)}% dari citra)."


def mask_dari_kontur(kontur, bentuk):
    """Mask penuh (cv2.FILLED) untuk satu kontur."""
    mask = np.zeros(bentuk, np.uint8)
    cv2.drawContours(mask, [kontur], -1, 255, thickness=cv2.FILLED)
    return mask


def persentase_warna(hsv, mask_objek):
    """
    Persentase tiap warna pisang di dalam sebuah mask objek, beserta mask
    per warna. Dipakai untuk objek gabungan maupun untuk tiap pisang.
    """
    total = cv2.countNonZero(mask_objek)
    if total == 0:
        return {warna: 0.0 for warna in RENTANG_WARNA}, {}

    hasil, peta = {}, {}
    tercakup = np.zeros_like(mask_objek)
    for warna, daftar in RENTANG_WARNA.items():
        mask_warna = np.zeros_like(mask_objek)
        for bawah, atas in daftar:
            mask_warna = cv2.bitwise_or(
                mask_warna, cv2.inRange(hsv, bawah, atas)
            )
        if warna == "Hitam":
            # Hitam pudar hanya dihitung pada piksel yang belum masuk warna lain.
            mask_warna = cv2.bitwise_and(mask_warna, cv2.bitwise_not(tercakup))
        mask_warna = cv2.bitwise_and(mask_warna, mask_objek)
        tercakup = cv2.bitwise_or(tercakup, mask_warna)
        hasil[warna] = cv2.countNonZero(mask_warna) / total * 100
        peta[warna] = mask_warna
    return hasil, peta


def pisah_sisir(
    gambar, hsv, mask_objek, lebar=None, ambang=None, batas_min=None,
    batas_gabung=None,
):
    """
    Memisahkan satu sisir (satu tandan) menjadi mask tiap pisang.

    Batas antar-pisang biasanya berupa lembah gelap tipis. Black-hat (selisih
    hasil closing dengan citra asli) menonjolkan lembah gelap itu. Setelah
    lembah dikurangkan dari mask objek, sisa bagian yang cukup luas dianggap
    inti tiap pisang; watershed lalu memperluas setiap inti sampai tepi objek.
    Bila tidak ada minimal dua inti, objek dianggap satu pisang sehingga mask
    aslinya dikembalikan apa adanya.
    """
    lebar = LEBAR_LEMBAH if lebar is None else lebar
    ambang = AMBANG_LEMBAH if ambang is None else ambang
    batas_min = BATAS_INTI_MIN if batas_min is None else batas_min
    batas_gabung = BATAS_INTI_GABUNG if batas_gabung is None else batas_gabung

    luas_objek = cv2.countNonZero(mask_objek)
    if luas_objek == 0:
        return [mask_objek]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lebar, lebar))
    blackhat = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_BLACKHAT, kernel)
    _, lembah = cv2.threshold(blackhat, ambang, 255, cv2.THRESH_BINARY)

    sisa = cv2.bitwise_and(mask_objek, cv2.bitwise_not(lembah))
    sisa = cv2.morphologyEx(sisa, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    jumlah, label, statistik, _ = cv2.connectedComponentsWithStats(sisa)

    batas_kecil = max(60, luas_objek * batas_min)
    inti = [
        i for i in range(1, jumlah)
        if statistik[i, cv2.CC_STAT_AREA] >= batas_kecil
    ]
    if len(inti) < 2:
        return [mask_objek]

    # Inti yang jauh lebih kecil dari median biasanya hanya pecahan tepi.
    median = float(np.median([statistik[i, cv2.CC_STAT_AREA] for i in inti]))
    inti = [
        i for i in inti
        if statistik[i, cv2.CC_STAT_AREA] >= batas_gabung * median
    ]
    if len(inti) < 2:
        return [mask_objek]

    penanda = np.full(mask_objek.shape, -1, np.int32)
    penanda[mask_objek > 0] = 0
    for nomor, i in enumerate(inti, 1):
        penanda[label == i] = nomor
    cv2.watershed(gambar, penanda)

    hasil = []
    for i in range(1, len(inti) + 1):
        bagian = (((penanda == i) & (mask_objek > 0)).astype(np.uint8)) * 255
        if cv2.countNonZero(bagian):
            hasil.append(bagian)
    return hasil or [mask_objek]


def perbaiki_sisir_besar(gambar, hsv, bagian):
    """
    Pemisahan lanjutan untuk sisir yang sangat padat.

    Pemisahan pertama memakai lembah yang lebih halus sehingga bagian hijau
    atau campuran yang masih luas bisa tertinggal sebagai satu potongan besar.
    Potongan dengan porsi citra dan kandungan hijau tertentu diperiksa lagi
    memakai lembah yang lebih sensitif. Pisang yang sudah jelas matang/kuning
    dibiarkan supaya tidak ikut terpecah.
    """
    if len(bagian) < 2:
        return bagian

    hasil = []
    for b in bagian:
        porsi = cv2.countNonZero(b) / float(b.size)
        if BATAS_LANJUT_MIN <= porsi <= BATAS_LANJUT_MAKS:
            persen, _ = persentase_warna(hsv, b)
            if persen.get("Hijau", 0.0) >= BATAS_HIJAU_LANJUT:
                dominan = max(persen, key=persen.get)
                if dominan == "Hijau":
                    params = (11, 6, 0.01, 0.2)
                else:
                    params = (13, 10, 0.01, 0.2)
                sub = pisah_sisir(gambar, hsv, b, *params)
                if len(sub) > 1:
                    hasil.extend(sub)
                    continue
        hasil.append(b)
    return hasil


def ringkas_kematangan(daftar_pisang):
    """Jumlah pisang per tingkat kematangan, mis. '2 matang, 1 busuk'."""
    urutan = ["Belum Matang", "Matang", "Terlalu Matang", "Busuk"]
    jumlah = {}
    for objek in daftar_pisang:
        kelas = objek["kematangan"]
        jumlah[kelas] = jumlah.get(kelas, 0) + 1
    return ", ".join(
        f"{jumlah[kelas]} {kelas.lower()}" for kelas in urutan if kelas in jumlah
    )


def status_kematangan(daftar_pisang):
    """
    Ringkasan status untuk seluruh pisang dalam citra.

    Bila semua pisang satu kelas: verdict 'Semua matang', 'Semua belum matang',
    'Semua terlalu matang', atau 'Semua busuk'. Bila bercampur: verdict berisi
    jumlah tiap kelas, mis. '6 belum matang, 5 matang'.

    Mengembalikan (verdict, keterangan, kelas_seragam). kelas_seragam diisi
    nama kelas hanya bila seluruh pisang berstatus sama.
    """
    if not daftar_pisang:
        return "", "", ""
    jumlah = {}
    for objek in daftar_pisang:
        kelas = objek["kematangan"]
        jumlah[kelas] = jumlah.get(kelas, 0) + 1
    ringkas = ringkas_kematangan(daftar_pisang)
    keterangan = (
        "Satu pisang terdeteksi."
        if len(daftar_pisang) == 1
        else f"{len(daftar_pisang)} pisang terdeteksi."
    )
    if len(jumlah) == 1:
        kelas = next(iter(jumlah))
        return f"Semua {kelas.lower()}", keterangan, kelas
    return ringkas, keterangan, ""


def kelompok_sisir(daftar_pisang):
    """Kelompokkan pisang menurut objek/sisir asalnya, urut sesuai deteksi."""
    kelompok = {}
    urutan = []
    for objek in daftar_pisang:
        kunci = objek.get("objek", objek["nomor"])
        if kunci not in kelompok:
            kelompok[kunci] = []
            urutan.append(kunci)
        kelompok[kunci].append(objek)
    return [kelompok[kunci] for kunci in urutan]


def daftar_sisir(daftar_pisang):
    """Kelompok pisang yang benar-benar satu sisir (terpecah jadi >1 bagian)."""
    return [isi for isi in kelompok_sisir(daftar_pisang) if len(isi) > 1]


def ringkas_sisir(daftar_pisang):
    """
    Ringkasan jumlah pisang pada sisir yang terpecah, mis.
    'Satu sisir berisi 7 pisang'. Status kematangan tidak diulang di sini
    karena sudah tampil sekali pada verdict/Klasifikasi.
    String kosong bila tidak ada sisir yang terpecah.
    """
    kelompok = daftar_sisir(daftar_pisang)
    if not kelompok:
        return ""
    if len(kelompok) == 1:
        kalimat = f"Satu sisir berisi {len(kelompok[0])} pisang"
    else:
        kalimat = "; ".join(
            f"Sisir {i} berisi {len(isi)} pisang"
            for i, isi in enumerate(kelompok, 1)
        )
    # Bila sebagian pisang berada di luar sisir, jumlah sisir tidak boleh
    # ditulis seolah-olah mencakup seluruh pisang yang terdeteksi.
    dalam_sisir = sum(len(isi) for isi in kelompok)
    if dalam_sisir < len(daftar_pisang):
        luar = len(daftar_pisang) - dalam_sisir
        kalimat += f"; {luar} pisang di luar sisir"
    return kalimat


def jumlah_sisir(daftar_pisang):
    """
    Banyaknya sisir bila semua pisang yang terdeteksi berasal dari sisir.
    Bernilai 0 bila tidak ada sisir atau masih ada pisang di luar sisir,
    sehingga kalimat "N pisang dalam M sisir" tidak menjadi keliru.
    """
    kelompok = daftar_sisir(daftar_pisang)
    if kelompok and sum(len(isi) for isi in kelompok) == len(daftar_pisang):
        return len(kelompok)
    return 0


def tandai_pisang(gambar, daftar_pisang):
    """Salinan citra dengan garis dan nomor pada setiap pisang yang terdeteksi."""
    tanda = gambar.copy()
    for objek in daftar_pisang:
        x, y, w, h = objek["bbox"]
        b, g, r = hex_ke_bgr(WARNA_DATA[objek["dominan"]])
        # Kotak tetap digambar tipis. Tepian pisang mengikuti kontur hasil
        # segmentasi seperti sebelumnya; jalur gambar sengaja disederhanakan
        # supaya tidak merusak tampilan pada citra hijau/coklat/busuk.
        cv2.rectangle(tanda, (x, y), (x + w, y + h), (b, g, r), 1)
        mask = objek.get("mask")
        if mask is not None:
            kontur, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if kontur:
                cv2.drawContours(tanda, kontur, -1, (b, g, r), 2)
        teks = str(objek["nomor"])
        (tw, th), _ = cv2.getTextSize(
            teks, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        cv2.rectangle(
            tanda, (x, y), (x + tw + 14, y + th + 12), (b, g, r), cv2.FILLED
        )
        cv2.putText(
            tanda, teks, (x + 7, y + th + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
        )
    return tanda


def periksa_pisang(kontur, mask_objek, persentase):
    """
    Memeriksa apakah objek hasil segmentasi layak disebut pisang, dari warna
    dan bentuknya. Mengembalikan (daftar_alasan, ringkasan_ukuran, rasio_aspek);
    daftar alasan kosong berarti objek lolos pemeriksaan.
    """
    luas = cv2.contourArea(kontur)
    (_, _), (w, h), _ = cv2.minAreaRect(kontur)
    aspek = max(w, h) / max(min(w, h), 1)
    solid = luas / max(cv2.contourArea(cv2.convexHull(kontur)), 1)
    extent = luas / max(w * h, 1)
    warna_ok = sum(persentase.values())
    rasio_luas = luas / mask_objek.size

    alasan = []
    if rasio_luas > BATAS_LUAS_MAKS:
        alasan.append("Objek memenuhi hampir seluruh gambar, jadi latar tidak terpisah.")
    if warna_ok < BATAS_WARNA_MIN:
        alasan.append(
            f"Hanya {angka(warna_ok, 1)}% piksel objek yang berwarna khas pisang "
            "(hijau, kuning, cokelat, atau hitam)."
        )
    if aspek < BATAS_ASPEK_MIN:
        alasan.append("Bentuknya terlalu bulat atau kompak, sedangkan pisang memanjang.")
    if extent > BATAS_EXTENT_MAKS:
        alasan.append("Bentuknya terlalu lurus atau persegi, sedangkan pisang melengkung.")
    if solid < BATAS_SOLIDITAS_MIN:
        alasan.append("Bentuknya terlalu tidak beraturan untuk pisang.")

    ringkasan = (
        f"Warna pisang {angka(warna_ok, 1)}% (min {angka(BATAS_WARNA_MIN, 0)}%), "
        f"rasio sisi {angka(aspek)} (min {angka(BATAS_ASPEK_MIN)}), "
        f"extent {angka(extent)} (maks {angka(BATAS_EXTENT_MAKS)}), "
        f"solidity {angka(solid)} (min {angka(BATAS_SOLIDITAS_MIN)}), "
        f"luas {angka(rasio_luas * 100, 0)}% dari citra (maks {angka(BATAS_LUAS_MAKS * 100, 0)}%)."
    )
    return alasan, ringkasan, aspek


def muat_model_yolo():
    """Memuat model YOLO hasil fine-tune bila tersedia."""
    global _MODEL_YOLO
    if _MODEL_YOLO is not None:
        return _MODEL_YOLO
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), NAMA_MODEL_YOLO
    )
    if not os.path.exists(path):
        return None
    try:
        from ultralytics import YOLO
        _MODEL_YOLO = YOLO(path)
        return _MODEL_YOLO
    except Exception:
        return None


def nilai_kotak(gambar, bbox):
    """
    Mengukur satu kotak hasil YOLO. Mengembalikan ciri warna, peluang banana
    menurut MobileNetV2, dan keputusan apakah kotak itu tampak seperti pisang.
    Kotak buah bulat seperti jeruk dan apel gugur.
    """
    x, y, w, h = bbox
    crop = gambar[y : y + h, x : x + w]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    hijau = np.mean((hh >= 35) & (hh <= 85) & (ss >= 40) & (vv >= 30)) * 100
    kuning = np.mean((hh >= 18) & (hh <= 34) & (ss >= 50) & (vv >= 30)) * 100
    coklat = np.mean((hh >= 2) & (hh <= 17) & (ss >= 40) & (vv >= 30)) * 100
    hitam = np.mean((vv <= 55) | ((vv <= 90) & (ss <= 70))) * 100

    aspek = w / h if h else 0.0
    memanjang = aspek < BATAS_ASPEK_PENDEK or aspek > BATAS_ASPEK_PANJANG
    tinggi, lebar = gambar.shape[:2]
    kecil = (
        max(w, h) <= BATAS_SISI_KECIL
        and w * h <= BATAS_LUAS_KECIL * tinggi * lebar
    )

    pengenalan = kenali_objek(crop)
    peluang = pengenalan["peluang_pisang"] if pengenalan else 0.0
    kelas_utama = pengenalan["top"][0] if pengenalan and pengenalan["top"] else (None, 0.0)

    lolos = (
        hijau >= BATAS_HIJAU_KOTAK
        or (coklat >= BATAS_COKLAT_KOTAK and memanjang)
        or (hitam >= BATAS_HITAM_KOTAK and memanjang)
        or (
            kuning >= BATAS_KUNING_KOTAK
            and (memanjang or (kecil and kuning >= BATAS_KUNING_KECIL)
                 or peluang >= BATAS_MODEL_KOTAK)
        )
    )
    return {
        "lolos": lolos,
        "peluang": peluang,
        "hijau": hijau,
        "kuning": kuning,
        "coklat": coklat,
        "hitam": hitam,
        "aspek": aspek,
        "top_indeks": kelas_utama[0],
        "top_peluang": kelas_utama[1],
    }


def kotak_mirip_pisang(gambar, bbox):
    """Kompatibilitas: True bila satu kotak tampak seperti pisang."""
    nilai = nilai_kotak(gambar, bbox)
    return nilai is not None and nilai["lolos"]


def kotak_di_dalam_patokan(kotak, patokan):
    """Sebagian besar kotak lemah beririsan dengan kotak pisang patokan."""
    x, y, w, h = kotak["bbox"]
    px, py, pw, ph = patokan["bbox"]
    x1, y1 = max(x, px), max(y, py)
    x2, y2 = min(x + w, px + pw), min(y + h, py + ph)
    if x2 <= x1 or y2 <= y1:
        return False
    luas_irisan = (x2 - x1) * (y2 - y1)
    return luas_irisan >= BATAS_IRISAN_PATOKAN * w * h


def bukti_pisang(kotak):
    """
    Bukti kuat bahwa satu kotak benar-benar berisi pisang: MobileNetV2 yakin
    banana dan warnanya kuning. Syarat warna ini penting karena pisang hijau
    maupun buah hijau lain bisa sama-sama dikenali sebagai banana secara keliru.

    Kotak yang sangat kuning dengan indikasi banana dari model juga diterima,
    meski model kurang yakin karena ada buah lain di sekitarnya.
    """
    return (
        kotak["peluang"] >= BATAS_KUAT_KOTAK
        and kotak.get("kuning", 0.0) >= BATAS_KUNING_KOTAK
    ) or (
        kotak.get("kuning", 0.0) >= BATAS_KUNING_KUAT
        and kotak["peluang"] >= BATAS_PELUANG_KUAT_ALT
    )


def buah_lain_kuat(kotak):
    """MobileNetV2 sangat yakin kotak itu apel/jeruk/lemon/nanas, bukan pisang."""
    return (
        kotak.get("top_indeks") in KELAS_BUAH_LAIN
        and kotak.get("top_peluang", 0.0) >= BATAS_TOP_BUAH_LAIN
        and kotak.get("peluang", 0.0) < BATAS_KUAT_KOTAK
    )


def isi_warna(kotak, gambar):
    """Persentase piksel pisang di dalam sebuah kotak."""
    x, y, w, h = kotak["bbox"]
    roi = gambar[y:y + h, x:x + w]
    if roi.size == 0:
        return 0.0
    return float(np.mean(inti_warna_pisang(roi)) * 100)


def tertutup(kotak, patokan):
    """Bagian dari kotak yang tertutup kotak lain (0 sampai 1)."""
    x, y, w, h = kotak["bbox"]
    px, py, pw, ph = patokan["bbox"]
    x1, y1 = max(x, px), max(y, py)
    x2, y2 = min(x + w, px + pw), min(y + h, py + ph)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return ((x2 - x1) * (y2 - y1)) / max(1, w * h)


def dekat_patokan(kotak, patokan, margin):
    """Dua kotak bersentuhan setelah diberi ruang kecil."""
    x, y, w, h = kotak["bbox"]
    px, py, pw, ph = patokan["bbox"]
    return (
        x - margin < px + pw
        and px - margin < x + w
        and y - margin < py + ph
        and py - margin < y + h
    )


def inti_warna_pisang(roi):
    """Piksel yang dianggap pasti bagian pisang di dalam sebuah ROI."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    hijau = (h >= 35) & (h <= 85) & (s >= 35) & (v >= 30)
    kuning = (h >= 18) & (h <= 34) & (s >= 45) & (v >= 30)
    coklat = (h >= 2) & (h <= 17) & (s >= 40) & (v >= 30)
    hitam = (v <= 55) | ((v <= 90) & (s <= 70))
    return (hijau | kuning | coklat | hitam)


def segmentasi_bentuk(gambar, bbox):
    """
    Kontur pisang di dalam satu kotak YOLO. GrabCut dipakai untuk memisahkan
    pisang dari buah lain yang warnanya mirip, lalu komponen terbesar dirapikan.
    Mengembalikan mask seukuran gambar (0/255).
    """
    tinggi, lebar = gambar.shape[:2]
    x, y, w, h = bbox
    margin = max(6, int(0.10 * max(w, h)))
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(lebar, x + w + margin), min(tinggi, y + h + margin)
    roi = gambar[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    gc = np.full(roi.shape[:2], cv2.GC_PR_BGD, np.uint8)
    bx0, by0 = max(0, x - x0), max(0, y - y0)
    bx1, by1 = min(x1 - x0, x + w - x0), min(y1 - y0, y + h - y0)
    if bx1 <= bx0 or by1 <= by0:
        return None
    gc[by0:by1, bx0:bx1] = cv2.GC_PR_FGD

    inti = inti_warna_pisang(roi)
    inti[:by0, :] = False
    inti[by1:, :] = False
    inti[:, :bx0] = False
    inti[:, bx1:] = False
    gc[inti] = cv2.GC_FGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    # GrabCut memakai RNG internal. Seed tetap membuat kontur tidak berubah
    # antara satu menjalankan aplikasi dengan menjalankan lainnya.
    cv2.setRNGSeed(12345)
    try:
        cv2.grabCut(
            roi, gc, None, bgd, fgd, GRABCUT_ITERASI, cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        return None

    hasil = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    n, label, stat, _ = cv2.connectedComponentsWithStats(hasil, 8)
    if n <= 1:
        return None
    index = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
    kontur = (label == index).astype(np.uint8) * 255
    kontur = cv2.morphologyEx(kontur, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    kontur = cv2.morphologyEx(kontur, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if cv2.countNonZero(kontur) < 20:
        return None

    penuh = np.zeros((tinggi, lebar), np.uint8)
    penuh[y0:y1, x0:x1] = kontur
    return penuh


def nilai_bentuk(mask, bbox):
    """1 bila kontur benar-benar menyerupai pisang, 0 bila bulat/kotak."""
    if mask is None:
        return 0.0
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return 0.0
    c = max(kontur, key=cv2.contourArea)
    luas = cv2.contourArea(c)
    _, (rw, rh), _ = cv2.minAreaRect(c)
    if luas < BATAS_BENTUK_LUAS * bbox[2] * bbox[3]:
        return 0.0
    aspek = max(rw, rh) / max(min(rw, rh), 1.0)
    solid = luas / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
    extent = luas / max(rw * rh, 1.0)
    if (
        aspek >= BATAS_BENTUK_ASPEK
        and solid >= BATAS_BENTUK_SOLID
        and extent <= BATAS_BENTUK_EXTENT
    ):
        return 1.0
    return 0.0


def rapikan_kontak(kotak, gambar=None):
    """
    Memilih pisang akhir memakai kontur hasil segmentasi. Kotak kuat dipakai
    sebagai patokan. Kotak lemah hanya melengkapi bila letaknya masih bersentuhan
    dengan sisir pisang, bukan buah lain yang kebetulan berwarna kuning. Kotak
    yang hampir sebesar gambar dibuang karena itu kotak kumpulan buah.
    """
    if not kotak:
        return []

    def terlalu_besar(k):
        mask = k.get("mask")
        if mask is None:
            return False
        luas = k["bbox"][2] * k["bbox"][3]
        return luas > BATAS_LUAS_KOTAK_MAKS * mask.size

    margin = 0.03 * max(gambar.shape[:2]) if gambar is not None else 0
    jarak_ganti = 0.05 * max(gambar.shape[:2]) if gambar is not None else 0
    patokan = [k for k in kotak if bukti_pisang(k) and not terlalu_besar(k)]
    hasil = list(patokan)

    # Kotak yang sangat yakin bisa saja salah taruh: sebagian besar isinya
    # latar. Bila ada kotak lemah di dekatnya yang isi pisangnya jauh lebih
    # banyak, kotak lemah itulah yang dipakai.
    if gambar is not None:
        for i, kuat in enumerate(hasil):
            if isi_warna(kuat, gambar) >= BATAS_ISI_RENDAH:
                continue
            calon = [
                k for k in kotak
                if not bukti_pisang(k)
                and not buah_lain_kuat(k)
                and not terlalu_besar(k)
                and dekat_patokan(k, kuat, jarak_ganti)
                and k["conf"] >= kuat["conf"]
                and isi_warna(k, gambar) >= BATAS_ISI_TINGGI
                and all(
                    tertutup(k, lain) < BATAS_IRISAN_PATOKAN
                    for lain in hasil if lain is not kuat
                )
            ]
            if calon:
                hasil[i] = min(
                    calon,
                    key=lambda k: (
                        abs(k["bbox"][2] * k["bbox"][3] - kuat["bbox"][2] * kuat["bbox"][3]),
                        -isi_warna(k, gambar),
                    ),
                )

    patokan = hasil
    dipakai = {id(k) for k in hasil}
    for k in kotak:
        if id(k) in dipakai or bukti_pisang(k) or terlalu_besar(k):
            continue
        if buah_lain_kuat(k):
            continue
        mask = k.get("mask")
        if mask is None:
            continue
        luas = k["bbox"][2] * k["bbox"][3]
        if luas > BATAS_LUAS_LEMAH * mask.size:
            continue
        if not any(dekat_patokan(k, p, margin) for p in patokan):
            continue
        sangat_yakin = k["conf"] >= BATAS_KONF_LEMAK_RAPI
        kuning_kecil = (
            bool(k.get("bentuk")) and k["kuning"] >= BATAS_KUNING_LEMAH
        )
        if sangat_yakin or kuning_kecil:
            hasil.append(k)
            dipakai.add(id(k))
    hasil.sort(key=lambda k: (int(k["pusat_y"] / 180), k["bbox"][0]))
    return hasil


def gabungkan_kotak(awal, tambahan):
    """Menggabungkan kandidat dari beberapa ambang tanpa kotak ganda."""
    hasil = list(awal)
    kunci = {k["bbox"] for k in hasil}
    for k in tambahan:
        if k["bbox"] not in kunci:
            hasil.append(k)
            kunci.add(k["bbox"])
    hasil.sort(key=lambda k: (int(k["pusat_y"] / 180), k["bbox"][0]))
    return hasil


def buang_kotak_sisir(kotak, lebar, tinggi):
    """Buang kotak seluruh sisir yang ikut dikenali YOLO sebagai pisang."""
    hasil = []
    for k in kotak:
        _, _, w, h = k["bbox"]
        porsi = w * h / max(float(lebar * tinggi), 1.0)
        rasio = max(w / lebar, h / tinggi) / max(
            min(w / lebar, h / tinggi), 1e-6
        )
        if porsi >= 0.35 and (
            w >= 0.85 * lebar or h >= 0.75 * tinggi or rasio <= 1.4
        ):
            continue
        hasil.append(k)
    return hasil


def bagian_tertutup(k, induk):
    """Bagian dari kotak k yang tertutup kotak induk (0 sampai 1)."""
    x, y, w, h = k["bbox"]
    bx, by, bw, bh = induk["bbox"]
    x1, y1 = max(x, bx), max(y, by)
    x2, y2 = min(x + w, bx + bw), min(y + h, by + bh)
    luas = max(0, x2 - x1) * max(0, y2 - y1)
    return luas / max(float(w * h), 1.0)


def kotak_yolo(gambar, campuran=False, conf=None, saring=True):
    """
    Mendeteksi kotak tiap pisang. Mengembalikan list berisi
    {'bbox': (x, y, w, h), 'conf': keyakinan}, sudah diurutkan seperti
    pembacaan teks: baris atas dulu, lalu kiri ke kanan.

    Bila `campuran` True (ada buah lain yang kuat), kotak yang kurang yakin
    hanya dihitung bila berada di dalam area kotak pisang yang sangat yakin.
    """
    model = muat_model_yolo()
    if model is None:
        return []
    # Gambar pisang murni tidak perlu penyaring warna/MobileNet per kotak:
    # YOLO sudah dilatih pada dataset ini. Ambang rendah dipakai untuk
    # menangkap pisang yang tersembunyi, lalu duplikatnya dibuang di bawah.
    if conf is None:
        batas_conf = (
            KONFIDENSI_YOLO_TAMBAHAN if not saring else KONFIDENSI_YOLO
        )
    else:
        batas_conf = conf
    try:
        hasil = model.predict(
            gambar, conf=batas_conf, iou=IOU_YOLO, verbose=False
        )[0]
    except Exception:
        return []

    tinggi, lebar = gambar.shape[:2]
    baris = max(tinggi * 0.30, 1.0)
    semua = []
    for b in hasil.boxes:
        x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(lebar), x1), min(float(tinggi), y1)
        w, h = x1 - x0, y1 - y0
        if w < lebar * 0.01 or h < tinggi * 0.01:
            continue
        bbox = (int(x0), int(y0), int(w), int(h))
        nilai = nilai_kotak(gambar, bbox)
        # `saring=False` dipakai jalur pisang murni/coklat: kotak yang tampak
        # gelap tetap perlu dipertimbangkan karena warnanya bukan kuning terang.
        if nilai is None or (saring and not nilai["lolos"]):
            continue
        semua.append({
            "bbox": bbox,
            "conf": float(b.conf[0]),
            "pusat_y": (y0 + y1) / 2,
            "peluang": nilai["peluang"],
            "kuning": nilai["kuning"],
            "top_indeks": nilai["top_indeks"],
            "top_peluang": nilai["top_peluang"],
        })

    # Kotak seluruh sisir juga dikenali sebagai "banana"; ia bukan satu buah.
    semua = buang_kotak_sisir(semua, lebar, tinggi)

    if conf is None and not saring:
        kuat = [k for k in semua if k["conf"] >= KONFIDENSI_YOLO]
        lemah = []
        for k in semua:
            if k["conf"] >= KONFIDENSI_YOLO:
                continue
            _, _, w, h = k["bbox"]
            if max(w, h) / max(min(w, h), 1) > 3.0:
                continue
            if w * h < 0.003 * lebar * tinggi:
                continue
            if any(bagian_tertutup(k, induk) >= 0.7 for induk in kuat):
                continue
            lemah.append(k)
        kotak = kuat + lemah
    else:
        kotak = semua

    if campuran:
        patokan = [k for k in kotak if bukti_pisang(k)]
        if patokan:
            kotak = [
                k for k in kotak
                if bukti_pisang(k)
                or any(kotak_di_dalam_patokan(k, p) for p in patokan)
            ]

    kotak.sort(key=lambda k: (int(k["pusat_y"] / baris), k["bbox"][0]))
    return kotak


def rapi_kotak_coklat(gambar, kandidat):
    """
    Memilih kotak pada gambar pisang coklat yang saling menempel. Kotak dengan
    keyakinan tertinggi diambil lebih dulu; kotak berikutnya hanya dipakai
    bila kontur pisangnya tidak terlalu banyak bertumpang tindih.
    """
    if not kandidat:
        return []
    kontur = []
    for k in kandidat:
        m = segmentasi_bentuk(gambar, k["bbox"])
        if m is None:
            m = np.zeros(gambar.shape[:2], np.uint8)
            x, y, w, h = k["bbox"]
            m[y:y + h, x:x + w] = 255
        kontur.append(m)
    terpilih = []
    for k, m in sorted(
        zip(kandidat, kontur), key=lambda pasangan: -pasangan[0]["conf"]
    ):
        bertumpang = False
        for _, lain in terpilih:
            irisan = cv2.countNonZero(cv2.bitwise_and(m, lain))
            gabungan = max(1, cv2.countNonZero(cv2.bitwise_or(m, lain)))
            if irisan / gabungan >= BATAS_NMS_COKLAT:
                bertumpang = True
                break
        if not bertumpang:
            terpilih.append((k, m))
    return [k for k, _ in terpilih]


def kotak_yolo_adaptif(
    gambar, campuran=False, pengenalan=None, mask_pisang=None, persentase=None
):
    """
    Mendeteksi pisang dengan ambang YOLO yang bisa diturunkan bila pengenalan
    global sudah yakin ada pisang, atau bila buah lain mendominasi pengenalan
    global. Hasil penyempurnaan bentuk dipakai untuk membedakan pisang yang
    bertumpang tindih dari duplikasi kotak yang sama.
    """
    indeks1, peluang1 = pengenalan["top"][0] if pengenalan and pengenalan["top"] else (None, 0.0)
    dominan_lain = indeks1 != INDEKS_PISANG and peluang1 >= 0.70
    peluang = pengenalan["peluang_pisang"] if pengenalan else 0.0

    # Gambar pisang murni: percayakan penghitungan pada YOLO yang sudah
    # dilatih dengan anotasi sendiri. Penyaring warna/MobileNet per kotak
    # justru membuang pisang hijau atau yang tertutup sisir lain.
    pisang_murni = (
        not campuran and peluang >= BATAS_GLOBAL_PISANG
    )
    kotak = kotak_yolo(gambar, campuran=campuran, saring=not pisang_murni)
    ambang_diturunkan = False
    ada_kuat_normal = any(bukti_pisang(k) for k in kotak)
    pakai_bentuk = dominan_lain and ada_kuat_normal

    if pakai_bentuk or (not kotak and peluang >= BATAS_GLOBAL_PISANG):
        for ambang_rendah in AMBANG_YOLO_RENDAH:
            kandidat = kotak_yolo(gambar, campuran=campuran, conf=ambang_rendah)
            if any(bukti_pisang(k) for k in kandidat):
                kotak = gabungkan_kotak(kotak, kandidat)
                ambang_diturunkan = True

    if dominan_lain and not (pakai_bentuk or ambang_diturunkan):
        patokan = [k for k in kotak if bukti_pisang(k)]
        if patokan:
            kotak = [
                k for k in kotak
                if bukti_pisang(k)
                or any(kotak_di_dalam_patokan(k, p) for p in patokan)
            ]

    if ambang_diturunkan or pakai_bentuk or campuran:
        for k in kotak:
            mask = segmentasi_bentuk(gambar, k["bbox"])
            if mask is None:
                x, y, w, h = k["bbox"]
                mask = np.zeros(gambar.shape[:2], np.uint8)
                mask[y:y + h, x:x + w] = 255
            k["mask"] = mask
            k["bentuk"] = nilai_bentuk(mask, k["bbox"])
        kotak = rapikan_kontak(kotak, gambar)

    # Sisir pisang coklat yang saling menempel sering hanya menghasilkan satu
    # kotak pada ambang normal. Pada ambang rendah YOLO menemukan beberapa
    # kotak; kontur masing-masing dipakai untuk membuang duplikatnya.
    if (
        mask_pisang is not None
        and persentase is not None
        and not campuran
        and len(kotak) <= 1
        and persentase.get("Hijau", 0.0) < 5.0
        and persentase.get("Cokelat", 0.0) >= 30.0
    ):
        kontur, _ = cv2.findContours(
            mask_pisang, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if len(kontur) == 1:
            kandidat = kotak_yolo(
                gambar, campuran=campuran,
                conf=AMBANG_YOLO_RENDAH[-1], saring=False,
            )
            kandidat = [k for k in kandidat if not buah_lain_kuat(k)]
            if len(kandidat) > len(kotak):
                terpilih = rapi_kotak_coklat(gambar, kandidat)
                if len(terpilih) > len(kotak):
                    kotak = terpilih
    return kotak


def kelompokkan_kotak(kotak, lebar, tinggi):
    """
    Kotak yang saling berdekatan dianggap berasal dari satu sisir.
    Mengembalikan nomor sisir (1, 2, ...) untuk setiap kotak.
    """
    n = len(kotak)
    induk = list(range(n))

    def cari(i):
        while induk[i] != i:
            induk[i] = induk[induk[i]]
            i = induk[i]
        return i

    def gabung(a, b):
        ra, rb = cari(a), cari(b)
        if ra != rb:
            induk[rb] = ra

    margin = 0.03 * max(lebar, tinggi)
    for i in range(n):
        x, y, w, h = kotak[i]["bbox"]
        a = (x - margin, y - margin, x + w + margin, y + h + margin)
        for j in range(i + 1, n):
            x2, y2, w2, h2 = kotak[j]["bbox"]
            b = (x2 - margin, y2 - margin, x2 + w2 + margin, y2 + h2 + margin)
            if (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]):
                gabung(i, j)

    peta = {}
    hasil = []
    for i in range(n):
        akar = cari(i)
        if akar not in peta:
            peta[akar] = len(peta) + 1
        hasil.append(peta[akar])
    return hasil


def pisang_dari_yolo(gambar, hsv, mask_pisang, kotak):
    """Menyusun daftar pisang dari kotak YOLO; HSV tetap menilai warnanya."""
    tinggi, lebar = mask_pisang.shape
    sisir = kelompokkan_kotak(kotak, lebar, tinggi)
    daftar = []
    mask_gabung = np.zeros_like(mask_pisang)

    for i, k in enumerate(kotak):
        x, y, w, h = k["bbox"]
        x1, y1 = min(lebar, x + w), min(tinggi, y + h)
        mask_kotak = np.zeros_like(mask_pisang)
        mask_kotak[y:y1, x:x1] = 255
        mask_bagian = k.get("mask")
        if mask_bagian is None or cv2.countNonZero(mask_bagian) == 0:
            # Tidak ada mask bentuk: potong kotak pada mask warna global.
            mask_bagian = cv2.bitwise_and(mask_kotak, mask_pisang)
            # Kotak YOLO kadang sedikit keluar dari mask warna (pisang sangat
            # gelap/terang). Bila irisan mask kosong, pakai kotaknya apa adanya.
            if cv2.countNonZero(mask_bagian) < 20:
                mask_bagian = mask_kotak
        # Mask untuk perhitungan kematangan per pisang tetap pakai mask utuh
        # (termasuk coklat/hitam pada pisang terlalu matang dan busuk).
        persen_satu, _ = persentase_warna(hsv, mask_bagian)

        kematangan, dominan = klasifikasikan_warna(persen_satu)

        # Mask tampilan mengikuti warna pisang di kotak ini:
        # - kuning/hijau: buang piksel buah lain yang ikut tersedot GrabCut
        #   (jeruk merah, apel, dll.), tetapi tetap simpan bagian hitamnya;
        # - cokelat/hitam: pakai kontur penuh, karena hampir seluruh pisang
        #   berada di H < 18 atau V rendah. Filter lama justru membuangnya
        #   sampai hasilnya tampak hitam dengan beberapa bintik saja.
        if dominan in ("Hijau", "Kuning"):
            rh, rs, rv = cv2.split(hsv)
            if dominan == "Hijau":
                rentang = (rh >= 35) & (rh <= 85)
            else:
                rentang = (rh >= 18) & (rh <= 34)
            warna = (
                (rentang & (rs >= 30) & (rv >= 30))
                | (rv <= AMBANG_GELAP)
                | ((rv <= 90) & (rs <= 70))
            )
            tampilan = cv2.bitwise_and(
                mask_bagian, (warna.astype(np.uint8) * 255)
            )
            n, lab, stt, _ = cv2.connectedComponentsWithStats(tampilan, 8)
            if n > 1:
                idx = 1 + int(np.argmax(stt[1:, cv2.CC_STAT_AREA]))
                tampilan = (lab == idx).astype(np.uint8) * 255
        else:
            tampilan = mask_bagian.copy()
        mask_gabung = cv2.bitwise_or(mask_gabung, tampilan)
        daftar.append({
            "nomor": len(daftar) + 1,
            "objek": sisir[i],
            "bagian": 0,
            "jumlah_bagian": 1,
            "bbox": (x, y, w, h),
            "persentase": persen_satu,
            "dominan": dominan,
            "kematangan": kematangan,
            "luas": cv2.countNonZero(mask_bagian),
            "mask": mask_bagian,
            "keyakinan": k["conf"],
        })
    # Mask untuk tampilan "Hasil segmentasi": gabungan kontur pisang per-kotak.
    # Kotak YOLO hanya untuk pisang dan GrabCut sudah memilih komponen terbesar,
    # sehingga buah lain yang kebetulan masuk kotak tidak ikut disorot.
    if cv2.countNonZero(mask_gabung) == 0:
        mask_gabung = mask_pisang
    return daftar, mask_gabung


def deteksi_pisang(nama_file):
    gambar = cv2.imread(nama_file)

    if gambar is None:
        raise ValueError("Gambar tidak dapat dibaca.")

    # Daftar tahapan proses untuk ditampilkan di GUI.
    # Setiap tahap berisi judul, keterangan, dan citra hasil tahap tersebut.
    langkah = []

    def catat(judul, ket, citra):
        langkah.append({"judul": judul, "ket": ket, "citra": ke_bgr(citra)})

    def perbarui_segmentasi(catatan=""):
        """Samakan tahap 'Hasil segmentasi' dengan hasil akhir yang dipakai GUI."""
        for item in langkah:
            if item["judul"] == "Hasil segmentasi":
                item["citra"] = ke_bgr(hasil_segmentasi)
                item["ket"] = (
                    "bitwise_and citra dengan mask objek: hanya piksel pisang "
                    "yang dipertahankan, latar menjadi hitam. " + catatan
                ).strip()
                break

    # Ukuran disesuaikan tanpa mengubah rasio aspek, jadi gambar potret,
    # persegi, maupun lanskap tidak gepeng.
    tinggi0, lebar0 = gambar.shape[:2]
    skala = UKURAN_MAKS / max(tinggi0, lebar0)
    gambar = cv2.resize(
        gambar,
        (max(1, round(lebar0 * skala)), max(1, round(tinggi0 * skala))),
    )
    catat(
        "Citra asli",
        f"Berkas dibaca dengan cv2.imread ({angka(lebar0, 0)} × {angka(tinggi0, 0)} piksel), "
        f"lalu diubah ukurannya menjadi {gambar.shape[1]} × {gambar.shape[0]} piksel "
        f"dengan rasio aspek tetap (sisi terpanjang {UKURAN_MAKS} piksel).",
        gambar,
    )

    # Pengenalan objek dengan MobileNetV2 (bila modelnya tersedia).
    # Keputusan akhirnya diambil di tahap "Pemeriksaan pisang" di bawah.
    pengenalan = kenali_objek(gambar)

    # Gambar campuran: pisang adalah kelas utama, tapi buah lain juga kuat.
    # Kotak buah lain lalu mudah salah masuk, jadi penyaringannya diperketat.
    campuran_buah = False
    if pengenalan is not None and len(pengenalan["top"]) >= 2:
        indeks1, peluang1 = pengenalan["top"][0]
        _, peluang2 = pengenalan["top"][1]
        campuran_buah = (
            indeks1 == INDEKS_PISANG
            and peluang1 >= BATAS_GLOBAL_PISANG
            and peluang2 >= BATAS_GLOBAL_BUAH_LAIN
        )

    if pengenalan is None:
        catat(
            "Pengenalan objek (dilewati)",
            "Objek tidak dikenali oleh komputer karena terbatas pada model yang digunakan."
            f"({os.path.basename(FILE_MODEL)}), jadi hanya pemeriksaan warna "
            "dan bentuk yang dipakai untuk memastikan objek adalah pisang.",
            gambar,
        )
    else:
        catat(
            "Pengenalan objek (MobileNetV2)",
            "Citra diubah ke 224 × 224 piksel, dinormalisasi, lalu dikenali "
            "MobileNetV2 hanya untuk kelas banana (pisang). Peluang banana: "
            f"{angka(pengenalan['peluang_pisang'] * 100, 1)}%. Kelas buah lain "
            "diabaikan dan tidak dihitung.",
            gambar,
        )

    blur = cv2.GaussianBlur(gambar, (5, 5), 0)
    catat(
        "Gaussian blur",
        "Penghalusan dengan kernel 5 × 5 untuk meredam noise kecil sebelum "
        "thresholding. Perubahannya halus, terlihat pada tepi dan tekstur kulit.",
        blur,
    )

    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    catat(
        "Konversi ke HSV",
        "Citra diubah ke ruang warna HSV dengan cv2.COLOR_BGR2HSV. Ditampilkan "
        "apa adanya, sehingga warnanya tampak tidak natural: H, S, dan V "
        "dibaca sebagai B, G, dan R.",
        hsv,
    )

    # SEGMENTASI OBJEK PISANG (thresholding pada kanal H, S, V)
    # Mengambil objek pisang dan menghilangkan latar putih:
    #   H <= 90  (corak hijau sampai cokelat)
    #   S >= 35  (latar putih hampir tidak berwarna, jadi tersingkir)
    #   V >= 30  (bukan piksel yang terlalu gelap)
    h, s, v = cv2.split(hsv)
    catat(
        "Kanal H (Hue)",
        "Corak warna, bernilai 0 sampai 179, ditampilkan sebagai tingkat "
        "keabuan. Cokelat, kuning, dan hijau berada pada nilai rendah sampai menengah.",
        (h.astype(np.float32) * 255 / 179).astype(np.uint8),
    )
    catat(
        "Kanal S (Saturation)",
        "Kejenuhan warna, bernilai 0 sampai 255. Kulit pisang terang karena "
        "warnanya pekat, sedangkan latar putih gelap karena hampir tidak berwarna.",
        s,
    )
    catat(
        "Kanal V (Value)",
        "Kecerahan, bernilai 0 sampai 255. Bintik, pangkal, dan bagian pisang "
        "yang menghitam bernilai rendah (gelap).",
        v,
    )

    mask_h = ambang(h, 90, cv2.THRESH_BINARY_INV)
    mask_s = ambang(s, 34, cv2.THRESH_BINARY)
    mask_v = ambang(v, 29, cv2.THRESH_BINARY)
    catat(
        "Threshold kanal H",
        "THRESH_BINARY_INV dengan batas 90: piksel dengan H ≤ 90 (corak hijau "
        "sampai cokelat) menjadi putih. " + info_mask(mask_h),
        mask_h,
    )
    catat(
        "Threshold kanal S",
        "THRESH_BINARY dengan batas 34: piksel dengan S ≥ 35 menjadi putih. "
        "Latar putih yang hampir tidak berwarna tersingkir. " + info_mask(mask_s),
        mask_s,
    )
    catat(
        "Threshold kanal V",
        "THRESH_BINARY dengan batas 29: piksel dengan V ≥ 30 menjadi putih. "
        "Membuang piksel yang terlalu gelap. " + info_mask(mask_v),
        mask_v,
    )

    mask_pisang = cv2.bitwise_and(cv2.bitwise_and(mask_h, mask_s), mask_v)
    catat(
        "Gabungan H, S, dan V",
        "bitwise_and ketiga mask: sebuah piksel harus memenuhi syarat H, S, "
        "dan V sekaligus. " + info_mask(mask_pisang),
        mask_pisang,
    )

    # Piksel gelap hampir tidak berwarna (saturasi rendah), jadi lolos dari
    # batas S di atas. Pisang busuk didominasi piksel seperti ini, maka
    # piksel gelap (V <= AMBANG_GELAP) ikut dimasukkan ke objek.
    mask_gelap = ambang(v, AMBANG_GELAP, cv2.THRESH_BINARY_INV)
    catat(
        "Mask piksel gelap",
        f"THRESH_BINARY_INV dengan batas {AMBANG_GELAP}: piksel dengan "
        f"V ≤ {AMBANG_GELAP} dianggap hitam. Piksel ini hampir tidak berwarna "
        "sehingga lolos dari batas S, padahal bagian dari pisang yang "
        "menghitam. " + info_mask(mask_gelap),
        mask_gelap,
    )
    mask_pisang = cv2.bitwise_or(mask_pisang, mask_gelap)
    catat(
        "Gabungan dengan piksel gelap",
        "bitwise_or antara mask warna dan mask piksel gelap. " + info_mask(mask_pisang),
        mask_pisang,
    )

    # Menghilangkan noise kecil, lalu menutup celah kecil pada objek
    kernel_kecil = np.ones((3, 3), np.uint8)
    kernel_sedang = np.ones((7, 7), np.uint8)
    mask_pisang = cv2.morphologyEx(mask_pisang, cv2.MORPH_OPEN, kernel_kecil)
    catat(
        "Morfologi opening",
        "Opening dengan kernel 3 × 3 (erosi lalu dilasi) menghapus noise "
        "berupa titik putih kecil. " + info_mask(mask_pisang),
        mask_pisang,
    )
    mask_pisang = cv2.morphologyEx(mask_pisang, cv2.MORPH_CLOSE, kernel_sedang)
    catat(
        "Morfologi closing",
        "Closing dengan kernel 7 × 7 (dilasi lalu erosi) menutup celah dan "
        "lubang kecil di dalam objek. " + info_mask(mask_pisang),
        mask_pisang,
    )

    # Mencari kontur objek
    kontur, _ = cv2.findContours(
        mask_pisang, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not kontur:
        raise BukanPisang(
            "Tidak ditemukan area berwarna pisang pada gambar.", gambar, langkah
        )

    # Mengambil kontur terbesar
    kontur_terbesar = max(kontur, key=cv2.contourArea)

    tinggi, lebar = mask_pisang.shape
    if cv2.contourArea(kontur_terbesar) < tinggi * lebar * 0.05:
        raise BukanPisang(
            "Objek berwarna pisang terlalu kecil atau tidak terdeteksi.",
            gambar, langkah,
        )

    # Semua kontur yang cukup besar dianggap satu pisang. Kontur kecil
    # (bintik, noise) dibuang, dan kontur tambahan harus punya warna pisang
    # yang wajar agar latar berwarna serupa tidak ikut terhitung.
    luas_min = tinggi * lebar * BATAS_LUAS_OBJEK / 100.0
    kandidat = []
    for k in kontur:
        if cv2.contourArea(k) < luas_min:
            continue
        if k is not kontur_terbesar:
            persen_k, _ = persentase_warna(
                hsv, mask_dari_kontur(k, mask_pisang.shape)
            )
            if sum(persen_k.values()) < 60.0:
                continue
        kandidat.append(k)

    # Urutan baca: baris atas dulu, lalu kiri ke kanan di baris yang sama.
    baris_gambar = max(gambar.shape[0] * 0.30, 1.0)

    def urutan_baca(k):
        x, y, w, h = cv2.boundingRect(k)
        return int(y / baris_gambar), x

    kandidat.sort(key=urutan_baca)

    gambar_kontur = gambar.copy()
    cv2.drawContours(gambar_kontur, kandidat, -1, (0, 255, 0), 2)
    catat(
        "Pencarian kontur",
        f"cv2.findContours menemukan {len(kontur)} kontur. Hanya "
        f"{len(kandidat)} kontur pisang yang diberi tanda hijau. Kontur objek "
        "lain tidak ditandai dan tidak ikut dihitung.",
        gambar_kontur,
    )

    # Mask gabungan semua pisang yang terdeteksi
    mask_objek = np.zeros_like(mask_pisang)
    for k in kandidat:
        cv2.drawContours(
            mask_objek, [k], -1, 255, thickness=cv2.FILLED
        )

    # Menghitung total piksel objek
    total_piksel = cv2.countNonZero(mask_objek)

    if total_piksel == 0:
        raise ValueError("Area objek pisang kosong.")

    catat(
        "Mask objek pisang",
        f"{len(kandidat)} kontur pisang diisi penuh (cv2.FILLED) menjadi mask "
        f"objek. Total piksel objek: {angka(total_piksel, 0)} "
        f"({angka(total_piksel / mask_objek.size * 100, 1)}% dari citra).",
        mask_objek,
    )

    # Hasil segmentasi
    hasil_segmentasi = cv2.bitwise_and(gambar, gambar, mask=mask_objek)
    catat(
        "Hasil segmentasi",
        "bitwise_and citra dengan mask objek: hanya piksel pisang yang "
        "dipertahankan, latar menjadi hitam.",
        hasil_segmentasi,
    )

    # Persentase warna dihitung pada gabungan seluruh objek pisang untuk
    # jalur warna, warna penentu, dan penjelasan warna. Status kematangan
    # tetap diambil dari penilaian tiap pisang satu per satu.
    persentase, peta_warna = persentase_warna(hsv, mask_objek)

    for warna, daftar in RENTANG_WARNA.items():
        jumlah = cv2.countNonZero(peta_warna[warna])
        rentang_teks = " atau ".join(
            f"H {bawah[0]}-{atas[0]}, S {bawah[1]}-{atas[1]}, "
            f"V {bawah[2]}-{atas[2]}"
            for bawah, atas in daftar
        )
        catat(
            f"Warna {warna}",
            f"cv2.inRange dengan rentang {rentang_teks}, dibatasi pada objek. "
            f"Piksel {warna.lower()}: {angka(jumlah, 0)} "
            f"({angka(persentase[warna], 1)}% dari objek).",
            cv2.bitwise_and(gambar, gambar, mask=peta_warna[warna]),
        )

    # Pemeriksaan: apakah objek ini benar-benar pisang?
    alasan, ringkasan, aspek = periksa_pisang(
        kontur_terbesar, mask_objek, persentase
    )
    pisang, alasan_tolak = putuskan_pisang(
        pengenalan, alasan, persentase["Hitam"], aspek
    )
    ringkasan_periksa = ("Lolos. " if pisang else "Ditolak. ") + ringkasan
    if (
        pisang
        and pengenalan is not None
        and pengenalan["peluang_pisang"] < AMBANG_PELUANG
        and persentase["Hitam"] >= BATAS_GELAP_PISANG
    ):
        ringkasan_periksa += (
            " Model kurang yakin karena pisang berwarna hitam, tetapi hitam "
            "mendominasi dan bentuknya memanjang, jadi objek tetap diterima "
            "sebagai pisang busuk."
        )

    # Sisir hijau yang belum matang sering dikenali sebagai terong atau tanaman
    # lain. Bila bentuk dan warna sudah lolos, model yang ragu tidak boleh
    # membatalkan sisir yang nyata: hijau + kuning dan terpecah jadi beberapa
    # pisang. Benda hijau tunggal (terong, timun) tetap ditolak karena tidak
    # terpecah menjadi sisir.
    if (
        not pisang
        and pengenalan is not None
        and pengenalan["peluang_pisang"] < AMBANG_TOLAK
        and not alasan
        and persentase["Hijau"] >= BATAS_HIJAU_MODEL_RAGU
        and persentase["Kuning"] >= BATAS_KUNING_MODEL_RAGU
    ):
        mask_terbesar = mask_dari_kontur(kontur_terbesar, mask_pisang.shape)
        if len(pisah_sisir(gambar, hsv, mask_terbesar)) >= BATAS_SISIR_MODEL_RAGU:
            pisang = True
            alasan_tolak = ""
            ringkasan_periksa = (
                "Lolos. Model kurang yakin, tetapi warna hijau/kuning dan "
                "objek yang terpecah menjadi beberapa pisang menunjukkan ini "
                "sisir pisang. " + ringkasan
            )

    # YOLO dijalankan sebelum keputusan akhir. Pengenalan global bisa salah
    # ketika gambar berisi beberapa macam buah; bukti pisang yang sangat yakin
    # pada level kotak harus bisa membatalkan penolakan tersebut.
    kotak = kotak_yolo_adaptif(
        gambar, campuran=campuran_buah, pengenalan=pengenalan,
        mask_pisang=mask_pisang, persentase=persentase,
    )
    if not pisang and any(bukti_pisang(k) for k in kotak):
        pisang = True
        alasan_tolak = ""
        ringkasan_periksa = (
            "Lolos. Pengenalan global ragu karena ada buah lain, tetapi YOLO "
            "menemukan kotak yang sangat yakin sebagai pisang. " + ringkasan
        )

    catat("Pemeriksaan pisang", ringkasan_periksa, gambar_kontur)
    if not pisang:
        raise BukanPisang(alasan_tolak, gambar, langkah)

    # Jumlah pisang dihitung oleh YOLO yang sudah di-fine-tune dengan anotasi
    # sendiri. Bila model tidak tersedia atau gagal, pemisahan klasik dipakai.
    if kotak:
        daftar_pisang, mask_objek = pisang_dari_yolo(
            gambar, hsv, mask_pisang, kotak
        )
        banyak_sisir = 0
        tambahan_lanjutan = 0
        persentase, peta_warna = persentase_warna(hsv, mask_objek)
        hasil_segmentasi = cv2.bitwise_and(gambar, gambar, mask=mask_objek)

        # Satu pisang kuning yang sangat yakin kadang hanya terkena sebagian
        # kotak YOLO, sehingga segmentasinya hanya menampilkan ujungnya. Bila
        # mask kotak jauh lebih kecil daripada mask warna global, pakai kontur
        # pisang utuh supaya seluruh buah tampil.
        if (
            len(daftar_pisang) == 1
            and not campuran_buah
            and pengenalan is not None
            and pengenalan["peluang_pisang"] >= 0.90
            and persentase["Kuning"] >= 90.0
            and persentase["Cokelat"] < 5.0
        ):
            n, lab, stt, _ = cv2.connectedComponentsWithStats(mask_pisang, 8)
            if n > 1:
                indeks = 1 + int(np.argmax(stt[1:, cv2.CC_STAT_AREA]))
                mask_utuh = (lab == indeks).astype(np.uint8) * 255
            else:
                mask_utuh = mask_pisang.copy()
            if cv2.countNonZero(mask_utuh) > 2 * max(1, cv2.countNonZero(mask_objek)):
                mask_objek = mask_utuh
                yy, xx = np.nonzero(mask_utuh)
                daftar_pisang[0]["bbox"] = (
                    int(xx.min()), int(yy.min()),
                    int(xx.max() - xx.min() + 1),
                    int(yy.max() - yy.min() + 1),
                )
                daftar_pisang[0]["mask"] = mask_utuh
                daftar_pisang[0]["luas"] = cv2.countNonZero(mask_utuh)
                persen_satu, _ = persentase_warna(hsv, mask_utuh)
                kelas_satu, dominan_satu = klasifikasikan_warna(persen_satu)
                daftar_pisang[0]["persentase"] = persen_satu
                daftar_pisang[0]["dominan"] = dominan_satu
                daftar_pisang[0]["kematangan"] = kelas_satu
                persentase, peta_warna = persentase_warna(hsv, mask_objek)
                hasil_segmentasi = cv2.bitwise_and(gambar, gambar, mask=mask_objek)

        perbarui_segmentasi(
            "Mask akhir diambil dari kontur tiap kotak YOLO, sehingga gambar "
            "tahap ini sama dengan hasil segmentasi di halaman utama."
        )
        conf = ", ".join(f"{k['conf']:.2f}" for k in kotak[:6])
        ambang_pakai = min((k["conf"] for k in kotak), default=KONFIDENSI_YOLO)
        bentuk_aktif = any("mask" in k for k in kotak)
        catat(
            "Deteksi YOLO",
            f"Model {NAMA_MODEL_YOLO} menemukan {len(kotak)} kotak pisang "
            f"(confidence terendah {ambang_pakai:.2f} dari ambang "
            f"{KONFIDENSI_YOLO_TAMBAHAN:.2f}, NMS IoU {IOU_YOLO:.2f}). "
            f"Keyakinan beberapa kotak: {conf}. Kotak seluruh sisir dan kotak "
            "buah lain tidak dihitung sebagai satu pisang. "
            + (
                "Tiap kotak disempurnakan dengan GrabCut menjadi kontur yang "
                "mengikuti bentuk pisang; kotak tipis hanya penunjuk. "
                if bentuk_aktif else ""
            )
            + (
                "Karena gambar berisi buah campuran, hanya pisang yang sangat "
                "yakin dan yang konturnya beririsan dengannya yang dihitung. "
                if campuran_buah else ""
            )
            + "Setiap pisang dinilai kematangannya sendiri dengan HSV.",
            tandai_pisang(gambar, daftar_pisang),
        )
    else:
        # Warna dan kematangan dihitung untuk setiap pisang satu per satu.
        # Kontur besar yang ternyata satu sisir dipecah dulu menjadi beberapa
        # bagian, sehingga tiap pisang di dalam satu sisir dinilai sendiri.
        daftar_pisang = []
        banyak_sisir = 0
        tambahan_lanjutan = 0
        for nomor_objek, kontur_objek in enumerate(kandidat, 1):
            mask_satu = mask_dari_kontur(kontur_objek, mask_pisang.shape)
            porsi = cv2.countNonZero(mask_satu) / float(mask_satu.size)
            if porsi >= BATAS_SISIR_LUAS:
                bagian_sisir = pisah_sisir(gambar, hsv, mask_satu)
                if len(bagian_sisir) > 1:
                    bagian_awal = len(bagian_sisir)
                    bagian_sisir = perbaiki_sisir_besar(gambar, hsv, bagian_sisir)
                    tambahan_lanjutan += max(0, len(bagian_sisir) - bagian_awal)
            else:
                bagian_sisir = [mask_satu]
            if len(bagian_sisir) > 1:
                banyak_sisir += 1
            for bagian_ke, mask_bagian in enumerate(bagian_sisir, 1):
                persen_satu, _ = persentase_warna(hsv, mask_bagian)
                kematangan_satu, dominan_satu = klasifikasikan_warna(persen_satu)
                daftar_pisang.append({
                    "nomor": len(daftar_pisang) + 1,
                    "objek": nomor_objek,
                    "bagian": bagian_ke if len(bagian_sisir) > 1 else 0,
                    "jumlah_bagian": len(bagian_sisir),
                    "bbox": cv2.boundingRect(mask_bagian),
                    "persentase": persen_satu,
                    "dominan": dominan_satu,
                    "kematangan": kematangan_satu,
                    "luas": cv2.countNonZero(mask_bagian),
                    "mask": mask_bagian,
                })

    gambar_tanda = tandai_pisang(gambar, daftar_pisang)
    if banyak_sisir:
        catat(
            "Pemisahan sisir",
            f"{banyak_sisir} objek besar ternyata satu sisir. Lembah gelap "
            "antar-pisang (black-hat) dipakai sebagai batas, lalu watershed"
            + (" dan pemisahan lanjutan" if tambahan_lanjutan else "")
            + f" memisahkannya menjadi {len(daftar_pisang)} pisang yang dihitung "
            f"satu per satu. {ringkas_sisir(daftar_pisang)}.",
            gambar_tanda,
        )

    rincian = []
    for objek in daftar_pisang:
        teks = (
            f"Pisang {objek['nomor']}: {objek['kematangan']} "
            f"(warna penentu {objek['dominan'].lower()}, "
            f"{angka(objek['persentase'][objek['dominan']], 1)}% dari pisang ini, "
            f"luas {angka(objek['luas'] / mask_objek.size * 100, 1)}% citra"
        )
        if objek["jumlah_bagian"] > 1:
            teks += (
                f", bagian {objek['bagian']} dari {objek['jumlah_bagian']} "
                f"pada sisir {objek['objek']}"
            )
        rincian.append(teks + ").")
    catat(
        "Rincian tiap pisang",
        f"{len(daftar_pisang)} pisang terdeteksi. Setiap pisang dihitung "
        "warnanya sendiri, lalu dinilai kematangannya. " + " ".join(rincian),
        gambar_tanda,
    )

    # Status akhir diambil dari kematangan tiap pisang, bukan dari warna
    # gabungan. Homogen -> "Semua matang"; campuran -> jumlah per kelas.
    warna_dominan = max(persentase, key=persentase.get)
    kematangan, _, kelas_seragam = status_kematangan(daftar_pisang)
    status_teks = f"Status: {kematangan}."
    if kelas_seragam:
        warna_dominan = PENENTU_KELAS.get(kelas_seragam, warna_dominan)
        if len(daftar_pisang) == 1:
            status_teks = (
                penjelasan_warna(persentase, warna_dominan) + " " + status_teks
            )
        catat(
            "Klasifikasi kematangan",
            status_teks + " Aturan: hijau = belum matang, kuning = matang, "
            "cokelat = terlalu matang, hitam = busuk.",
            hasil_segmentasi if len(daftar_pisang) == 1 else gambar_tanda,
        )
    else:
        catat(
            "Klasifikasi per pisang",
            status_teks + " Aturan: hijau = belum matang, kuning = matang, "
            "cokelat = terlalu matang, hitam = busuk.",
            gambar_tanda,
        )

    return (
        gambar, hasil_segmentasi, persentase, warna_dominan, kematangan,
        mask_objek > 0, langkah, daftar_pisang, gambar_tanda,
    )


# ==========================================================
# 2. INFORMASI DETAIL CITRA (SEBELUM DAN SESUDAH ANALISIS)
#    Hanya membaca hasil deteksi_pisang(), tidak mengubahnya.
# ==========================================================

def angka(x, d=2):
    """Format Indonesia: titik untuk ribuan, koma untuk desimal."""
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def format_ukuran(n):
    for satuan in ("B", "KB", "MB"):
        if n < 1024:
            return f"{angka(n, 0 if satuan == 'B' else 1)} {satuan}"
        n /= 1024
    return f"{angka(n, 1)} GB"


def bagian(judul, *isi):
    return "\n".join([judul, "-" * len(judul), *isi])


def kv(label, nilai):
    return f"{label:<20}: {nilai}"


def tabel_statistik(citra, kanal):
    baris = ["  kanal   min   maks   rata-rata   simpang baku"]
    for i, nama in enumerate(kanal):
        k = citra[:, :, i]
        baris.append(
            f"  {nama:<5} {int(k.min()):5d} {int(k.max()):6d} "
            f"{k.mean():11.2f} {k.std():14.2f}".replace(".", ",")
        )
    return "\n".join(baris)


def potong(citra, cx, cy, ukuran=5):
    """Cuplikan matriks ukuran x ukuran di sekitar titik (cx, cy)."""
    h, w = citra.shape[:2]
    u = min(ukuran, h, w)
    x0 = int(np.clip(cx - u // 2, 0, w - u))
    y0 = int(np.clip(cy - u // 2, 0, h - u))
    return citra[y0:y0 + u, x0:x0 + u], x0, y0


def blok_matriks(cuplikan, kanal):
    baris = []
    for i, nama in enumerate(kanal):
        baris.append(f"  Kanal {nama}")
        baris += [
            "    " + "  ".join(f"{int(v):3d}" for v in b)
            for b in cuplikan[:, :, i]
        ]
        baris.append("")
    return "\n".join(baris).rstrip()


def histogram_objek(hsv, mask):
    """
    Histogram kanal H (180 bin), S (256 bin), dan V (256 bin) dengan
    cv2.calcHist, hanya dihitung pada piksel objek pisang.
    """
    mask8 = mask.astype(np.uint8) * 255
    return {
        "H": cv2.calcHist([hsv], [0], mask8, [180], [0, 180]).flatten(),
        "S": cv2.calcHist([hsv], [1], mask8, [256], [0, 256]).flatten(),
        "V": cv2.calcHist([hsv], [2], mask8, [256], [0, 256]).flatten(),
    }


def ringkas_histogram(hist, n_obj):
    """Baris teks ringkasan histogram: modus dan beberapa persentase."""
    h, s, v = hist["H"], hist["S"], hist["V"]
    n = max(n_obj, 1)
    return [
        "Dihitung dengan cv2.calcHist, hanya pada piksel objek.",
        kv("Modus H", f"{int(h.argmax())}  ({angka(h.max(), 0)} piksel)"),
        kv("Modus S", f"{int(s.argmax())}  ({angka(s.max(), 0)} piksel)"),
        kv("Modus V", f"{int(v.argmax())}  ({angka(v.max(), 0)} piksel)"),
        kv("Piksel H 35-85", f"{angka(h[35:86].sum() / n * 100)}%  (rentang hijau)"),
        kv("Piksel H 18-34", f"{angka(h[18:35].sum() / n * 100)}%  (rentang kuning)"),
        kv("Piksel H 2-17", f"{angka(h[2:18].sum() / n * 100)}%  (rentang cokelat)"),
        kv("Piksel V <= %d" % AMBANG_GELAP, f"{angka(v[:AMBANG_GELAP + 1].sum() / n * 100)}%  (hitam pekat)"),
        kv(
            "Piksel V <= %d" % BATAS_HITAM_V,
            f"{angka(v[:BATAS_HITAM_V + 1].sum() / n * 100)}%  "
            f"(termasuk hitam pudar S <= {BATAS_HITAM_S})",
        ),
    ]


def info_citra(
    nama_file, gambar, segmentasi, mask, persentase, dominan, kematangan,
    daftar=None,
):
    """Mengembalikan (teks_sebelum, teks_sesudah, histogram)."""
    asli = cv2.imread(nama_file)          # citra mentah, sebelum diubah ukuran
    h0, w0, c0 = asli.shape
    h1, w1 = gambar.shape[:2]

    blur = cv2.GaussianBlur(gambar, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    hist = histogram_objek(hsv, mask)

    ys, xs = np.nonzero(mask)
    n_obj, n_all = int(mask.sum()), h1 * w1

    if n_obj:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cx, cy = int(xs.mean()), int(ys.mean())
        rata_bgr, rata_hsv = gambar[mask].mean(axis=0), hsv[mask].mean(axis=0)
    else:
        cx, cy = w1 // 2, h1 // 2
        x0 = x1 = cx
        y0 = y1 = cy
        rata_bgr = rata_hsv = np.zeros(3)

    # ---------- Sebelum analisis ----------
    cup0, ax, ay = potong(asli, cx * w0 // w1, cy * h0 // h1)
    sebelum = "\n\n".join([
        bagian(
            "Citra asli (belum diproses)",
            kv("Berkas", os.path.basename(nama_file)),
            kv("Ukuran berkas", format_ukuran(os.path.getsize(nama_file))),
            kv("Dimensi", f"{angka(w0, 0)} × {angka(h0, 0)} piksel (lebar × tinggi)"),
            kv("Bentuk matriks", f"({h0}, {w0}, {c0})  [tinggi, lebar, kanal]"),
            kv("Kanal", f"{c0}  (B, G, R)"),
            kv("Tipe data", asli.dtype),
            kv("Rasio aspek", angka(w0 / h0)),
            kv("Jumlah piksel", angka(h0 * w0, 0)),
            kv("Jumlah elemen", angka(asli.size, 0)),
            kv("Memori matriks", format_ukuran(asli.nbytes)),
        ),
        bagian("Statistik per kanal", tabel_statistik(asli, "BGR")),
        bagian(
            f"Cuplikan matriks {cup0.shape[0]}×{cup0.shape[1]} dari titik ({ax}, {ay})",
            "Diambil di sekitar pusat pisang pada citra asli.", "",
            blok_matriks(cup0, "BGR"),
        ),
    ])

    # ---------- Sesudah analisis ----------
    selisih_blur = np.abs(gambar.astype(np.int16) - blur.astype(np.int16)).mean()

    komposisi, terklasifikasi = [], 0
    for warna, nilai in persentase.items():
        n = int(round(nilai / 100 * n_obj))
        terklasifikasi += n
        komposisi.append(kv(warna, f"{angka(n, 0):>9} piksel  {angka(nilai):>7}%"))
    komposisi.append(kv(
        "Lainnya",
        f"{angka(max(0, n_obj - terklasifikasi), 0):>9} piksel  "
        f"{angka(max(0.0, 100 - sum(persentase.values()))):>7}%",
    ))

    banding = [
        "Sebelum: seluruh citra asli.  Sesudah: hanya piksel objek.",
        "  kanal   sebelum   sesudah   selisih",
    ]
    for i, k in enumerate("BGR"):
        a, b = asli[:, :, i].mean(), rata_bgr[i]
        banding.append(f"  {k:<5} {a:8.2f} {b:9.2f} {b - a:+9.2f}".replace(".", ","))

    cup1, bx, by = potong(gambar, cx, cy)
    cup_hsv, _, _ = potong(hsv, cx, cy)
    cup_seg, _, _ = potong(segmentasi, cx, cy)

    klasifikasi_baris = [kv("Klasifikasi", kematangan)] if kematangan else []

    # Jumlah pisang ikut tampil di detail, bukan hanya di status utama.
    daftar = daftar or []
    sisir = daftar_sisir(daftar)
    rincian_pisang = [kv("Pisang terdeteksi", angka(len(daftar), 0))]
    if sisir:
        rincian_pisang += [
            kv("Sisir terdeteksi", angka(len(sisir), 0)),
            kv("Isi tiap sisir", ringkas_sisir(daftar)),
        ]
    for objek in daftar:
        persen = objek["persentase"]
        rincian_pisang.append(
            f"Pisang {objek['nomor']}: {objek['kematangan']} "
            f"(warna penentu {objek['dominan'].lower()}, "
            f"{angka(persen[objek['dominan']], 1)}% dari buah ini)"
        )
    if not daftar:
        rincian_pisang.append("Tidak ada pisang terdeteksi.")

    sesudah = "\n\n".join([
        bagian(
            "1. Pengubahan ukuran",
            kv("Dimensi", f"{w0} × {h0}  menjadi  {w1} × {h1} piksel"),
            kv("Faktor skala", f"x {angka(w1 / w0, 3)},  y {angka(h1 / h0, 3)}"),
            kv("Bentuk matriks", gambar.shape),
        ),
        bagian(
            "2. Gaussian blur",
            kv("Kernel", "5 × 5, sigma otomatis"),
            kv("Selisih rata-rata", f"{angka(selisih_blur)} tingkat keabuan per elemen"),
        ),
        bagian(
            "3. Konversi ke HSV",
            "Rentang OpenCV: H 0 sampai 179, S dan V 0 sampai 255.",
            tabel_statistik(hsv, "HSV"),
        ),
        bagian(
            "4. Segmentasi objek pisang",
            kv("Metode", "cv2.threshold pada kanal H, S, V"),
            kv("Piksel objek", f"{angka(n_obj, 0)}  ({angka(n_obj / n_all * 100)}% dari citra)"),
            kv("Piksel latar", f"{angka(n_all - n_obj, 0)}  ({angka((n_all - n_obj) / n_all * 100)}%)"),
            kv("Kotak pembatas", f"({x0}, {y0}) sampai ({x1}, {y1})"),
            kv("Ukuran kotak", f"{x1 - x0 + 1} × {y1 - y0 + 1} piksel"),
            kv("Titik pusat", f"({cx}, {cy})"),
            kv("Rata-rata B, G, R", ", ".join(angka(x) for x in rata_bgr)),
            kv("Rata-rata H, S, V", ", ".join(angka(x) for x in rata_hsv)),
        ),
        bagian(
            "5. Komposisi warna pada objek", *komposisi,
            "Jumlah piksel dihitung dari persentase.", "",
            kv("Warna penentu", dominan),
            *klasifikasi_baris,
        ),
        bagian("6. Rata-rata nilai sebelum dan sesudah segmentasi", *banding),
        bagian(
            f"7. Cuplikan matriks {cup1.shape[0]}×{cup1.shape[1]} dari titik ({bx}, {by})",
            "Titik yang sama pada tiga tahap. Nilai 0 pada hasil segmentasi adalah latar.", "",
            "Citra yang diubah ukuran (B, G, R)", blok_matriks(cup1, "BGR"), "",
            "Citra HSV (H, S, V)", blok_matriks(cup_hsv, "HSV"), "",
            "Hasil segmentasi (B, G, R)", blok_matriks(cup_seg, "BGR"),
        ),
        bagian("8. Histogram kanal HSV pada objek", *ringkas_histogram(hist, n_obj)),
        bagian("9. Jumlah dan rincian pisang", *rincian_pisang),
    ])

    return sebelum, sesudah, hist


# ==========================================================
# 3. DESAIN
#    Antarmuka netral: satu-satunya warna adalah warna data.
#    Panggung foto gelap karena hasil segmentasi berlatar hitam.
# ==========================================================

INK, MUTED, GARIS = "#1C2124", "#5F6A71", "#D3D8DA"
PANEL, STAGE, STAGE_TEKS = "#F2F4F3", "#1E2225", "#8E989E"

WARNA_DATA = {
    "Hijau": "#7FA83A",
    "Kuning": "#EFC31A",
    "Cokelat": "#7B4A24",
    "Hitam": "#2A2522",
}
WARNA_LAINNYA = "#D9DDDE"

PESAN_AWAL = "Mendukung berkas JPG, PNG, dan BMP."
TEKS_KOSONG = "Buka foto pisang untuk melihat tingkat kematangannya."

STYLE = Template("""
QMainWindow, QDialog { background: $PANEL; }
QFrame#stage { background: $STAGE; }
QFrame#panel { background: $PANEL; border-left: 1px solid $GARIS; }

QLabel#area { color: $STAGE_TEKS; font-size: 13px; background: transparent; }
QLabel#area[kosong="true"] { border: 1px solid #343A3E; }
QLabel#caption { color: $STAGE_TEKS; font-size: 12px; }

QLabel#judulLangkah { color: #F2F4F3; font-size: 18px; font-weight: 700; }
QLabel#ketLangkah { color: #AEB7BC; font-size: 13px; }
QListWidget#daftar {
    background: $STAGE; border: none; outline: 0;
    color: #C3CBD0; font-size: 12px;
}
QListWidget#daftar::item { padding: 5px 6px; border-radius: 4px; }
QListWidget#daftar::item:hover { background: #2A3034; }
QListWidget#daftar::item:selected { background: #394146; color: white; }
QListWidget#daftar QScrollBar:vertical { background: $STAGE; width: 10px; }
QListWidget#daftar QScrollBar::handle:vertical {
    background: #3D454A; border-radius: 4px; min-height: 24px;
}
QListWidget#daftar QScrollBar::add-line:vertical,
QListWidget#daftar QScrollBar::sub-line:vertical { height: 0; }

QLabel#verdict { color: $INK; font-size: 30px; font-weight: 700; }
QLabel#keterangan { color: $MUTED; font-size: 13px; }
QLabel#namaWarna, QLabel#nilaiWarna { color: $INK; font-size: 13px; }
QLabel[tebal="true"] { font-weight: 700; }

QLabel#judulSimpan { color: $INK; font-size: 18px; font-weight: 700; }
QCheckBox { color: $INK; font-size: 13px; spacing: 8px; }
QLineEdit {
    background: #FBFCFB; color: $INK; border: 1px solid $GARIS;
    border-radius: 3px; padding: 7px 9px; font-size: 13px;
    selection-background-color: #F6E39A; selection-color: $INK;
}
QLineEdit:focus { border-color: #4A7BD0; }

QPushButton#utama, QPushButton#sekunder {
    border-radius: 4px; padding: 10px 16px; min-height: 20px;
    font-size: 13px; font-weight: 600;
}
QPushButton#utama { background: $INK; color: white; border: 2px solid $INK; }
QPushButton#utama:hover { background: #343C41; border-color: #343C41; }
QPushButton#utama:pressed { background: #0F1214; border-color: #0F1214; }
QPushButton#sekunder {
    background: transparent; color: $INK; border: 2px solid #C4CACC;
}
QPushButton#sekunder:hover { background: #E6E9E8; }
QPushButton#sekunder:pressed { background: #D9DDDC; }
QPushButton#sekunder:disabled { color: #A3ACB1; border-color: #DEE2E3; }
QPushButton:focus { border-color: #4A7BD0; }

QTabWidget::pane { border: none; }
QTabBar::tab {
    padding: 8px 14px; margin-right: 6px; color: $MUTED; font-size: 13px;
    border-bottom: 2px solid transparent;
}
QTabBar::tab:hover:!selected { color: $INK; }
QTabBar::tab:selected {
    color: $INK; font-weight: 600; border-bottom: 2px solid $INK;
}
QPlainTextEdit#detail {
    background: #FBFCFB; color: $INK; border: 1px solid $GARIS; padding: 10px;
    selection-background-color: #F6E39A; selection-color: $INK;
}

QStatusBar {
    background: $PANEL; color: $MUTED; font-size: 12px;
    border-top: 1px solid $GARIS;
}
QStatusBar::item { border: none; }
""").substitute(
    INK=INK, MUTED=MUTED, GARIS=GARIS, PANEL=PANEL,
    STAGE=STAGE, STAGE_TEKS=STAGE_TEKS,
)


def set_prop(widget, nama, nilai):
    widget.setProperty(nama, nilai)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def numpy_ke_pixmap(bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    return QPixmap.fromImage(
        QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    )


def label(teks="", nama=None, wrap=False, rata=None):
    lb = QLabel(teks)
    if nama:
        lb.setObjectName(nama)
    lb.setWordWrap(wrap)
    if rata:
        lb.setAlignment(rata)
    return lb


def tombol(teks, nama, fungsi, pintasan=None):
    tb = QPushButton(teks)
    tb.setObjectName(nama)
    tb.setCursor(Qt.PointingHandCursor)
    tb.clicked.connect(fungsi)
    if pintasan:
        tb.setShortcut(pintasan)
    return tb


# ==========================================================
# FITUR SIMPAN HASIL
# ==========================================================

def folder_awal_simpan():
    """Folder awal untuk dialog simpan: Pictures bila ada, jika tidak home."""
    gambar = os.path.join(os.path.expanduser("~"), "Pictures")
    return gambar if os.path.isdir(gambar) else os.path.expanduser("~")


def nama_aman(teks):
    """Bersihkan teks agar aman dipakai sebagai bagian nama berkas."""
    aman = "".join(
        "_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in str(teks)
    )
    aman = aman.strip().rstrip(".").strip()
    return aman or "hasil"


def hex_ke_bgr(kode):
    kode = kode.lstrip("#")
    r, g, b = (int(kode[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def simpan_citra(nama, bgr):
    """
    Menyimpan citra BGR dengan cv2.imencode lalu menulis byte-nya sendiri.
    Cara ini aman untuk folder atau nama berkas berhuruf non-ASCII.
    """
    ext = os.path.splitext(nama)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp"):
        ext = ".png"
    berhasil, buf = cv2.imencode(ext, bgr)
    if not berhasil:
        raise ValueError(f"Citra tidak bisa diubah ke format {ext}.")
    with open(nama, "wb") as f:
        f.write(buf.tobytes())


def laporan_hasil(data):
    """Menyusun laporan hasil analisis sebagai teks siap disimpan."""
    gambar = data["gambar"]
    persentase = data["persentase"]
    dominan = data["dominan"]
    daftar = data.get("daftar_pisang") or []
    sisir = daftar_sisir(daftar)

    baris = [
        "LAPORAN HASIL DETEKSI KEMATANGAN PISANG",
        "=" * 40,
        kv("Berkas", data["nama_berkas"]),
        kv("Waktu analisis", datetime.now().strftime("%d-%m-%Y %H:%M:%S")),
        kv("Dimensi citra", f"{gambar.shape[1]} x {gambar.shape[0]} piksel"),
        kv("Pisang terdeteksi", f"{len(daftar)}"),
    ]
    if sisir:
        baris += [
            kv("Sisir terdeteksi", f"{len(sisir)}"),
            kv("Isi tiap sisir", ringkas_sisir(daftar)),
        ]
    if data.get("kematangan"):
        baris.append(kv("Klasifikasi", data["kematangan"]))
    baris += [
        kv(
            "Warna penentu",
            f"{dominan} ({angka(persentase[dominan], 1)}% dari area pisang)",
        ),
        "",
        "KOMPOSISI WARNA PADA OBJEK PISANG",
        "-" * 33,
    ]
    for warna, nilai in persentase.items():
        tanda = "  <- dominan" if warna == dominan else ""
        baris.append(kv(warna, f"{angka(nilai, 1)}%") + tanda)
    sisa = max(0.0, 100.0 - sum(persentase.values()))
    baris.append(kv("Lainnya", f"{angka(sisa, 1)}%"))

    if daftar:
        baris += ["", "", "RINCIAN TIAP PISANG", "-" * 19]
        for objek in daftar:
            x, y, w, h = objek["bbox"]
            persen = objek["persentase"]
            komposisi = ", ".join(
                f"{warna} {angka(nilai, 1)}%"
                for warna, nilai in persen.items() if nilai >= 1.0
            )
            judul = f"Pisang {objek['nomor']}  ({objek['kematangan']})"
            if objek.get("jumlah_bagian", 0) > 1:
                judul += (
                    f"  [bagian {objek['bagian']} dari "
                    f"{objek['jumlah_bagian']} pada sisir {objek['objek']}]"
                )
            baris += [
                "",
                judul,
                kv("  Warna penentu", f"{objek['dominan']} "
                   f"({angka(persen[objek['dominan']], 1)}%)"),
                kv("  Komposisi", komposisi or "-"),
                kv("  Posisi kotak", f"x {x}, y {y}, {w} x {h} piksel"),
                kv("  Luas objek", f"{angka(objek['luas'], 0)} piksel"),
            ]

    langkah = data.get("langkah") or []
    if langkah:
        baris += ["", "", "TAHAPAN PROSES", "-" * 14]
        for i, tahap in enumerate(langkah, 1):
            baris += ["", f"{i}. {tahap['judul']}"]
            baris += [f"   {k}" for k in str(tahap["ket"]).splitlines()]

    info = data.get("info")
    if info:
        sebelum, sesudah = info[0], info[1]
        if sebelum:
            baris += ["", "", sebelum]
        if sesudah:
            baris += ["", "", sesudah]

    return "\n".join(baris) + "\n"


def buat_gambar_ringkasan(data):
    """
    Kartu hasil dalam satu citra: asli dan segmentasi berdampingan,
    dilengkapi klasifikasi dan jalur komposisi warna. Dikembalikan BGR.
    """
    gambar, segmentasi = data["gambar"], data["segmentasi"]
    persentase, dominan = data["persentase"], data["dominan"]
    daftar = data.get("daftar_pisang") or []
    kiri = gambar

    margin, jarak, kepala, kaki = 22, 18, 64, 118
    w1, h1 = kiri.shape[1], kiri.shape[0]
    w2, h2 = segmentasi.shape[1], segmentasi.shape[0]
    h_gambar = max(h1, h2)

    lebar = margin * 2 + w1 + jarak + w2
    tinggi = margin + kepala + h_gambar + 26 + kaki
    kartu = np.full((tinggi, lebar, 3), 244, np.uint8)

    def tulis(teks, x, y, skala=0.5, tebal=1, warna=(28, 33, 36)):
        cv2.putText(
            kartu, teks, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
            skala, warna, tebal, cv2.LINE_AA,
        )

    def tengah(teks, x, y, skala=0.5, tebal=1, warna=(28, 33, 36)):
        (lebar_teks, _), _ = cv2.getTextSize(
            teks, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal
        )
        tulis(teks, x - lebar_teks / 2, y, skala, tebal, warna)

    redup = (95, 106, 113)
    tulis("Deteksi Kematangan Pisang", margin, margin + 20, 0.72, 2)
    tulis(f"Berkas: {data['nama_berkas']}", margin, margin + 44, 0.46, 1, redup)

    y_gambar = margin + kepala
    kartu[y_gambar:y_gambar + h1, margin:margin + w1] = kiri
    x2 = margin + w1 + jarak
    kartu[y_gambar:y_gambar + h2, x2:x2 + w2] = segmentasi
    y_caption = y_gambar + h_gambar + 20
    tengah("Gambar asli", margin + w1 / 2, y_caption, 0.45, 1, redup)
    tengah("Hasil segmentasi", x2 + w2 / 2, y_caption, 0.45, 1, redup)

    y_kaki = y_gambar + h_gambar + 26 + 20
    verdict = data.get("kematangan") or ""
    tulis(verdict.upper(), margin, y_kaki + 10, 0.78, 2)

    if len(daftar) > 1:
        jumlah = jumlah_sisir(daftar)
        rincian = (
            f"{len(daftar)} pisang dalam {jumlah} sisir"
            if jumlah else f"{len(daftar)} pisang terdeteksi"
        )
        tulis(f"{rincian}.", margin + 2, y_kaki + 36, 0.45, 1, redup)
    elif verdict:
        tulis(
            f"Warna penentu {dominan.lower()}, "
            f"{angka(persentase[dominan], 1)}% dari area pisang.",
            margin + 2, y_kaki + 36, 0.45, 1, redup,
        )

    # Jalur komposisi warna
    urutan = list(persentase.items())
    sisa = max(0.0, 100.0 - sum(persentase.values()))
    urutan.append(("Lainnya", sisa))

    y_bar = y_kaki + 52
    x = margin
    ujung = margin + (lebar - margin * 2)
    for warna, nilai in urutan:
        lebar_warna = int(round((lebar - margin * 2) * max(0.0, nilai) / 100.0))
        if lebar_warna <= 0:
            continue
        cv2.rectangle(
            kartu, (x, y_bar), (x + lebar_warna, y_bar + 12),
            hex_ke_bgr(WARNA_DATA.get(warna, WARNA_LAINNYA)), cv2.FILLED,
        )
        x += lebar_warna
    if x < ujung:
        cv2.rectangle(
            kartu, (x, y_bar), (ujung, y_bar + 12),
            hex_ke_bgr(WARNA_LAINNYA), cv2.FILLED,
        )

    x = margin
    for warna, nilai in urutan:
        teks = f"{warna} {angka(nilai, 1)}%"
        (lebar_teks, _), _ = cv2.getTextSize(
            teks, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
        )
        if x + lebar_teks > lebar - margin:
            break
        tulis(teks, x, y_bar + 30, 0.4, 1)
        x += lebar_teks + 20
    return kartu


# ==========================================================
# 4. KOMPONEN
# ==========================================================

class AreaGambar(QLabel):
    """Menampilkan gambar dengan rasio asli, menyesuaikan ukuran jendela."""

    def __init__(self, teks_kosong):
        super().__init__()
        self._teks_kosong = teks_kosong
        self._pixmap = None
        self.setObjectName("area")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.hapus()

    def set_gambar(self, pixmap):
        self._pixmap = pixmap
        set_prop(self, "kosong", False)
        self._perbarui()

    def hapus(self):
        self._pixmap = None
        self.clear()
        self.setText(self._teks_kosong)
        set_prop(self, "kosong", True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._perbarui()

    def _perbarui(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(
                self.width(), self.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))


class PanelTahapan(QWidget):
    """
    Menampilkan setiap tahap proses deteksi. Daftar tahap (dengan gambar
    kecil) ada di kiri, tahap yang dipilih tampil besar di kanan beserta
    penjelasannya. Pindah tahap dengan klik atau tombol panah atas/bawah.
    """

    def __init__(self):
        super().__init__()
        self._pixmaps, self._langkah = [], []

        tata = QHBoxLayout(self)
        tata.setContentsMargins(0, 0, 0, 0)
        tata.setSpacing(24)

        self.daftar = QListWidget()
        self.daftar.setObjectName("daftar")
        self.daftar.setFixedWidth(240)
        self.daftar.setIconSize(QSize(84, 56))
        self.daftar.setSpacing(2)
        self.daftar.setWordWrap(True)
        self.daftar.setTextElideMode(Qt.ElideRight)
        self.daftar.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.daftar.currentRowChanged.connect(self._tampil)
        tata.addWidget(self.daftar)

        kanan = QVBoxLayout()
        kanan.setSpacing(10)
        self.judul = label("", "judulLangkah", wrap=True)
        self.area = AreaGambar("Belum ada tahapan proses.")
        self.ket = label("", "ketLangkah", wrap=True)
        self.nomor = label("", "caption", rata=Qt.AlignCenter)
        kanan.addWidget(self.judul)
        kanan.addWidget(self.area, 1)
        kanan.addWidget(self.ket)
        kanan.addWidget(self.nomor)
        tata.addLayout(kanan, 1)

    def set_langkah(self, langkah):
        self.daftar.blockSignals(True)
        self.daftar.clear()
        self._langkah = langkah
        self._pixmaps = []
        for i, l in enumerate(langkah):
            pix = numpy_ke_pixmap(l["citra"])
            self._pixmaps.append(pix)
            ikon = QIcon(pix.scaled(
                84, 56, Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
            self.daftar.addItem(QListWidgetItem(ikon, f"{i + 1}. {l['judul']}"))
        self.daftar.blockSignals(False)
        self.daftar.setCurrentRow(0)
        self._tampil(0)

    def kosongkan(self):
        self.daftar.blockSignals(True)
        self.daftar.clear()
        self.daftar.blockSignals(False)
        self._langkah, self._pixmaps = [], []
        self.area.hapus()
        self.judul.setText("")
        self.ket.setText("")
        self.nomor.setText("")

    def _tampil(self, baris):
        if not 0 <= baris < len(self._langkah):
            return
        l = self._langkah[baris]
        self.judul.setText(f"{baris + 1}. {l['judul']}")
        self.ket.setText(l["ket"])
        self.area.set_gambar(self._pixmaps[baris])
        self.nomor.setText(
            f"Tahap {baris + 1} dari {len(self._langkah)}  ·  "
            "pakai tombol panah atas/bawah untuk berpindah"
        )


class JalurWarna(QWidget):
    """
    Satu jalur horizontal yang diisi seperti kulit pisang yang menua:
    hijau, kuning, cokelat, hitam. Lebar tiap bagian sama dengan
    persentasenya; sisa piksel yang tidak masuk rentang berwarna abu-abu.
    """

    def __init__(self):
        super().__init__()
        self.setFixedHeight(40)
        self._persen, self._t = {}, 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(450)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._ubah)

    def _ubah(self, nilai):
        self._t = float(nilai)
        self.update()

    def atur(self, persen=None):
        """Isi jalur dengan animasi; tanpa argumen, kosongkan."""
        self._anim.stop()
        self._persen = dict(persen or {})
        if self._persen:
            self._anim.start()
        else:
            self._t = 0.0
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        bentuk = QPainterPath()
        bentuk.addRoundedRect(r, 4, 4)
        p.setClipPath(bentuk)
        p.fillRect(r, QColor(WARNA_LAINNYA))

        x = r.left()
        for warna, kode in WARNA_DATA.items():
            lebar = r.width() * self._persen.get(warna, 0) / 100 * self._t
            p.fillRect(QRectF(x, r.top(), lebar, r.height()), QColor(kode))
            x += lebar


class BarisWarna:
    """Satu baris legenda: kotak warna, nama, persentase."""

    def __init__(self, grid, indeks, nama, kode):
        swatch = QLabel()
        swatch.setFixedSize(12, 12)
        swatch.setStyleSheet(f"background: {kode}; border-radius: 2px;")
        self.nama = label(nama, "namaWarna")
        self.nilai = label("", "nilaiWarna", rata=Qt.AlignRight | Qt.AlignVCenter)
        for kolom, widget in enumerate((swatch, self.nama, self.nilai)):
            grid.addWidget(widget, indeks, kolom)

    def isi(self, teks, tebal=False):
        self.nilai.setText(teks)
        set_prop(self.nama, "tebal", tebal)
        set_prop(self.nilai, "tebal", tebal)


class GrafikHistogram(QWidget):
    """
    Grafik batang satu histogram. Pita berwarna menandai rentang warna
    pada klasifikasi, garis putus-putus menandai ambang thresholding.
    """

    def __init__(self, judul, data, pita=(), garis=()):
        super().__init__()
        self._judul, self._data = judul, np.asarray(data, dtype=float)
        self._pita, self._garis = pita, garis
        self.setMinimumHeight(130)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#FBFCFB"))
        n = len(self._data)
        area = QRectF(54, 26, self.width() - 54 - 14, self.height() - 26 - 24)
        if n == 0 or area.width() <= 0 or area.height() <= 0:
            return
        maks = max(self._data.max(), 1.0)
        lebar = area.width() / n

        for a, b, kode in self._pita:
            warna = QColor(kode)
            warna.setAlpha(55)
            x0 = area.left() + a * lebar
            p.fillRect(QRectF(x0, area.top(), (b + 1 - a) * lebar, area.height()), warna)

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INK))
        for i, nilai in enumerate(self._data):
            if nilai > 0:
                t = area.height() * nilai / maks
                p.drawRect(QRectF(
                    area.left() + i * lebar, area.bottom() - t, max(lebar, 1.0), t
                ))

        huruf = p.font()
        huruf.setPointSize(8)
        p.setFont(huruf)
        for nilai, teks in self._garis:
            x = area.left() + nilai * lebar
            p.setPen(QPen(QColor("#C0392B"), 1, Qt.DashLine))
            p.drawLine(int(x), int(area.top()), int(x), int(area.bottom()))
            p.setPen(QColor("#C0392B"))
            p.drawText(int(x) + 3, int(area.top()) + 11, teks)

        p.setBrush(Qt.NoBrush)
        p.setPen(QColor(GARIS))
        p.drawRect(area)
        p.setPen(QColor(INK))
        huruf.setBold(True)
        p.setFont(huruf)
        p.drawText(int(area.left()), 15, self._judul)
        huruf.setBold(False)
        p.setFont(huruf)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(0, area.top() - 2, area.left() - 6, 14),
                   Qt.AlignRight | Qt.AlignTop, angka(maks, 0))
        p.drawText(QRectF(0, area.bottom() - 12, area.left() - 6, 14),
                   Qt.AlignRight | Qt.AlignBottom, "0")
        p.drawText(int(area.left()), int(self.height()) - 8, "0")
        p.drawText(int(area.right()) - 24, int(self.height()) - 8, str(n - 1))


class DialogDetail(QDialog):
    """Detail citra: tab sebelum, tab sesudah, dan tab histogram."""

    def __init__(self, parent, nama_berkas, teks_sebelum, teks_sesudah,
                 histogram=None):
        super().__init__(parent)
        self.setWindowTitle(f"Detail citra: {nama_berkas}")
        self.resize(800, 680)
        self._nama_berkas = nama_berkas
        self._teks_semua = f"{teks_sebelum}\n\n\n{teks_sesudah}\n"

        tata = QVBoxLayout(self)
        tata.setContentsMargins(20, 14, 20, 18)
        tata.setSpacing(12)

        huruf = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        huruf.setPointSize(10)

        tab = QTabWidget()
        for judul, teks in (
            ("Sebelum analisis", teks_sebelum),
            ("Sesudah analisis", teks_sesudah),
        ):
            editor = QPlainTextEdit(teks)
            editor.setObjectName("detail")
            editor.setReadOnly(True)
            editor.setLineWrapMode(QPlainTextEdit.NoWrap)
            editor.setFont(huruf)
            tab.addTab(editor, judul)
        if histogram:
            tab.addTab(self._buat_tab_histogram(histogram), "Histogram")
        tata.addWidget(tab, 1)

        self.label_info = label("", "keterangan")
        baris = QHBoxLayout()
        baris.addWidget(self.label_info, 1)
        baris.addWidget(tombol("Salin semua", "sekunder", self.salin))
        baris.addSpacing(8)
        baris.addWidget(tombol("Simpan .txt", "utama", self.simpan))
        tata.addLayout(baris)

    @staticmethod
    def _buat_tab_histogram(hist):
        halaman = QWidget()
        tata = QVBoxLayout(halaman)
        tata.setContentsMargins(0, 10, 0, 0)
        tata.setSpacing(8)
        tata.addWidget(GrafikHistogram(
            "Histogram Hue (H) pada objek", hist["H"],
            pita=[(35, 85, WARNA_DATA["Hijau"]),
                  (18, 34, WARNA_DATA["Kuning"]),
                  (2, 17, WARNA_DATA["Cokelat"])],
            garis=[(90, "H = 90")],
        ), 1)
        tata.addWidget(GrafikHistogram(
            "Histogram Saturation (S) pada objek", hist["S"],
            garis=[(35, "S = 35")],
        ), 1)
        tata.addWidget(GrafikHistogram(
            "Histogram Value (V) pada objek", hist["V"],
            pita=[(0, AMBANG_GELAP, WARNA_DATA["Hitam"])],
            garis=[(30, "V = 30"), (AMBANG_GELAP, "V = 55")],
        ), 1)
        return halaman

    def salin(self):
        QApplication.clipboard().setText(self._teks_semua)
        self.label_info.setText("Teks disalin ke papan klip.")

    def simpan(self):
        nama, _ = QFileDialog.getSaveFileName(
            self, "Simpan detail citra",
            f"detail_{os.path.splitext(self._nama_berkas)[0]}.txt",
            "Teks (*.txt)",
        )
        if not nama:
            return
        try:
            with open(nama, "w", encoding="utf-8") as f:
                f.write(self._teks_semua)
            self.label_info.setText(f"Disimpan: {os.path.basename(nama)}")
        except OSError as e:
            QMessageBox.warning(self, "Berkas tidak bisa disimpan", str(e))


class DialogSimpan(QDialog):
    """
    Fitur simpan hasil: pilih bagian yang disimpan (laporan teks, kartu
    ringkasan, citra, tahapan proses) beserta folder dan nama berkasnya.
    """

    def __init__(self, parent, data):
        super().__init__(parent)
        self.setWindowTitle("Simpan hasil analisis")
        self.setMinimumWidth(500)
        self._data = data
        self._folder = folder_awal_simpan()
        self.berkas_tersimpan = []

        tata = QVBoxLayout(self)
        tata.setContentsMargins(24, 20, 24, 20)
        tata.setSpacing(14)

        tata.addWidget(label("Simpan hasil analisis", "judulSimpan"))
        tata.addWidget(label(
            f"Hasil untuk {data['nama_berkas']} akan disimpan sebagai berkas "
            "baru. Pilih bagian yang ingin disimpan.", "keterangan", wrap=True,
        ))

        kisi = QGridLayout()
        kisi.setHorizontalSpacing(10)
        kisi.setVerticalSpacing(10)
        kisi.setColumnStretch(1, 1)
        kisi.addWidget(label("Nama berkas", "namaWarna"), 0, 0)
        self.kolom_nama = QLineEdit(
            os.path.splitext(data["nama_berkas"])[0]
        )
        kisi.addWidget(self.kolom_nama, 0, 1, 1, 2)
        kisi.addWidget(label("Folder", "namaWarna"), 1, 0)
        self.kolom_folder = QLineEdit(self._folder)
        self.kolom_folder.setReadOnly(True)
        kisi.addWidget(self.kolom_folder, 1, 1)
        kisi.addWidget(tombol("Pilih folder", "sekunder", self.pilih_folder), 1, 2)
        tata.addLayout(kisi)

        tata.addWidget(label("Yang disimpan", "namaWarna"))
        pilihan_awal = [
            ("laporan", "Laporan analisis (.txt)", True),
            ("ringkasan", "Kartu ringkasan hasil (.png)", True),
            ("segmentasi", "Gambar hasil segmentasi (.png)", True),
            ("asli", "Gambar asli (.png)", False),
        ]
        if len(data.get("daftar_pisang") or []) > 1:
            pilihan_awal.append((
                "berlabel",
                "Gambar berlabel: garis & nomor tiap pisang (.png)",
                True,
            ))
        pilihan_awal.append((
            "tahapan",
            f"Seluruh tahapan proses ({len(data['langkah'])} gambar .png)",
            False,
        ))
        self.kotak = {}
        for kunci, teks, aktif in pilihan_awal:
            kotak = QCheckBox(teks)
            kotak.setChecked(aktif)
            self.kotak[kunci] = kotak
            tata.addWidget(kotak)

        self.label_info = label("", "keterangan", wrap=True)
        tata.addWidget(self.label_info)

        baris = QHBoxLayout()
        baris.addStretch(1)
        baris.addWidget(tombol("Batal", "sekunder", self.reject))
        baris.addSpacing(8)
        baris.addWidget(tombol("Simpan", "utama", self.simpan))
        tata.addLayout(baris)

    def pilih_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Pilih folder penyimpanan", self._folder
        )
        if folder:
            self._folder = folder
            self.kolom_folder.setText(folder)

    def _daftar_berkas(self, dasar):
        """(nama berkas, jenis) untuk setiap bagian yang dicentang."""
        pilihan = {k for k, kotak in self.kotak.items() if kotak.isChecked()}
        berkas = []
        if "laporan" in pilihan:
            berkas.append((f"{dasar}_laporan.txt", "laporan"))
        if "ringkasan" in pilihan:
            berkas.append((f"{dasar}_ringkasan.png", "ringkasan"))
        if "segmentasi" in pilihan:
            berkas.append((f"{dasar}_segmentasi.png", "segmentasi"))
        if "asli" in pilihan:
            berkas.append((f"{dasar}_asli.png", "asli"))
        if "berlabel" in pilihan and self._data.get("gambar_tanda") is not None:
            berkas.append((f"{dasar}_berlabel.png", "berlabel"))
        if "tahapan" in pilihan:
            for i, tahap in enumerate(self._data["langkah"], 1):
                judul = nama_aman(tahap["judul"]).replace(" ", "_")[:40]
                berkas.append((
                    f"{dasar}_tahap_{i:02d}_{judul}.png", ("tahap", tahap),
                ))
        return pilihan, berkas

    def simpan(self):
        pilihan = {k for k, kotak in self.kotak.items() if kotak.isChecked()}
        if not pilihan:
            QMessageBox.information(
                self, "Belum ada pilihan",
                "Centang minimal satu bagian yang ingin disimpan.",
            )
            return

        folder = self.kolom_folder.text().strip()
        if not folder or not os.path.isdir(folder):
            QMessageBox.warning(
                self, "Folder tidak ditemukan",
                "Pilih folder penyimpanan yang ada terlebih dahulu.",
            )
            return

        dasar = nama_aman(self.kolom_nama.text())
        _, berkas = self._daftar_berkas(dasar)
        tujuan = [
            (os.path.join(folder, nama), jenis) for nama, jenis in berkas
        ]

        sudah_ada = [nama for nama, _ in tujuan if os.path.exists(nama)]
        if sudah_ada:
            jawab = QMessageBox.question(
                self, "Berkas sudah ada",
                f"{len(sudah_ada)} berkas dengan nama itu sudah ada di folder "
                "tersebut. Timpa berkasnya?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if jawab != QMessageBox.Yes:
                return

        tersimpan = []
        try:
            for nama, jenis in tujuan:
                if jenis == "laporan":
                    with open(nama, "w", encoding="utf-8") as f:
                        f.write(laporan_hasil(self._data))
                elif jenis == "ringkasan":
                    simpan_citra(nama, buat_gambar_ringkasan(self._data))
                elif jenis == "segmentasi":
                    simpan_citra(nama, self._data["segmentasi"])
                elif jenis == "asli":
                    simpan_citra(nama, self._data["gambar"])
                elif jenis == "berlabel":
                    simpan_citra(nama, self._data["gambar_tanda"])
                else:
                    simpan_citra(nama, jenis[1]["citra"])
                tersimpan.append(nama)
        except (OSError, ValueError) as e:
            QMessageBox.warning(
                self, "Gagal menyimpan",
                f"{len(tersimpan)} berkas berhasil disimpan, lalu berhenti:\n{e}",
            )
            self.berkas_tersimpan = tersimpan
            return

        self.berkas_tersimpan = tersimpan
        self.label_info.setText(f"{len(tersimpan)} berkas disimpan.")
        QMessageBox.information(
            self, "Hasil disimpan",
            f"{len(tersimpan)} berkas disimpan di:\n{folder}",
        )
        self.accept()


# ==========================================================
# 5. JENDELA UTAMA
# ==========================================================

class JendelaPisang(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Deteksi Kematangan Pisang")
        self.resize(1120, 700)
        self.setMinimumSize(960, 640)
        self.setAcceptDrops(True)

        pusat = QWidget()
        self.setCentralWidget(pusat)
        utama = QHBoxLayout(pusat)
        utama.setContentsMargins(0, 0, 0, 0)
        utama.setSpacing(0)

        # Dua tampilan di area kiri: hasil (asli + analisis) dan tahapan proses
        self.tumpuk = QStackedWidget()
        self.tumpuk.addWidget(self._buat_panggung())
        self.tumpuk.addWidget(self._buat_halaman_tahapan())
        utama.addWidget(self.tumpuk, 1)
        utama.addWidget(self._buat_panel())

        self.statusBar().setSizeGripEnabled(False)
        self.setStyleSheet(STYLE)
        self.reset_hasil()

    def _buat_panggung(self):
        panggung = QFrame()
        panggung.setObjectName("stage")
        tata = QHBoxLayout(panggung)
        tata.setContentsMargins(28, 28, 28, 24)
        tata.setSpacing(24)

        self.area_asli = AreaGambar(
            "Seret foto pisang ke sini,\natau pilih Buka gambar (Ctrl+O)"
        )
        self.area_hasil = AreaGambar("Hasil analisis tampil di sini")

        for area, keterangan, atribut in (
            (self.area_asli, "Asli", "label_asli"),
            (self.area_hasil, "Hasil analisis", "label_hasil"),
        ):
            kolom = QVBoxLayout()
            kolom.setSpacing(10)
            kolom.addWidget(area, 1)
            keterangan_label = label(keterangan, "caption", rata=Qt.AlignCenter)
            setattr(self, atribut, keterangan_label)
            kolom.addWidget(keterangan_label)
            tata.addLayout(kolom, 1)
        return panggung

    def _buat_halaman_tahapan(self):
        halaman = QFrame()
        halaman.setObjectName("stage")
        tata = QVBoxLayout(halaman)
        tata.setContentsMargins(28, 28, 28, 24)
        self.panel_tahapan = PanelTahapan()
        tata.addWidget(self.panel_tahapan)
        return halaman

    def _buat_panel(self):
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(330)
        tata = QVBoxLayout(panel)
        tata.setContentsMargins(28, 28, 28, 24)
        tata.setSpacing(0)

        self.label_verdict = label("", "verdict", wrap=True)
        self.label_ket = label("", "keterangan", wrap=True)
        self.jalur = JalurWarna()

        tata.addWidget(self.label_verdict)
        tata.addSpacing(8)
        tata.addWidget(self.label_ket)
        tata.addSpacing(32)
        tata.addWidget(self.jalur)
        tata.addSpacing(16)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        self.baris = {
            warna: BarisWarna(grid, i, warna, kode)
            for i, (warna, kode) in enumerate(
                {**WARNA_DATA, "Lainnya": WARNA_LAINNYA}.items()
            )
        }
        tata.addLayout(grid)
        tata.addStretch(1)

        self.tombol_tahapan = tombol(
            "Tahapan proses", "sekunder", self.ganti_tampilan, "Ctrl+T"
        )
        self.tombol_detail = tombol(
            "Detail citra", "sekunder", self.buka_detail, "Ctrl+D"
        )
        self.tombol_simpan = tombol(
            "Simpan hasil", "sekunder", self.simpan_hasil, "Ctrl+S"
        )
        for widget in (
            tombol("Buka gambar", "utama", self.pilih_gambar, "Ctrl+O"),
            self.tombol_tahapan,
            self.tombol_detail,
            self.tombol_simpan,
            tombol("Bersihkan", "sekunder", self.reset_hasil),
        ):
            tata.addWidget(widget)
            tata.addSpacing(8)
        return panel

    # ---------- Seret dan lepas ----------
    @staticmethod
    def _ambil_path(mime):
        for url in mime.urls():
            path = url.toLocalFile()
            if path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                return path
        return None

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self._ambil_path(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = self._ambil_path(event.mimeData())
        if path:
            self.proses(path)

    # ---------- Aksi ----------
    def pilih_gambar(self):
        nama_file, _ = QFileDialog.getOpenFileName(
            self, "Pilih gambar pisang", "",
            "Gambar (*.jpg *.jpeg *.png *.bmp);;Semua file (*.*)",
        )
        if nama_file:
            self.proses(nama_file)

    def proses(self, nama_file):
        try:
            (
                gambar, segmentasi, persentase, dominan, kematangan, mask,
                langkah, daftar_pisang, gambar_tanda,
            ) = deteksi_pisang(nama_file)
        except BukanPisang as e:
            self.tampilkan_bukan_pisang(e, nama_file)
            return
        except Exception as e:
            QMessageBox.warning(self, "Gambar tidak bisa diproses", str(e))
            return

        self.area_asli.set_gambar(numpy_ke_pixmap(gambar))
        self.label_asli.setText("Asli")
        self.area_hasil.set_gambar(numpy_ke_pixmap(gambar_tanda))
        self.label_hasil.setText("Hasil analisis")

        for warna, nilai in persentase.items():
            self.baris[warna].isi(f"{angka(nilai, 1)}%", warna == dominan)
        sisa = max(0.0, 100.0 - sum(persentase.values()))
        self.baris["Lainnya"].isi(f"{angka(sisa, 1)}%")
        self.jalur.atur(persentase)

        verdict, keterangan_status, _ = status_kematangan(daftar_pisang)
        self.label_verdict.setText(verdict)
        rincian_sisir = ringkas_sisir(daftar_pisang)
        self.label_ket.setText(
            (rincian_sisir + ".") if rincian_sisir else keterangan_status
        )

        # Tahapan proses ditampilkan di tampilan kedua
        self.panel_tahapan.set_langkah(langkah)
        self.tombol_tahapan.setEnabled(True)

        # Kegagalan membuat detail tidak boleh membatalkan hasil utama
        self.nama_berkas = os.path.basename(nama_file)
        try:
            self.info = info_citra(
                nama_file, gambar, segmentasi, mask,
                persentase, dominan, kematangan, daftar_pisang
            )
        except Exception as e:
            self.info = (f"Detail citra tidak bisa dibuat: {e}",) * 2 + (None,)
        self.tombol_detail.setEnabled(True)

        # Data lengkap untuk fitur simpan hasil
        self.hasil = {
            "nama_file": nama_file,
            "nama_berkas": self.nama_berkas,
            "gambar": gambar,
            "segmentasi": segmentasi,
            "persentase": persentase,
            "dominan": dominan,
            "kematangan": kematangan,
            "mask": mask,
            "langkah": langkah,
            "info": self.info,
            "daftar_pisang": daftar_pisang,
            "gambar_tanda": gambar_tanda,
        }
        self.tombol_simpan.setEnabled(True)

        self.statusBar().showMessage(
            f"{self.nama_berkas}  (dianalisis pada "
            f"{gambar.shape[1]}×{gambar.shape[0]} piksel, "
            f"{len(langkah)} tahap proses)"
        )

    def tampilkan_bukan_pisang(self, e, nama_file):
        """Gambar tidak berisi pisang: tampilkan alasannya, hasil lama dibersihkan."""
        self.area_asli.set_gambar(numpy_ke_pixmap(e.gambar))
        self.label_asli.setText("Asli")
        self.area_hasil.hapus()
        self.jalur.atur()
        for baris in self.baris.values():
            baris.isi("")
        self.label_verdict.setText("Bukan pisang")
        self.label_ket.setText(e.alasan)

        # Tahapan tetap bisa dilihat untuk menelusuri alasan penolakan
        self.panel_tahapan.set_langkah(e.langkah)
        self.tombol_tahapan.setEnabled(True)
        self.info, self.nama_berkas = None, ""
        self.tombol_detail.setEnabled(False)
        self.hasil = None
        self.tombol_simpan.setEnabled(False)
        self.statusBar().showMessage(
            f"{os.path.basename(nama_file)}  (tidak dikenali sebagai pisang)"
        )

    def ganti_tampilan(self):
        """Beralih antara tampilan hasil dan tampilan tahapan proses."""
        if self.tumpuk.currentIndex() == 0:
            self.tumpuk.setCurrentIndex(1)
            self.tombol_tahapan.setText("Kembali ke hasil")
            self.panel_tahapan.daftar.setFocus()
        else:
            self._tampilan_hasil()

    def _tampilan_hasil(self):
        self.tumpuk.setCurrentIndex(0)
        self.tombol_tahapan.setText("Tahapan proses")

    def buka_detail(self):
        if self.info:
            DialogDetail(self, self.nama_berkas, *self.info).exec_()

    def simpan_hasil(self):
        """Fitur simpan hasil: laporan, ringkasan, citra, dan tahapan."""
        if not self.hasil:
            return
        dialog = DialogSimpan(self, self.hasil)
        if dialog.exec_() == QDialog.Accepted and dialog.berkas_tersimpan:
            self.statusBar().showMessage(
                f"{len(dialog.berkas_tersimpan)} berkas hasil disimpan di "
                f"{os.path.dirname(dialog.berkas_tersimpan[0])}"
            )

    def reset_hasil(self):
        self.area_asli.hapus()
        self.label_asli.setText("Asli")
        self.area_hasil.hapus()
        self.label_hasil.setText("Hasil analisis")
        self.panel_tahapan.kosongkan()
        self._tampilan_hasil()
        self.tombol_tahapan.setEnabled(False)
        self.jalur.atur()
        for baris in self.baris.values():
            baris.isi("")
        self.label_verdict.setText("Belum ada gambar")
        self.label_ket.setText(TEKS_KOSONG)
        self.info, self.nama_berkas = None, ""
        self.tombol_detail.setEnabled(False)
        self.hasil = None
        self.tombol_simpan.setEnabled(False)
        self.statusBar().showMessage(PESAN_AWAL)


# ==========================================================
# 6. MENJALANKAN APLIKASI
# ==========================================================

if __name__ == "__main__":
    # Hangatkan model sekali agar analisis gambar pertama tidak terasa lama.
    muat_model()
    muat_model_yolo()

    app = QApplication(sys.argv)

    font = QFont("Bahnschrift")
    if hasattr(font, "setFamilies"):
        font.setFamilies(["Bahnschrift", "Segoe UI", "Helvetica Neue", "Noto Sans"])
    font.setPointSize(10)
    app.setFont(font)

    jendela = JendelaPisang()
    jendela.show()
    sys.exit(app.exec_())

# Blok di atas adalah satu-satunya titik masuk aplikasi.