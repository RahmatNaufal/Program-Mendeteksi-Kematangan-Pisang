# ==========================================================
# PERBAIKAN: hitung banyak pisang per kelas, pisang dalam sisir,
# dan pisang di antara buah lain.
# Tempel blok ini ke berkas utama, tepat di bawah fungsi
# inti_warna_pisang(). Fungsi lama yang diganti dijelaskan di
# komentar "GANTI" pada tiap blok.
# ==========================================================

KELAS_URUT = ["Belum Matang", "Matang", "Terlalu Matang", "Busuk"]

# Buah bulat padat (jeruk, apel, lemon) punya rasio sisi mendekati 1 dan
# kontur nyaris tanpa lekukan. Pisang memanjang atau melengkung.
BATAS_BULAT_ASPEK = 1.25   # di bawah ini dianggap bulat
BATAS_BULAT_SOLID = 0.90   # di atas ini dianggap padat (tanpa lekukan)
BATAS_BUAH_LAIN_ASPEK = 1.6  # kelas buah lain dari MobileNet hanya dipercaya bila objek tidak memanjang

# Latar dianggap polos bila sekian bagian piksel tepi gambar mirip warna latar.
BATAS_LATAR_SERAGAM = 0.60


# ---------- Hitungan per kelas ----------
def hitung_per_kelas(daftar_pisang):
    """Jumlah pisang untuk keempat kelas, termasuk yang nol."""
    jumlah = {kelas: 0 for kelas in KELAS_URUT}
    for objek in daftar_pisang:
        jumlah[objek["kematangan"]] += 1
    return jumlah


def rincian_per_sisir(daftar_pisang):
    """
    Satu baris teks per sisir (atau pisang tunggal), mis.
    'Sisir 1 (5 pisang): 3 matang, 2 belum matang'.
    Memakai kelompok_sisir() dan ringkas_kematangan() yang sudah ada.
    """
    baris, nomor = [], 0
    for isi in kelompok_sisir(daftar_pisang):
        if len(isi) > 1:
            nomor += 1
            judul = f"Sisir {nomor} ({len(isi)} pisang)"
        else:
            judul = f"Pisang {isi[0]['nomor']}"
        baris.append(f"{judul}: {ringkas_kematangan(isi)}")
    return baris


# ---------- Menyaring buah lain pada jalur klasik ----------
def bulat_padat(kontur):
    """True bila kontur bulat dan padat, ciri jeruk/apel/lemon, bukan pisang."""
    luas = cv2.contourArea(kontur)
    (_, _), (w, h), _ = cv2.minAreaRect(kontur)
    aspek = max(w, h) / max(min(w, h), 1)
    solid = luas / max(cv2.contourArea(cv2.convexHull(kontur)), 1)
    return aspek < BATAS_BULAT_ASPEK and solid > BATAS_BULAT_SOLID


def saring_kandidat(gambar, kandidat):
    """
    Membuang kontur yang jelas bukan pisang. Dipanggil sebelum kontur dihitung
    sebagai pisang, supaya jeruk, apel, atau lemon di sebelah pisang tidak ikut
    terhitung. Urutan keputusan per kontur:
      1. MobileNetV2 melihat banana (peluang >= AMBANG_PELUANG) -> simpan.
      2. Bulat dan padat                                        -> buang.
      3. MobileNetV2 yakin buah lain dan objek tidak memanjang  -> buang.
      4. Selain itu                                             -> simpan.
    """
    hasil = []
    for k in kandidat:
        x, y, w, h = cv2.boundingRect(k)
        crop = gambar[y:y + h, x:x + w]
        pengenalan = kenali_objek(crop) if crop.size else None
        if pengenalan is not None and pengenalan["peluang_pisang"] >= AMBANG_PELUANG:
            hasil.append(k)
            continue
        if bulat_padat(k):
            continue
        if pengenalan is not None:
            indeks, peluang = pengenalan["top"][0]
            (_, _), (rw, rh), _ = cv2.minAreaRect(k)
            aspek = max(rw, rh) / max(min(rw, rh), 1)
            if (
                indeks in KELAS_BUAH_LAIN
                and peluang >= BATAS_TOP_BUAH_LAIN
                and aspek < BATAS_BUAH_LAIN_ASPEK
            ):
                continue
        hasil.append(k)
    return hasil


# ---------- GANTI: segmentasi_bentuk ----------
def latar_mirip(gambar, batas=18):
    """
    Piksel yang warnanya mirip latar, diukur pada kanal a dan b ruang Lab
    terhadap median piksel di tepi gambar. Hanya dipercaya bila tepi gambar
    memang polos; pada latar ramai mengembalikan mask kosong.
    """
    lab = cv2.cvtColor(
        cv2.GaussianBlur(gambar, (5, 5), 0), cv2.COLOR_BGR2LAB
    ).astype(np.float32)
    t = 12
    tepi = np.concatenate([
        lab[:t].reshape(-1, 3), lab[-t:].reshape(-1, 3),
        lab[:, :t].reshape(-1, 3), lab[:, -t:].reshape(-1, 3),
    ])
    latar = np.median(tepi, axis=0)
    jarak_tepi = np.linalg.norm(tepi[:, 1:] - latar[1:], axis=1)
    if np.mean(jarak_tepi < batas) < BATAS_LATAR_SERAGAM:
        return np.zeros(gambar.shape[:2], bool)
    return np.linalg.norm(lab[:, :, 1:] - latar[1:], axis=2) < batas


def segmentasi_bentuk(gambar, bbox, mirip_penuh=None):
    """
    Kontur satu pisang di dalam kotak YOLO dengan GrabCut.
    Berbeda dari versi lama: piksel yang semirip latar ditandai PASTI latar
    (GC_BGD), sehingga latar di dalam kotak yang longgar tidak ikut, dan
    lubang akibat pantulan terang diisi.
    mirip_penuh: hasil latar_mirip(gambar); hitung sekali lalu dipakai
    ulang untuk semua kotak agar cepat.
    """
    tinggi, lebar = gambar.shape[:2]
    x, y, w, h = bbox
    margin = max(6, int(0.10 * max(w, h)))
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(lebar, x + w + margin), min(tinggi, y + h + margin)
    roi = gambar[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    if mirip_penuh is None:
        mirip_penuh = latar_mirip(gambar)
    mirip = mirip_penuh[y0:y1, x0:x1]

    bx0, by0 = max(0, x - x0), max(0, y - y0)
    bx1, by1 = min(x1 - x0, x + w - x0), min(y1 - y0, y + h - y0)
    if bx1 <= bx0 or by1 <= by0:
        return None

    gc = np.full(roi.shape[:2], cv2.GC_PR_BGD, np.uint8)  # luar kotak: boleh meluas
    gc[by0:by1, bx0:bx1] = cv2.GC_PR_FGD
    gc[mirip] = cv2.GC_BGD                               # semirip latar: pasti latar

    inti = inti_warna_pisang(roi) & ~mirip
    inti[:by0, :] = False
    inti[by1:, :] = False
    inti[:, :bx0] = False
    inti[:, bx1:] = False
    gc[inti] = cv2.GC_FGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(12345)          # hasil sama setiap dijalankan
    try:
        cv2.grabCut(roi, gc, None, bgd, fgd, GRABCUT_ITERASI,
                    cv2.GC_INIT_WITH_MASK)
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

    daftar, _ = cv2.findContours(kontur, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not daftar:
        return None
    kontur = np.zeros_like(kontur)
    cv2.drawContours(kontur, [max(daftar, key=cv2.contourArea)], -1, 255, cv2.FILLED)

    penuh = np.zeros((tinggi, lebar), np.uint8)
    penuh[y0:y1, x0:x1] = kontur
    return penuh


# ---------- Pisang yang saling menumpuk ----------
def pisahkan_tumpang_tindih(masks):
    """
    Bila dua mask pisang berbagi piksel, piksel itu diberikan ke mask yang
    lebih 'dalam' (jarak terjauh dari tepinya). Tiap piksel hanya dihitung
    satu kali, jadi pisang yang bertumpuk tidak menghitung warna ganda.
    """
    if len(masks) < 2:
        return masks
    jarak = np.stack([cv2.distanceTransform(m, cv2.DIST_L2, 3) for m in masks])
    pemilik = np.argmax(jarak, axis=0)
    jumlah = (jarak > 0).sum(axis=0)
    hasil = []
    for i, m in enumerate(masks):
        boleh = (m > 0) & ((jumlah < 2) | (pemilik == i))
        hasil.append(boleh.astype(np.uint8) * 255)
    return hasil


# ---------- GANTI: pisang_dari_yolo ----------
def pisang_dari_yolo(gambar, hsv, mask_pisang, kotak):
    """Menyusun daftar pisang dari kotak YOLO; HSV tetap menilai warnanya."""
    tinggi, lebar = mask_pisang.shape
    sisir = kelompokkan_kotak(kotak, lebar, tinggi)

    masks = []
    for k in kotak:
        x, y, w, h = k["bbox"]
        x1, y1 = min(lebar, x + w), min(tinggi, y + h)
        mask_kotak = np.zeros_like(mask_pisang)
        mask_kotak[y:y1, x:x1] = 255
        mask_bagian = k.get("mask")
        if mask_bagian is None or cv2.countNonZero(mask_bagian) < 20:
            mask_bagian = cv2.bitwise_and(mask_kotak, mask_pisang)
            if cv2.countNonZero(mask_bagian) < 20:
                mask_bagian = mask_kotak
        masks.append(mask_bagian)

    masks = pisahkan_tumpang_tindih(masks)     # tiap piksel milik satu pisang

    daftar = []
    mask_gabung = np.zeros_like(mask_pisang)
    for i, (k, mask_bagian) in enumerate(zip(kotak, masks)):
        mask_gabung = cv2.bitwise_or(mask_gabung, mask_bagian)
        persen_satu, _ = persentase_warna(hsv, mask_bagian)
        kematangan, dominan = klasifikasikan_warna(persen_satu)
        daftar.append({
            "nomor": len(daftar) + 1,
            "objek": sisir[i],
            "bagian": 0,
            "jumlah_bagian": 1,
            "bbox": k["bbox"],
            "persentase": persen_satu,
            "dominan": dominan,
            "kematangan": kematangan,
            "luas": cv2.countNonZero(mask_bagian),
            "mask": mask_bagian,
            "keyakinan": k["conf"],
        })
    return daftar, mask_gabung


# ---------- GANTI: bagian akhir kotak_yolo_adaptif ----------
# Ganti blok terakhir fungsi itu, yang dimulai dari
#     if ambang_diturunkan or pakai_bentuk or campuran:
# sampai  return kotak , dengan:
def lengkapi_kontur_kotak(gambar, kotak, rapikan):
    """
    Setiap kotak YOLO selalu disempurnakan kontur bentuknya. rapikan=True
    (gambar campuran / ambang diturunkan) tambahan menjalankan rapikan_kontak()
    untuk membuang kotak yang bukan pisang.
    """
    mirip = latar_mirip(gambar)
    for k in kotak:
        mask = segmentasi_bentuk(gambar, k["bbox"], mirip)
        if mask is None:
            x, y, w, h = k["bbox"]
            mask = np.zeros(gambar.shape[:2], np.uint8)
            mask[y:y + h, x:x + w] = 255
        k["mask"] = mask
        k["bentuk"] = nilai_bentuk(mask, k["bbox"])
    if rapikan:
        kotak = rapikan_kontak(kotak, gambar)
    return kotak


# ---------- GANTI: kelas BarisWarna (hitungan pisang per kelas di legenda) ----------
# Hijau = belum matang, kuning = matang, cokelat = terlalu matang, hitam = busuk,
# jadi legenda warna yang sudah ada dipakai juga untuk menampilkan jumlah
# pisang per kelas tanpa menambah tinggi panel.
class BarisWarna:
    """Satu baris legenda: kotak warna, nama, jumlah pisang, persentase."""

    def __init__(self, grid, indeks, nama, kode):
        swatch = QLabel()
        swatch.setFixedSize(12, 12)
        swatch.setStyleSheet(f"background: {kode}; border-radius: 2px;")
        self.nama = label(nama, "namaWarna")
        self.jumlah = label("", "nilaiWarna", rata=Qt.AlignRight | Qt.AlignVCenter)
        self.nilai = label("", "nilaiWarna", rata=Qt.AlignRight | Qt.AlignVCenter)
        for kolom, widget in enumerate((swatch, self.nama, self.jumlah, self.nilai)):
            grid.addWidget(widget, indeks, kolom)

    def isi(self, teks, tebal=False, jumlah=""):
        self.nilai.setText(teks)
        self.jumlah.setText(jumlah)
        for widget in (self.nama, self.jumlah, self.nilai):
            set_prop(widget, "tebal", tebal)