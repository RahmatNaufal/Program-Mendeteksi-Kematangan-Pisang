"""Alat bantu anotasi pisang.

Kotak usulan dibuat oleh YOLO, lalu dapat diperbaiki sendiri:
- klik + geser pada area kosong untuk membuat kotak baru
- klik + geser kotak untuk memindahkannya
- tarik sudut kotak untuk mengubah ukurannya
- Delete/Backspace untuk menghapus kotak terpilih

Label disimpan dalam format YOLO (satu kelas: pisang) di folder dataset.
"""

import os
import shutil
import sys

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(ROOT, "dataset")
IMG_DIR = os.path.join(DATASET, "images", "train")
LBL_DIR = os.path.join(DATASET, "labels", "train")
MODEL_PATH = os.path.join(ROOT, "yolov8n.pt")
KELAS = "pisang"
EKSTENSI = (".jpg", ".jpeg", ".png", ".bmp")


def daftar_gambar():
    """Semua gambar di proyek, kecuali folder hasil training."""
    hasil = []
    for akar, folder, berkas in os.walk(ROOT):
        folder[:] = [
            f for f in folder
            if f not in ("dataset", "runs", "__pycache__", ".git")
        ]
        for f in berkas:
            if f.lower().endswith(EKSTENSI):
                hasil.append(
                    os.path.relpath(os.path.join(akar, f), ROOT).replace("\\", "/")
                )
    return sorted(hasil, key=str.lower)


def jalur_label(relatif):
    return os.path.join(
        LBL_DIR, os.path.splitext(relatif)[0] + ".txt"
    )


def jalur_gambar_dataset(relatif):
    return os.path.join(IMG_DIR, relatif)


def iou(a, b):
    ax0, ay0 = a["cx"] - a["w"] / 2, a["cy"] - a["h"] / 2
    ax1, ay1 = a["cx"] + a["w"] / 2, a["cy"] + a["h"] / 2
    bx0, by0 = b["cx"] - b["w"] / 2, b["cy"] - b["h"] / 2
    bx1, by1 = b["cx"] + b["w"] / 2, b["cy"] + b["h"] / 2
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    luas_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    luas_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return inter / (luas_a + luas_b - inter) if luas_a + luas_b else 0.0


def kotak_dari_xyxy(x0, y0, x1, y1, lebar, tinggi, conf=None, sumber="manual"):
    cx = ((x0 + x1) / 2) / lebar
    cy = ((y0 + y1) / 2) / tinggi
    w = abs(x1 - x0) / lebar
    h = abs(y1 - y0) / tinggi
    return {
        "cx": min(1.0, max(0.0, cx)),
        "cy": min(1.0, max(0.0, cy)),
        "w": min(1.0, max(0.0, w)),
        "h": min(1.0, max(0.0, h)),
        "conf": conf,
        "sumber": sumber,
    }


class Kanvas(QtWidgets.QWidget):
    boxesChanged = QtCore.pyqtSignal()
    selectionChanged = QtCore.pyqtSignal()

    def __init__(self, induk=None):
        super().__init__(induk)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMinimumSize(480, 380)
        self.gambar = None
        self.rgb = None
        self.boxes = []
        self.terpilih = -1
        self.mode = None
        self.awal = None
        self.kotak_sementara = None
        self.sudut = -1
        self.scale = 1.0
        self.ox = self.oy = 0
        self.dw = self.dh = 1

    def atur_gambar(self, path):
        img = cv2.imread(path)
        if img is None:
            self.gambar = self.rgb = None
        else:
            self.gambar = img
            self.rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self.terpilih = -1
        self.update()

    def set_boxes(self, boxes):
        self.boxes = boxes
        self.terpilih = -1
        self.boxesChanged.emit()
        self.update()

    def pilih(self, indeks):
        self.terpilih = indeks
        self.selectionChanged.emit()
        self.update()

    def paintEvent(self, event):
        qp = QtGui.QPainter(self)
        qp.fillRect(self.rect(), QtGui.QColor(32, 34, 38))
        if self.rgb is None:
            qp.setPen(QtGui.QColor(180, 185, 190))
            qp.drawText(self.rect(), QtCore.Qt.AlignCenter, "Belum ada gambar")
            return
        h, w = self.rgb.shape[:2]
        self.scale = min(self.width() / w, self.height() / h)
        self.dw, self.dh = max(1, int(w * self.scale)), max(1, int(h * self.scale))
        self.ox = (self.width() - self.dw) // 2
        self.oy = (self.height() - self.dh) // 2
        qimg = QtGui.QImage(
            self.rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888
        )
        qp.drawImage(QtCore.QRect(self.ox, self.oy, self.dw, self.dh), qimg)

        for i, b in enumerate(self._semua_kotak()):
            x0, y0, x1, y1 = self.ke_widget(b)
            warna = (
                QtGui.QColor(255, 205, 70)
                if i == self.terpilih
                else QtGui.QColor(70, 220, 130)
            )
            if b.get("sumber") == "yolo":
                warna = (
                    QtGui.QColor(255, 170, 60)
                    if i == self.terpilih
                    else QtGui.QColor(90, 190, 255)
                )
            qp.setPen(QtGui.QPen(warna, 2))
            qp.drawRect(QtCore.QRect(x0, y0, x1 - x0, y1 - y0))
            label = str(i + 1)
            if b.get("conf") is not None:
                label += f" {float(b['conf']):.2f}"
            qp.setPen(QtGui.QPen(warna, 1))
            qp.drawText(x0 + 3, max(12, y0 - 4), label)
            if i == self.terpilih:
                for sx, sy in self.sudutkan(x0, y0, x1, y1):
                    qp.fillRect(
                        QtCore.QRect(sx - 4, sy - 4, 8, 8),
                        QtGui.QBrush(QtGui.QColor(255, 255, 255)),
                    )

    def _semua_kotak(self):
        if self.kotak_sementara is not None:
            return self.boxes + [self.kotak_sementara]
        return self.boxes

    def ke_widget(self, b):
        x0 = self.ox + (b["cx"] - b["w"] / 2) * self.dw
        y0 = self.oy + (b["cy"] - b["h"] / 2) * self.dh
        x1 = self.ox + (b["cx"] + b["w"] / 2) * self.dw
        y1 = self.oy + (b["cy"] + b["h"] / 2) * self.dh
        return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))

    def sudutkan(self, x0, y0, x1, y1):
        return [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]

    def ke_normal(self, pos):
        x = (pos.x() - self.ox) / self.dw
        y = (pos.y() - self.oy) / self.dh
        return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))

    def cari_sudut(self, pos, x0, y0, x1, y1):
        for i, (sx, sy) in enumerate(self.sudutkan(x0, y0, x1, y1)):
            if abs(pos.x() - sx) <= 8 and abs(pos.y() - sy) <= 8:
                return i
        return -1

    def mousePressEvent(self, e):
        if self.rgb is None or e.button() != QtCore.Qt.LeftButton:
            return
        for i in range(len(self.boxes) - 1, -1, -1):
            b = self.boxes[i]
            x0, y0, x1, y1 = self.ke_widget(b)
            if x0 - 8 <= e.pos().x() <= x1 + 8 and y0 - 8 <= e.pos().y() <= y1 + 8:
                self.pilih(i)
                sx = self.cari_sudut(e.pos(), x0, y0, x1, y1)
                if sx >= 0:
                    self.mode, self.sudut = "resize", sx
                else:
                    self.mode, self.sudut = "move", -1
                self.awal = (self.ke_normal(e.pos()), dict(self.boxes[i]))
                return
        self.pilih(-1)
        x, y = self.ke_normal(e.pos())
        self.mode = "new"
        self.awal = ((x, y), None)
        self.kotak_sementara = kotak_dari_xyxy(x, y, x, y, 1, 1)
        self.update()

    def mouseMoveEvent(self, e):
        if self.mode is None or self.awal is None:
            return
        x, y = self.ke_normal(e.pos())
        if self.mode == "new":
            x0, y0 = self.awal[0]
            self.kotak_sementara = kotak_dari_xyxy(
                x0 * self.dw, y0 * self.dh, x * self.dw, y * self.dh,
                self.dw, self.dh,
            )
        else:
            b = self.boxes[self.terpilih]
            ax, ay = self.awal[0]
            lama = self.awal[1]
            if self.mode == "move":
                b["cx"] = min(1.0, max(0.0, lama["cx"] + (x - ax)))
                b["cy"] = min(1.0, max(0.0, lama["cy"] + (y - ay)))
            else:
                x0 = lama["cx"] - lama["w"] / 2
                y0 = lama["cy"] - lama["h"] / 2
                x1 = lama["cx"] + lama["w"] / 2
                y1 = lama["cy"] + lama["h"] / 2
                if self.sudut % 2 == 1:
                    x1 = x
                else:
                    x0 = x
                if self.sudut >= 2:
                    y1 = y
                else:
                    y0 = y
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
                b.update(kotak_dari_xyxy(
                    x0 * self.dw, y0 * self.dh, x1 * self.dw, y1 * self.dh,
                    self.dw, self.dh,
                ))
            self.boxesChanged.emit()
        self.update()

    def mouseReleaseEvent(self, e):
        if self.mode == "new" and self.kotak_sementara is not None:
            b = self.kotak_sementara
            if b["w"] >= 0.012 and b["h"] >= 0.012:
                self.boxes.append(b)
                self.pilih(len(self.boxes) - 1)
                self.boxesChanged.emit()
            self.kotak_sementara = None
        self.mode = None
        self.awal = None
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
            self.hapus_terpilih()
        else:
            super().keyPressEvent(e)

    def hapus_terpilih(self):
        if 0 <= self.terpilih < len(self.boxes):
            del self.boxes[self.terpilih]
            self.terpilih = -1
            self.boxesChanged.emit()
            self.selectionChanged.emit()
            self.update()


class JendelaAnotasi(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Alat bantu anotasi pisang (YOLO + HSV)")
        self.resize(1360, 820)
        self.model = None
        self.indeks_banana = None
        self.gambar_saat_ini = None
        self.path_saat_ini = None
        self.boxes = []

        self.daftar = QtWidgets.QListWidget()
        self.daftar.setMinimumWidth(300)
        self.daftar.currentRowChanged.connect(self.buka_gambar)
        self.muat_daftar()

        self.kanvas = Kanvas()
        self.kanvas.boxesChanged.connect(self.perbarui_daftar_kotak)

        self.daftar_kotak = QtWidgets.QListWidget()
        self.daftar_kotak.currentRowChanged.connect(self.kanvas.pilih)

        self.label_jumlah = QtWidgets.QLabel("Jumlah kotak: 0")
        self.label_info = QtWidgets.QLabel(
            "Tarik pada gambar untuk membuat kotak. Klik kotak untuk memindah, "
            "tarik sudutnya untuk mengubah ukuran. Delete = hapus."
        )
        self.label_info.setWordWrap(True)

        self.spin_conf = QtWidgets.QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.90)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.15)

        tombol_usul = QtWidgets.QPushButton("Usulkan dengan YOLO")
        tombol_usul.clicked.connect(self.usulkan)
        tombol_hapus = QtWidgets.QPushButton("Hapus kotak terpilih")
        tombol_hapus.clicked.connect(self.kanvas.hapus_terpilih)
        tombol_kosong = QtWidgets.QPushButton("Hapus semua")
        tombol_kosong.clicked.connect(self.hapus_semua)
        tombol_simpan = QtWidgets.QPushButton("Simpan label")
        tombol_simpan.clicked.connect(self.simpan)
        tombol_simpan_lanjut = QtWidgets.QPushButton("Simpan & berikutnya")
        tombol_simpan_lanjut.clicked.connect(self.simpan_berikutnya)

        kanan = QtWidgets.QVBoxLayout()
        kanan.addWidget(self.label_jumlah)
        kanan.addWidget(self.daftar_kotak)
        kanan.addWidget(tombol_usul)
        kanan.addWidget(QtWidgets.QLabel("Confidence usulan"))
        kanan.addWidget(self.spin_conf)
        kanan.addWidget(tombol_hapus)
        kanan.addWidget(tombol_kosong)
        kanan.addWidget(tombol_simpan)
        kanan.addWidget(tombol_simpan_lanjut)
        kanan.addWidget(self.label_info)
        panel_kanan = QtWidgets.QWidget()
        panel_kanan.setLayout(kanan)
        panel_kanan.setMinimumWidth(265)
        panel_kanan.setMaximumWidth(320)

        tengah = QtWidgets.QVBoxLayout()
        tengah.addWidget(self.kanvas)
        widget_tengah = QtWidgets.QWidget()
        widget_tengah.setLayout(tengah)

        utama = QtWidgets.QHBoxLayout()
        utama.addWidget(self.daftar)
        utama.addWidget(widget_tengah, 1)
        utama.addWidget(panel_kanan)
        wadah = QtWidgets.QWidget()
        wadah.setLayout(utama)
        self.setCentralWidget(wadah)

        shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+S"), self)
        shortcut.activated.connect(self.simpan)

        if self.daftar.count():
            self.daftar.setCurrentRow(0)

    def muat_daftar(self):
        self.daftar.clear()
        for f in daftar_gambar():
            self.daftar.addItem(f)

    def buka_gambar(self, baris):
        if baris < 0 or baris >= self.daftar.count():
            return
        relatif = self.daftar.item(baris).text()
        self.path_saat_ini = os.path.join(ROOT, relatif.replace("/", os.sep))
        self.gambar_saat_ini = cv2.imread(self.path_saat_ini)
        if self.gambar_saat_ini is None:
            self.statusBar().showMessage(f"Gagal membaca {relatif}")
            return
        self.kanvas.atur_gambar(self.path_saat_ini)
        lp = jalur_label(relatif)
        self.boxes = []
        if os.path.exists(lp):
            try:
                with open(lp, "r", encoding="utf-8") as f:
                    for baris_label in f:
                        bagian = baris_label.split()
                        if len(bagian) >= 5:
                            self.boxes.append({
                                "cx": float(bagian[1]),
                                "cy": float(bagian[2]),
                                "w": float(bagian[3]),
                                "h": float(bagian[4]),
                                "conf": None,
                                "sumber": "label",
                            })
            except Exception as e:
                self.statusBar().showMessage(f"Gagal membaca label: {e}")
        else:
            self.usulkan(auto=True)
        self.kanvas.set_boxes(self.boxes)
        self.statusBar().showMessage(
            f"{relatif}  |  {self.gambar_saat_ini.shape[1]}x"
            f"{self.gambar_saat_ini.shape[0]}  |  "
            f"{'label sudah ada' if os.path.exists(lp) else 'usulan YOLO'}"
        )

    def pastikan_model(self):
        if self.model is not None:
            return True
        try:
            from ultralytics import YOLO
            model = YOLO(MODEL_PATH)
            idx = next(
                i for i, n in model.names.items()
                if "banana" in str(n).lower()
            )
            self.model, self.indeks_banana = model, idx
            return True
        except Exception as e:
            self.statusBar().showMessage(f"Model YOLO gagal dimuat: {e}")
            return False

    def usulkan(self, auto=False):
        if self.gambar_saat_ini is None:
            return
        if not self.pastikan_model():
            return
        try:
            hasil = self.model.predict(
                self.path_saat_ini,
                conf=float(self.spin_conf.value()),
                classes=[self.indeks_banana],
                verbose=False,
            )[0]
        except Exception as e:
            self.statusBar().showMessage(f"YOLO gagal: {e}")
            return
        h, w = self.gambar_saat_ini.shape[:2]
        ditambah = 0
        for box in hasil.boxes:
            x0, y0, x1, y1 = [float(v) for v in box.xyxy[0].tolist()]
            b = kotak_dari_xyxy(
                x0, y0, x1, y1, w, h,
                conf=float(box.conf[0]), sumber="yolo",
            )
            if any(iou(b, lama) > 0.85 for lama in self.boxes):
                continue
            self.boxes.append(b)
            ditambah += 1
        self.kanvas.set_boxes(self.boxes)
        self.statusBar().showMessage(
            f"YOLO menambahkan {ditambah} kotak usulan "
            f"(conf >= {self.spin_conf.value():.2f})"
        )

    def hapus_semua(self):
        self.boxes.clear()
        self.kanvas.set_boxes(self.boxes)

    def perbarui_daftar_kotak(self):
        self.daftar_kotak.clear()
        for i, b in enumerate(self.boxes, 1):
            conf = "" if b.get("conf") is None else f" {float(b['conf']):.2f}"
            sumber = b.get("sumber", "manual")
            self.daftar_kotak.addItem(
                f"{i:2d} [{sumber}]{conf}  "
                f"({b['cx']:.3f}, {b['cy']:.3f}, {b['w']:.3f}, {b['h']:.3f})"
            )
        self.label_jumlah.setText(f"Jumlah kotak: {len(self.boxes)}")

    def simpan(self, lanjut=False):
        if not self.path_saat_ini:
            return False
        relatif = os.path.relpath(self.path_saat_ini, ROOT).replace("\\", "/")
        lp = jalur_label(relatif)
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        try:
            with open(lp, "w", encoding="utf-8") as f:
                for b in self.boxes:
                    f.write(
                        f"0 {b['cx']:.6f} {b['cy']:.6f} "
                        f"{b['w']:.6f} {b['h']:.6f}\n"
                    )
            tujuan = jalur_gambar_dataset(relatif)
            os.makedirs(os.path.dirname(tujuan), exist_ok=True)
            shutil.copy2(self.path_saat_ini, tujuan)
            with open(os.path.join(DATASET, "classes.txt"), "w", encoding="utf-8") as f:
                f.write(KELAS + "\n")
            with open(os.path.join(DATASET, "data.yaml"), "w", encoding="utf-8") as f:
                f.write(
                    "path: dataset\n"
                    "train: images/train\n"
                    "val: images/train\n"
                    "nc: 1\n"
                    "names:\n"
                    f"  0: {KELAS}\n"
                )
        except Exception as e:
            self.statusBar().showMessage(f"Gagal menyimpan: {e}")
            return False
        self.statusBar().showMessage(
            f"Tersimpan: {len(self.boxes)} kotak -> {lp}"
        )
        if lanjut:
            baris = self.daftar.currentRow() + 1
            if baris < self.daftar.count():
                self.daftar.setCurrentRow(baris)
        return True

    def simpan_berikutnya(self):
        self.simpan(lanjut=True)


def main():
    app = QtWidgets.QApplication(sys.argv)
    jendela = JendelaAnotasi()
    jendela.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
