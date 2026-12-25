# -*- coding: utf-8 -*-
"""
bang_nhap_v1.py — BẢNG NHẬP THÔNG SỐ CHÂN VỊT để kỹ sư tự điền (giống Spreadsheet "PropParams" của FreeCAD).

Có hai lớp:
    BangNhap       : chính cái bảng (QTableWidget). Bố cục giống Sheet_Builder_v5:
                     phần trên là THÔNG SỐ CHUNG (D, Z, hub_d, hub_l, mặt cắt, chiều quay),
                     phần dưới là BẢNG TIẾT DIỆN, mỗi trạm một dòng: r/R, c/D, P/D, skew, rake/D, t/c, f/c.
    KhungBangNhap  : bảng + hàng nút (bảng trống, ví dụ, thêm/xoá trạm, mở/lưu CSV, kiểm tra, dựng cánh)
                     + dòng thông báo. Bấm "Dựng cánh" mà bảng hợp lệ thì phát tín hiệu yeu_cau_dung(dict).

Dùng trong app:
    from bang_nhap_v1 import KhungBangNhap
    from sinh_canh_v2 import sinh_chan_vit

    self.khung_nhap = KhungBangNhap()
    self.khung_nhap.yeu_cau_dung.connect(self.dung_tu_bang)       # def dung_tu_bang(self, kq): ...
    # trong dung_tu_bang:  cv = sinh_chan_vit(kq["bang"], kieu=kq["kieu"], quay_phai=kq["quay_phai"])

Trong bảng: gõ số với dấu chấm hoặc dấu phẩy đều được (0.25 hay 0,25). Ctrl+V dán cả khối ô chép từ Excel,
Ctrl+C chép vùng chọn, Delete xoá vùng chọn. Ô lỗi tô đỏ nhạt, ô nên xem lại tô vàng nhạt; rê chuột lên ô để đọc lý do.
Chạy thử riêng:  python bang_nhap_v1.py
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import csv
import html
import math

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from scipy.interpolate import PchipInterpolator

# ------------------------------------------------------------------ bố cục bảng
CHUNG = [("D", tr("đường kính chân vịt [mm]")), ("Z", tr("số cánh")),
         ("hub_d", tr("đường kính hub [mm]")), ("hub_l", tr("chiều dài hub [mm]"))]
COT = [("rR", "r/R"), ("cD", "c/D"), ("PD", "P/D"), ("sk", "skew [°]"), ("rk", "rake/D"), ("tc", "t/c"), ("fc", "f/c")]
GIAI_THICH = {"rR": tr("bán kính trạm / bán kính chân vịt"), "cD": tr("dây cung / đường kính"), "PD": tr("bước / đường kính"),
              "sk": tr("độ xiên, tính bằng độ"), "rk": tr("độ nghiêng / đường kính (dương = nghiêng về phía sau)"),
              "tc": tr("bề dày lớn nhất / dây cung"), "fc": tr("độ vồng lớn nhất / dây cung")}
MAT_CAT = [("NACA 66 mod, a = 0.8", "table"), (tr("NACA 4 số"), "formula")]      # (chữ hiện ra, kieu của sinh_canh)
CHIEU_QUAY = [(tr("phải"), True), (tr("trái"), False)]
DONG_CHUNG, DONG_MAT_CAT, DONG_QUAY, DONG_DAU_BANG, DONG_TRAM = 1, 5, 6, 8, 9   # số thứ tự dòng (đếm từ 0)
CHU_COT = "ABCDEFGH"
MAU_NHAN, MAU_LOI, MAU_XEM_LAI = "#f0efec", "#fbd3d0", "#fdecc8"
MAU_CHU_O = "#1f1f1f"                                   # chữ trong ô luôn tối: Windows chế độ tối mặc định chữ trắng, nền ô thì sáng

# DTMB 4119 (đúng bảng của Sheet_Builder_v5): r/R, c/D, P/D, skew, rake/D, t/c, f/c
VI_DU_4119 = {"D": 304.8, "Z": 3, "hub_d": 60.96, "hub_l": 198.12, "kieu": "table", "quay_phai": True, "tram": [
    (0.20, 0.3200, 1.105, 0.0, 0.0, 0.2055, 0.01429), (0.30, 0.3625, 1.102, 0.0, 0.0, 0.1553, 0.02318),
    (0.40, 0.4048, 1.098, 0.0, 0.0, 0.1180, 0.02303), (0.50, 0.4392, 1.093, 0.0, 0.0, 0.09016, 0.02182),
    (0.60, 0.4610, 1.088, 0.0, 0.0, 0.06960, 0.02072), (0.70, 0.4622, 1.084, 0.0, 0.0, 0.05418, 0.02003),
    (0.80, 0.4347, 1.081, 0.0, 0.0, 0.04206, 0.01967), (0.90, 0.3613, 1.079, 0.0, 0.0, 0.03321, 0.01817),
    (0.95, 0.2775, 1.077, 0.0, 0.0, 0.03228, 0.01631), (1.00, 0.0000, 1.075, 0.0, 0.0, 0.03160, 0.01175)]}


# ------------------------------------------------------------------ phần kiểm tra số liệu (không dính tới giao diện)
def doc_so(chu):
    """Chuỗi người dùng gõ -> số thực. Nhận cả dấu phẩy thập phân. Không phải số thì trả về None."""
    chu = str(chu).strip().replace(" ", "").replace(",", ".")
    try:
        so = float(chu)
    except ValueError:
        return None
    return so if math.isfinite(so) else None


def kiem_tra_so_lieu(chung, tram):
    """
    chung: {"D": chuỗi, "Z": chuỗi, "hub_d": chuỗi, "hub_l": chuỗi}
    tram : list, mỗi phần tử là list 7 chuỗi theo thứ tự của COT. Dòng chưa điền gì ngoài skew, rake được bỏ qua.
    Trả về (so, loi, xem_lai):
        so      = (dict số chung, mảng (số trạm, 7), list chỉ số dòng đã dùng) hoặc None nếu còn lỗi
        loi     = list (vị trí, thông báo): số liệu KHÔNG dựng được cánh
        xem_lai = list (vị trí, thông báo): dựng được nhưng giá trị khác thường
        vị trí  = ("chung", tên) hoặc ("tram", chỉ số dòng trong tram, chỉ số cột)
    """
    loi, xem_lai, gt = [], [], {}
    for ten, _ in CHUNG:
        chu = str(chung.get(ten, "")).strip()
        so = doc_so(chu)
        if chu == "":
            loi.append((("chung", ten), tr("chưa điền")))
        elif so is None:
            loi.append((("chung", ten), tr("\"%s\" không phải là số") % chu))
        elif so <= 0:
            loi.append((("chung", ten), tr("phải lớn hơn 0")))
        else:
            gt[ten] = so
    if "Z" in gt:
        if abs(gt["Z"] - round(gt["Z"])) > 1e-9 or not 2 <= gt["Z"] <= 8:
            loi.append((("chung", "Z"), tr("số cánh phải là số nguyên từ 2 đến 8")))
            del gt["Z"]
        else:
            gt["Z"] = int(round(gt["Z"]))
    if "D" in gt and "hub_d" in gt:
        xh = gt["hub_d"]/gt["D"]
        if xh >= 0.6:
            loi.append((("chung", "hub_d"), tr("hub bằng %.0f %% đường kính chân vịt: không còn chỗ cho cánh") % (100*xh)))
        elif not 0.10 <= xh <= 0.35:
            xem_lai.append((("chung", "hub_d"), tr("hub/D = %.3f, thường nằm trong 0.15 đến 0.30") % xh))

    dung, so_tram, hong = [], [], False
    for i, dong in enumerate(tram):
        dong = [str(c).strip() for c in dong]
        if not any(dong[j] for j in (0, 1, 2, 5, 6)):
            continue                                    # dòng chưa dùng (chỉ có số 0 điền sẵn ở skew, rake): bỏ qua
        so = []
        for j, chu in enumerate(dong):
            v = doc_so(chu)
            if chu == "":
                loi.append((("tram", i, j), tr("chưa điền")))
            elif v is None:
                loi.append((("tram", i, j), tr("\"%s\" không phải là số") % chu))
            so.append(v)
        hong = hong or any(v is None for v in so)
        dung.append(i)
        so_tram.append(so)
    if len(dung) < 4:
        loi.append((("tram", dung[0] if dung else 0, 0), tr("cần ít nhất 4 trạm (đang có %d)") % len(dung)))

    cuoi = len(so_tram) - 1
    truoc = None
    for k, (i, (rR, cD, PD, sk, rk, tc, fc)) in enumerate(zip(dung, so_tram)):
        if rR is not None:
            if not 0 < rR <= 1.0 + 1e-9:
                loi.append((("tram", i, 0), tr("r/R phải nằm trong (0 ; 1]")))
            elif truoc is not None and rR <= truoc:
                loi.append((("tram", i, 0), tr("r/R phải tăng dần từ gốc ra mũi (dòng trên là %g)") % truoc))
            truoc = rR
        if cD is not None:
            mui = k == cuoi and rR is not None and rR >= 0.999
            if cD < 0:
                loi.append((("tram", i, 1), tr("dây cung không được âm")))
            elif cD == 0 and not mui:
                loi.append((("tram", i, 1), tr("c/D = 0 chỉ được phép ở trạm mũi r/R = 1")))
            elif cD > 1.0:
                xem_lai.append((("tram", i, 1), tr("dây cung lớn hơn cả đường kính")))
        if PD is not None:
            if PD <= 0:
                loi.append((("tram", i, 2), tr("P/D phải lớn hơn 0")))
            elif not 0.3 <= PD <= 2.5:
                xem_lai.append((("tram", i, 2), tr("P/D thường nằm trong 0.5 đến 1.6")))
        if sk is not None and abs(sk) > 60:
            xem_lai.append((("tram", i, 3), tr("độ xiên trên 60°: kiểm tra đơn vị (độ, không phải radian hay mm)")))
        if rk is not None and abs(rk) > 0.3:
            xem_lai.append((("tram", i, 4), tr("rake/D lớn: cột này là tỉ số với đường kính, không phải độ")))
        if tc is not None:
            if tc <= 0:
                loi.append((("tram", i, 5), tr("t/c phải lớn hơn 0")))
            elif tc > 0.30:
                xem_lai.append((("tram", i, 5), tr("bề dày trên 30 % dây cung")))
        if fc is not None:
            if fc < 0:
                xem_lai.append((("tram", i, 6), tr("độ vồng âm: mặt cắt cong ngược về phía mặt đẩy")))
            elif fc > 0.08:
                xem_lai.append((("tram", i, 6), tr("độ vồng trên 8 % dây cung")))
    if not loi and so_tram[-1][0] < 0.999:
        xem_lai.append((("tram", dung[-1], 0), tr("trạm cuối chưa tới mũi (r/R = 1): cánh sẽ bị cụt phẳng ở đây")))
    if loi or hong:
        return None, loi, xem_lai
    return (gt, np.array(so_tram, float), dung), loi, xem_lai


def thanh_bang(gt, so_tram, chen_goc=True):
    """
    Số đã kiểm tra -> bảng tham số mà sinh_canh_v2.sinh_chan_vit() nhận, kèm ghi chú.
    chen_goc: nếu trạm đầu không nằm trong hub thì tự thêm một trạm gốc chìm trong hub (chép số của trạm đầu),
              giống RR1_OVERRIDE của Sheet_Builder_v5, để gốc cánh cắm vào hub chứ không hở.
    """
    ghi_chu = []
    so_tram = np.array(so_tram, float)
    xh = gt["hub_d"]/gt["D"]
    if chen_goc and so_tram[0, 0] > xh - 0.015 and xh - 0.02 > 0:
        goc = so_tram[0].copy()
        goc[0] = round(xh - 0.02, 6)
        so_tram = np.vstack([goc, so_tram])
        ghi_chu.append(tr("Đã thêm trạm gốc r/R = %g nằm trong hub (chép số của trạm đầu) để gốc cánh cắm vào hub.") % goc[0])
    bang = {"D": gt["D"], "Z": gt["Z"], "hub_d": gt["hub_d"], "hub_l": gt["hub_l"]}
    for j, (ten, _) in enumerate(COT):
        bang[ten] = [float(v) for v in so_tram[:, j]]
    return bang, ghi_chu


def tom_tat(bang):
    """Vài con số để kỹ sư soát nhanh: tỉ số mặt đĩa suy từ bảng dây cung, và giá trị tại 0.7R."""
    rR, cD = np.array(bang["rR"]), np.array(bang["cD"])
    x = np.linspace(max(bang["hub_d"]/bang["D"], rR[0]), rR[-1], 400)
    c = np.maximum(PchipInterpolator(rR, cD)(x), 0.0)
    tich_phan = float(np.sum(0.5*(c[1:] + c[:-1])*np.diff(x)))
    tai = lambda ten: float(PchipInterpolator(rR, np.array(bang[ten]))(0.7)) if rR[0] <= 0.7 <= rR[-1] else float("nan")
    return {"AeA0": 2.0*bang["Z"]*tich_phan/math.pi, "PD_07": tai("PD"), "cD_07": tai("cD"), "tc_07": tai("tc"),
            "hub_D": bang["hub_d"]/bang["D"], "so_tram": len(rR)}


# ------------------------------------------------------------------ cái bảng
class BangNhap(QTableWidget):
    """Bảng nhập thông số. Sau kiem_tra(): self.loi và self.xem_lai là list chuỗi dạng "C12 (c/D): lý do"."""
    da_doi = Signal()                                   # phát mỗi khi người dùng sửa một ô

    def __init__(self, so_tram=10, parent=None):
        super().__init__(0, len(CHU_COT), parent)
        self.loi, self.xem_lai = [], []
        self.o_mat_cat = self.o_quay = None
        self.setSelectionMode(QAbstractItemView.ContiguousSelection)
        self.verticalHeader().setDefaultSectionSize(24)   # dòng thấp để thấy được nhiều trạm
        self.itemChanged.connect(self._o_doi)
        self.tao_mau(so_tram)

    # ---------- dựng bảng
    def _nhan(self, dong, cot, chu, dam=False, goi_y=""):
        o = QTableWidgetItem(chu)
        o.setFlags(Qt.ItemIsEnabled)                    # không sửa, không chọn được
        o.setBackground(QBrush(QColor(MAU_NHAN)))
        o.setForeground(QBrush(QColor(MAU_CHU_O)))
        o.setToolTip(goi_y)
        if dam:
            f = o.font()
            f.setBold(True)
            o.setFont(f)
        self.setItem(dong, cot, o)

    def _o(self, dong, cot, chu=""):
        o = QTableWidgetItem(chu)
        o.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        o.setBackground(QBrush(Qt.white))
        o.setForeground(QBrush(QColor(MAU_CHU_O)))
        self.setItem(dong, cot, o)

    def _dong_tram(self, dong, gia_tri=None):
        self._nhan(dong, 0, str(dong - DONG_TRAM + 1))
        for j in range(len(COT)):
            self._o(dong, j + 1, "" if gia_tri is None else gia_tri[j])

    def tao_mau(self, so_tram=10):
        """Xoá hết và dựng lại bảng trống: r/R điền sẵn các trạm chuẩn, skew và rake/D điền sẵn 0."""
        self.blockSignals(True)
        self.setRowCount(0)                             # bỏ mọi ô cũ (kể cả hai ô chọn)
        self.setRowCount(DONG_TRAM + so_tram)
        self.setHorizontalHeaderLabels(list(CHU_COT))
        self._nhan(0, 0, tr("THÔNG SỐ CHUNG"), dam=True)
        self.setSpan(0, 0, 1, len(CHU_COT))
        for k, (ten, chu_thich) in enumerate(CHUNG):
            self._nhan(DONG_CHUNG + k, 0, ten, dam=True)
            self._o(DONG_CHUNG + k, 1)
            self._nhan(DONG_CHUNG + k, 2, chu_thich)
            self.setSpan(DONG_CHUNG + k, 2, 1, len(CHU_COT) - 2)
        self.o_mat_cat, self.o_quay = QComboBox(), QComboBox()
        for o, dong, ten, ds, chu_thich in ((self.o_mat_cat, DONG_MAT_CAT, tr("mặt cắt"), MAT_CAT, tr("họ mặt cắt dùng cho mọi trạm")),
                                            (self.o_quay, DONG_QUAY, tr("chiều quay"), CHIEU_QUAY,
                                             tr("nhìn từ sau đuôi tàu tới: phải = cùng chiều kim đồng hồ"))):
            o.addItems([chu for chu, _ in ds])
            o.currentIndexChanged.connect(lambda _=0: self.da_doi.emit())
            self._nhan(dong, 0, ten, dam=True)
            self.setCellWidget(dong, 1, o)
            self.setSpan(dong, 1, 1, 2)
            self._nhan(dong, 3, chu_thich)
            self.setSpan(dong, 3, 1, len(CHU_COT) - 3)
        self._nhan(DONG_DAU_BANG - 1, 0, "")
        self.setSpan(DONG_DAU_BANG - 1, 0, 1, len(CHU_COT))
        self._nhan(DONG_DAU_BANG, 0, tr("TRẠM"), dam=True)
        for j, (ten, chu) in enumerate(COT):
            self._nhan(DONG_DAU_BANG, j + 1, chu, dam=True, goi_y=GIAI_THICH[ten])
            self.item(DONG_DAU_BANG, j + 1).setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        chuan = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
        rR = chuan if so_tram == len(chuan) else np.round(np.linspace(0.2, 1.0, so_tram), 4)
        for i in range(so_tram):
            self._dong_tram(DONG_TRAM + i, ["%g" % rR[i], "", "", "0", "0", "", ""])
        self.setColumnWidth(0, 96)
        for j in range(1, len(CHU_COT)):
            self.setColumnWidth(j, 88)
        self.loi, self.xem_lai = [], []
        self.blockSignals(False)
        self.setCurrentCell(DONG_CHUNG, 1)

    def dien(self, du_lieu):
        """Điền cả bảng từ dict {"D", "Z", "hub_d", "hub_l", "kieu", "quay_phai", "tram": [(7 số), ...]}."""
        self.tao_mau(len(du_lieu["tram"]))
        self.blockSignals(True)
        for k, (ten, _) in enumerate(CHUNG):
            if ten in du_lieu:
                self.item(DONG_CHUNG + k, 1).setText("%g" % du_lieu[ten] if not isinstance(du_lieu[ten], str) else du_lieu[ten])
        self.o_mat_cat.setCurrentIndex([k for _, k in MAT_CAT].index(du_lieu.get("kieu", "table")))
        self.o_quay.setCurrentIndex(0 if du_lieu.get("quay_phai", True) else 1)
        for i, dong in enumerate(du_lieu["tram"]):
            for j, v in enumerate(dong):
                self.item(DONG_TRAM + i, j + 1).setText(v if isinstance(v, str) else "%g" % v)
        self.blockSignals(False)

    def dien_vi_du(self):
        self.dien(VI_DU_4119)

    def so_tram(self):
        return self.rowCount() - DONG_TRAM

    def them_tram(self):
        self.blockSignals(True)
        self.insertRow(self.rowCount())
        self._dong_tram(self.rowCount() - 1, ["", "", "", "0", "0", "", ""])
        self.blockSignals(False)

    def xoa_tram(self):
        """Xoá dòng trạm đang chọn (không chọn dòng trạm nào thì xoá dòng cuối). Luôn giữ lại ít nhất 4 dòng."""
        if self.so_tram() <= 4:
            return False
        dong = self.currentRow() if self.currentRow() >= DONG_TRAM else self.rowCount() - 1
        self.blockSignals(True)
        self.removeRow(dong)
        for d in range(DONG_TRAM, self.rowCount()):     # đánh lại số thứ tự trạm
            self.item(d, 0).setText(str(d - DONG_TRAM + 1))
        self.blockSignals(False)
        return True

    # ---------- đọc và kiểm tra
    def _chu(self, dong, cot):
        o = self.item(dong, cot)
        return o.text().strip() if o is not None else ""

    def _sua_duoc(self, dong, cot):
        o = self.item(dong, cot)
        return o is not None and bool(o.flags() & Qt.ItemIsEditable)

    def _tho(self):
        chung = {ten: self._chu(DONG_CHUNG + k, 1) for k, (ten, _) in enumerate(CHUNG)}
        tram = [[self._chu(d, j + 1) for j in range(len(COT))] for d in range(DONG_TRAM, self.rowCount())]
        return chung, tram

    def _vi_tri(self, vt):
        if vt[0] == "chung":
            return DONG_CHUNG + [t for t, _ in CHUNG].index(vt[1]), 1, vt[1]
        return DONG_TRAM + vt[1], vt[2] + 1, COT[vt[2]][1]

    def kiem_tra(self):
        """Soát cả bảng, tô ô lỗi / ô nên xem lại, cập nhật self.loi và self.xem_lai. Trả về True nếu dựng được cánh."""
        so, loi, xem_lai = kiem_tra_so_lieu(*self._tho())
        self.blockSignals(True)
        for d in range(self.rowCount()):
            for c in range(self.columnCount()):
                if self._sua_duoc(d, c):
                    self.item(d, c).setBackground(QBrush(Qt.white))
                    self.item(d, c).setToolTip("")
        self.loi, self.xem_lai = [], []
        for ds, mau, ra in ((xem_lai, MAU_XEM_LAI, self.xem_lai), (loi, MAU_LOI, self.loi)):   # lỗi tô sau để đè lên
            for vt, thong_bao in ds:
                d, c, ten = self._vi_tri(vt)
                self.item(d, c).setBackground(QBrush(QColor(mau)))
                self.item(d, c).setToolTip(thong_bao)
                ra.append("%s%d (%s): %s" % (CHU_COT[c], d + 1, ten, thong_bao))
        self.blockSignals(False)
        self._so = so
        return so is not None

    def doc(self, chen_goc=True):
        """
        Bảng còn lỗi -> None (ô lỗi đã được tô, xem self.loi). Bảng hợp lệ -> dict:
            bang      : bảng tham số cho sinh_canh_v2.sinh_chan_vit()
            kieu      : "table" hoặc "formula" (họ mặt cắt đã chọn)
            quay_phai : True / False
            ghi_chu   : list chuỗi (ví dụ việc tự thêm trạm gốc trong hub)
            tom_tat   : dict AeA0, PD_07, cD_07, tc_07, hub_D, so_tram
        """
        if not self.kiem_tra():
            return None
        gt, so_tram, _ = self._so
        bang, ghi_chu = thanh_bang(gt, so_tram, chen_goc)
        tt = tom_tat(bang)
        tt["so_tram"] = len(so_tram)                    # số trạm người dùng điền (chưa kể trạm gốc tự thêm)
        return {"bang": bang, "kieu": MAT_CAT[self.o_mat_cat.currentIndex()][1],
                "quay_phai": CHIEU_QUAY[self.o_quay.currentIndex()][1], "ghi_chu": ghi_chu, "tom_tat": tt}

    def _o_doi(self, o):
        """Người dùng vừa sửa một ô: báo ngay nếu gõ thứ không phải số; các kiểm tra khác chờ kiem_tra()."""
        self.blockSignals(True)
        hong = o.text().strip() != "" and doc_so(o.text()) is None
        o.setBackground(QBrush(QColor(MAU_LOI) if hong else Qt.white))
        o.setToolTip(tr("\"%s\" không phải là số") % o.text().strip() if hong else "")
        self.blockSignals(False)
        self.da_doi.emit()

    # ---------- lưu / mở CSV (đọc được bằng Excel và bằng Sheet_Builder_v5 qua CSV_PATH)
    def luu_csv(self, duong_dan):
        chung, tram = self._tho()
        dau = ["section", "rR", "cD", "PD", "skew_deg", "rake_over_D", "tc", "fc",
               "D_mm", "Z", "hub_d_mm", "hub_l_mm", "mat_cat", "chieu_quay"]
        duoi = [chung[t].replace(",", ".") for t, _ in CHUNG] + [MAT_CAT[self.o_mat_cat.currentIndex()][1],
                                                                  "phai" if CHIEU_QUAY[self.o_quay.currentIndex()][1] else "trai"]
        with open(duong_dan, "w", newline="", encoding="utf-8") as f:
            ghi = csv.writer(f)
            ghi.writerow(dau)
            for i, dong in enumerate(d for d in tram if any(d[j] for j in (0, 1, 2, 5, 6))):
                ghi.writerow([i + 1] + [c.replace(",", ".") for c in dong] + duoi)

    def mo_csv(self, duong_dan):
        """Mở file do luu_csv ghi, hoặc file chỉ có các cột rR, cD, PD, skew_deg, rake_over_D, tc, fc (giữ thông số chung đang có)."""
        with open(duong_dan, "r", newline="", encoding="utf-8-sig") as f:
            dau_dong = f.readline()
            f.seek(0)
            ds = list(csv.DictReader(f, delimiter=";" if dau_dong.count(";") > dau_dong.count(",") else ","))
        if not ds or "rR" not in ds[0]:
            raise ValueError(tr("File không có cột rR: không phải bảng tiết diện"))
        lay = lambda d, ten, mac_dinh="": (d.get(ten) or mac_dinh).strip()
        chung_cu, _ = self._tho()
        du_lieu = {"tram": [[lay(d, "rR"), lay(d, "cD"), lay(d, "PD"), lay(d, "skew_deg", "0"), lay(d, "rake_over_D", "0"),
                             lay(d, "tc"), lay(d, "fc")] for d in ds],
                   "kieu": lay(ds[0], "mat_cat", MAT_CAT[self.o_mat_cat.currentIndex()][1]),
                   "quay_phai": lay(ds[0], "chieu_quay", "phai" if CHIEU_QUAY[self.o_quay.currentIndex()][1] else "trai") != "trai"}
        if du_lieu["kieu"] not in [k for _, k in MAT_CAT]:
            du_lieu["kieu"] = "table"
        for (ten, _), cot in zip(CHUNG, ("D_mm", "Z", "hub_d_mm", "hub_l_mm")):
            du_lieu[ten] = lay(ds[0], cot, chung_cu[ten])
        self.dien(du_lieu)

    # ---------- chép / dán / xoá cả vùng
    def dan(self):
        """Dán khối ô chép từ Excel (các cột cách nhau bằng tab) bắt đầu từ ô đang chọn. Dán quá dòng cuối thì tự thêm trạm."""
        chu = QApplication.clipboard().text().replace("\r\n", "\n").replace("\r", "\n")
        cac_dong = chu.split("\n")
        while cac_dong and cac_dong[-1].strip() == "":
            cac_dong.pop()
        d0, c0 = max(self.currentRow(), 0), max(self.currentColumn(), 0)
        for i, dong in enumerate(cac_dong):
            d = d0 + i
            if d >= self.rowCount():
                if d0 < DONG_TRAM:
                    break
                self.them_tram()
            cac_o = dong.split("\t") if "\t" in dong else (dong.split(";") if ";" in dong else [dong])
            for j, gia_tri in enumerate(cac_o):
                if c0 + j < self.columnCount() and self._sua_duoc(d, c0 + j):
                    self.item(d, c0 + j).setText(gia_tri.strip())

    def chep(self):
        vung = self.selectedRanges()
        if not vung:
            return
        v = vung[0]
        QApplication.clipboard().setText("\n".join("\t".join(self._chu(d, c) for c in range(v.leftColumn(), v.rightColumn() + 1))
                                                   for d in range(v.topRow(), v.bottomRow() + 1)))

    def keyPressEvent(self, su_kien):
        if su_kien.matches(QKeySequence.Paste):
            self.dan()
        elif su_kien.matches(QKeySequence.Copy):
            self.chep()
        elif su_kien.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.state() != QAbstractItemView.EditingState:
            for o in self.selectedItems():
                if o.flags() & Qt.ItemIsEditable:
                    o.setText("")
        else:
            super().keyPressEvent(su_kien)


# ------------------------------------------------------------------ bảng + hàng nút + dòng thông báo
class KhungBangNhap(QWidget):
    """Đặt nguyên khối này vào một QDockWidget. Bấm "Dựng cánh" với bảng hợp lệ -> phát yeu_cau_dung(kết quả của doc())."""
    yeu_cau_dung = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bang = BangNhap()
        self.nhan = QLabel(tr("Điền các ô trắng rồi bấm Kiểm tra. Rê chuột lên tên cột để xem ý nghĩa."))
        self.nhan.setWordWrap(True)
        self.nhan.setTextInteractionFlags(Qt.TextSelectableByMouse)
        hang = QHBoxLayout()
        for chu, ham in ((tr("Bảng trống"), self.bang_trong), (tr("Ví dụ 4119"), self.vi_du), (tr("Thêm trạm"), self.them_tram),
                         (tr("Xoá trạm"), self.xoa_tram), (tr("Mở CSV…"), self.mo), (tr("Lưu CSV…"), self.luu),
                         (tr("Kiểm tra"), self.kiem_tra), (tr("Dựng cánh"), self.dung)):
            nut = QPushButton(chu)
            nut.clicked.connect(ham)
            hang.addWidget(nut)
        hang.addStretch()
        cot = QVBoxLayout(self)
        cot.addLayout(hang)
        cot.addWidget(self.bang, 1)
        cot.addWidget(self.nhan)

    def bao(self, chu):
        self.nhan.setText(chu)

    def _co_so_lieu(self):
        chung, tram = self.bang._tho()
        return any(chung.values()) or any(c for d in tram for c in (d[1], d[2], d[5], d[6]))

    def bang_trong(self, hoi=True):
        if hoi and self._co_so_lieu() and QMessageBox.question(
                self, tr("Bảng trống"), tr("Xoá hết số liệu đang có trong bảng?")) != QMessageBox.Yes:
            return
        self.bang.tao_mau()
        self.bao(tr("Bảng trống. Điền các ô trắng rồi bấm Kiểm tra."))

    def vi_du(self, hoi=True):
        if hoi and self._co_so_lieu() and QMessageBox.question(
                self, tr("Ví dụ 4119"), tr("Thay số liệu đang có bằng bảng DTMB 4119?")) != QMessageBox.Yes:
            return
        self.bang.dien_vi_du()
        self.bao(tr("Đã điền bảng DTMB 4119 làm ví dụ."))

    def them_tram(self):
        self.bang.them_tram()
        self.bang.setCurrentCell(self.bang.rowCount() - 1, 1)

    def xoa_tram(self):
        if not self.bang.xoa_tram():
            self.bao(tr("Bảng cần ít nhất 4 trạm nên không xoá thêm được."))

    def mo(self):
        duong_dan, _ = QFileDialog.getOpenFileName(self, tr("Mở bảng thông số"), "", "CSV (*.csv)")
        if duong_dan:
            try:
                self.bang.mo_csv(duong_dan)
                self.kiem_tra()
            except (OSError, ValueError, KeyError) as e:
                self.bao(tr("Không mở được file: %s") % e)

    def luu(self):
        duong_dan, _ = QFileDialog.getSaveFileName(self, tr("Lưu bảng thông số"), "chan_vit.csv", "CSV (*.csv)")
        if duong_dan:
            try:
                self.bang.luu_csv(duong_dan)
                self.bao(tr("Đã lưu: %s") % duong_dan)
            except OSError as e:
                self.bao(tr("Không lưu được: %s") % e)

    def kiem_tra(self):
        """Soát bảng và viết kết quả ra dòng thông báo. Trả về kết quả của doc() (None nếu còn lỗi)."""
        kq = self.bang.doc()
        dong = []
        if kq is None:
            n = len(self.bang.loi)
            dong.append(tr("<b>Còn %d ô lỗi, chưa dựng được cánh:</b>") % n)
            dong += [html.escape(c) for c in self.bang.loi[:6]] + ([tr("… và %d ô nữa") % (n - 6)] if n > 6 else [])
        else:
            t = kq["tom_tat"]
            dong.append(tr("<b>Bảng hợp lệ.</b> %d trạm · AE/A0 ≈ %.3f · tại 0.7R: P/D = %.3f, c/D = %.3f, t/c = %.4f · hub/D = %.3f")
                        % (t["so_tram"], t["AeA0"], t["PD_07"], t["cD_07"], t["tc_07"], t["hub_D"]))
            dong += kq["ghi_chu"]
        if self.bang.xem_lai:
            dong.append(tr("<b>Nên xem lại:</b>"))
            dong += [html.escape(c) for c in self.bang.xem_lai[:4]]
            dong += [tr("… và %d ô nữa") % (len(self.bang.xem_lai) - 4)] if len(self.bang.xem_lai) > 4 else []
        self.bao("<br>".join(dong))
        return kq

    def dung(self):
        kq = self.kiem_tra()
        if kq is not None:
            self.yeu_cau_dung.emit(kq)


if __name__ == "__main__":                              # chạy thử riêng: bấm "Dựng cánh" sẽ dựng lưới và báo kết quả
    import sys
    from sinh_canh_v2 import sinh_chan_vit

    def thu_dung(kq):
        cv = sinh_chan_vit(kq["bang"], kieu=kq["kieu"], quay_phai=kq["quay_phai"])
        c = cv["canh"][0]
        khung.bao(khung.nhan.text() + "<br>Dựng được %d cánh, mỗi cánh %d tam giác, lưới kín: %s, thể tích một cánh %.1f cm³."
                  % (len(cv["canh"]), c.n_cells, "có" if c.n_open_edges == 0 else "KHÔNG", c.volume*1e6))

    app = QApplication(sys.argv)
    khung = KhungBangNhap()
    khung.yeu_cau_dung.connect(thu_dung)
    khung.setWindowTitle("Bảng nhập thông số chân vịt")
    khung.resize(860, 640)
    khung.show()
    sys.exit(app.exec())
