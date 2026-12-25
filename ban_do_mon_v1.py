# -*- coding: utf-8 -*-
"""
ban_do_mon_v1.py — BẢNG "BẢN ĐỒ MÀI MÒN" CỦA APP (đặt trong một QDockWidget):
  * thẻ "Dự đoán": bản đồ tốc độ mòn trên hai mặt cánh của bộ tham số đang có ở bảng Dự đoán GP, bằng mô hình PCA + GP
    (hoc_ban_do_mon_v1.py, học từ các lần thả hạt CFD ở J = 0,1) + các chỉ số gộp có khoảng 95 % và tỉ số so với TL-74;
  * thẻ "Kết quả CFD": đọc thẳng một (hoặc hai, để so sánh) lần thả hạt OpenFOAM, quy đổi và tính chỉ số như so_sanh_mon_v2.
Điều kiện phù sa (SSC, tỉ lệ cát) và độ bền vật liệu dùng chung cho hai thẻ: tốc độ mòn tỉ lệ thuận với nồng độ cát,
tỉ lệ nghịch với độ bền (Finnie). Thang màu CỐ ĐỊNH (theo bộ dữ liệu của mô hình) để so được giữa các thiết kế.
Bảng phát tín hiệu cho app tô 3D: yeu_cau_3d (bản đồ dự đoán, tra theo địa chỉ lên cánh đang hiện),
yeu_cau_3d_cfd(i) (bề mặt CFD thứ i, tô thẳng trên lưới CFD).
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import html
import os

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

import mo_hinh_mon_v1 as MH
import mon_cfd_v1 as MC
from ban_do_cpn_v1 import MAU_KHUNG, TEN_BIEN
from du_doan_gp_v1 import NapNen, chu_loi

# thang tuần tự đỏ của app (ban_do_nhiet_v2.MAU_DO): nhạt = mòn ít, đậm = mòn nhiều
MAU_DO = ["#fed4d0", "#f8aaa3", "#ef7e76", "#e34948", "#bc2f32", "#921d21", "#681013"]
MAU_DO_TOI = ["#3a1416", "#681013", "#921d21", "#bc2f32", "#e34948", "#ef7e76", "#f8aaa3"]   # nền tối: mòn ít = tối, chìm vào nền
J_HOC_LECH = 0.03                   # |J − J học| lớn hơn thì báo: bản đồ vẫn là của J học
SO_THAP_KY_LOG = 3                  # thang log: từ max/10³ tới max
P_CHAY_MPA = 1000.0                 # p_run = 1e9 Pa của các lần chạy CFD -> mặc định không đổi gì
HANG_DU_DOAN = (("tb", tr("Tốc độ mòn trung bình [µm/1000 h]"), "%.3g", True),
                ("the_tich", tr("Tổng thể tích mòn [mm³/1000 h]"), "%.3g", True),
                ("nong", tr("Điểm nóng (ô lớn nhất) [µm/1000 h] *"), "%.3g", True),
                ("day_pct", tr("Phần mòn ở mặt đẩy [%]"), "%.0f", False),
                ("mep_dan_pct", tr("Phần mòn ở mép dẫn, x/c < 0,1 [%]"), "%.0f", False),
                ("mui_pct", tr("Phần mòn ở vùng mũi, r/R > 0,9 [%]"), "%.0f", False))
CHIEU_MEP_DAN = ((tr("tự nhận theo áp suất dừng"), None), (tr("ép: mép dẫn ở phía góc θ nhỏ"), -1),
                 (tr("ép: mép dẫn ở phía góc θ lớn"), 1))


def _doc_cfd(duong_dan):
    """cho NapNen: đọc một lần thả hạt (chiều mép dẫn đặt sau, không cần đọc lại)."""
    return MC.doc_lan_chay(duong_dan), []


def _o(chu, can_phai=True):
    o = QTableWidgetItem(chu)
    o.setTextAlignment((Qt.AlignRight if can_phai else Qt.AlignLeft) | Qt.AlignVCenter)
    return o


class KhungBanDoMon(QWidget):
    da_cap_nhat = Signal()          # sau mỗi lần tính lại (app tô lại bản đồ 3D nếu đang hiện bản đồ mòn)
    yeu_cau_3d = Signal()           # bấm "Tô bản đồ mòn dự đoán lên mô hình 3D"
    yeu_cau_3d_cfd = Signal(int)    # bấm "Tô lên 3D" của kết quả CFD thứ i
    da_nap = Signal()
    KHOA_CAI_DAT = "mo_hinh_mon"
    KHOA_THU_MUC_CFD = "thu_muc_mon_cfd"

    def __init__(self, duong_dan_mac_dinh=None, thu_muc_cfd=None, parent=None):
        super().__init__(parent)
        self.M, self.duong_dan, self._da_thu_nap = None, None, False
        self._luong, self._cho = None, None
        self._luong_cfd, self._cho_cfd = None, None
        self._cai_dat = QSettings("MekongFoam", "PropApp")
        self._mac_dinh, self._thu_muc_cfd = duong_dan_mac_dinh, thu_muc_cfd
        self._ts = {"pd": 0.80, "ear": 0.60, "alpha": 1.0, "skew": 1.0, "tfac": 1.0, "J": 0.10}
        self.bd, self.cs, self.cs_tc = None, None, None
        self.cfd = [None, None]         # mỗi phần tử: {"G": ..., "kq": ...} (A, B)
        self._vmax_hoc = None           # thang màu tự động: phân vị 99,5 % của bản đồ dự đoán các thiết kế đã học (điều kiện chuẩn)

        self.nhan_mo_hinh = QLabel(tr("Chưa nạp mô hình bản đồ mòn."))
        self.nhan_mo_hinh.setWordWrap(True)
        self.nhan_mo_hinh.setTextInteractionFlags(Qt.TextSelectableByMouse)
        nut_mo = QPushButton(tr("Mở…"))
        nut_mo.setToolTip(tr("Mở một file mo_hinh_mon.pkl khác (do hoc_ban_do_mon_v1.py lưu)"))
        nut_mo.clicked.connect(self.mo)
        hang_mo = QHBoxLayout()
        hang_mo.addWidget(self.nhan_mo_hinh, 1)
        hang_mo.addWidget(nut_mo)

        # ---- điều kiện (dùng chung cho dự đoán và CFD)
        self.o_ssc = self._so(0.0, 50000.0, 200.0, 0, 50.0, tr("Tổng nồng độ phù sa trong nước [mg/L]."))
        self.o_ssc.setSuffix(" mg/L")
        self.o_cat = self._so(0.0, 1.0, 0.15, 2, 0.05, tr("Phần phù sa đủ thô để gây mòn ở cỡ hạt đã chạy (100 µm)."))
        self.o_p = self._so(10.0, 10000.0, P_CHAY_MPA, 0, 50.0,
                            tr("Độ bền (ứng suất chảy) vật liệu cánh. Finnie: mòn tỉ lệ nghịch với p.\n"
                               "1000 MPa = giá trị dùng khi chạy CFD (không đổi kết quả)."))
        self.o_p.setSuffix(" MPa")
        self.nhan_cat = QLabel("")
        self.o_thang = QComboBox()
        self.o_thang.addItems([tr("tuyến tính"), tr("log (3 bậc)")])
        self.o_thang.setToolTip(tr("Thang log cho thấy cả vùng mòn ít; thang tuyến tính cho thấy điểm nóng."))
        self.o_max = self._so(0.0, 1e6, 0.0, 1, 50.0, tr("Đầu thang màu. 0 = tự động: cố định theo bộ dữ liệu của mô hình\n"
                                                         "(như nhau cho mọi thiết kế, để so được màu)."))
        self.o_max.setSpecialValueText(tr("tự động"))
        self.o_max.setSuffix(" µm/1000 h")
        hang_cat = QHBoxLayout()
        hang_cat.setContentsMargins(0, 0, 0, 0)
        hang_cat.addWidget(self.o_cat)
        hang_cat.addWidget(self.nhan_cat, 1)
        khung_cat = QWidget()
        khung_cat.setLayout(hang_cat)
        hang_thang = QHBoxLayout()
        hang_thang.setContentsMargins(0, 0, 0, 0)
        hang_thang.addWidget(self.o_thang)
        hang_thang.addWidget(QLabel(tr("tối đa")))
        hang_thang.addWidget(self.o_max, 1)
        khung_thang = QWidget()
        khung_thang.setLayout(hang_thang)
        mau = QFormLayout()
        mau.addRow(tr("Phù sa SSC"), self.o_ssc)
        mau.addRow(tr("Tỉ lệ cát"), khung_cat)
        mau.addRow(tr("Độ bền vật liệu p"), self.o_p)
        mau.addRow(tr("Thang màu"), khung_thang)
        for o in (self.o_ssc, self.o_cat, self.o_p, self.o_max):
            o.valueChanged.connect(self._doi_dieu_kien)
        self.o_thang.currentIndexChanged.connect(self._doi_dieu_kien)

        # ---- thẻ dự đoán
        self.nhan_ts = QLabel("")
        self.nhan_ts.setWordWrap(True)
        self.nhan_kq = QLabel("")
        self.nhan_kq.setWordWrap(True)
        self.nhan_kq.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.nut_3d = QPushButton(tr("Tô bản đồ mòn dự đoán lên mô hình 3D"))
        self.nut_3d.setToolTip(tr("Tra bản đồ theo địa chỉ (r/R, x/c, mặt) của từng đỉnh trên cánh đang hiện.\n"
                                  "Đổi tham số hay điều kiện thì bản đồ 3D tự tô lại."))
        self.nut_3d.clicked.connect(self.yeu_cau_3d)
        self.nut_3d.setEnabled(False)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg              # nạp muộn: chỉ khi có khung
        from matplotlib.figure import Figure
        self.hinh = Figure(figsize=(4.4, 3.4), layout="constrained")
        self.ve = FigureCanvasQTAgg(self.hinh)
        self.ve.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.ve.setMinimumHeight(280)
        self.ve.setMinimumWidth(320)        # hai bản đồ + thang màu: hẹp hơn thì constrained_layout sụp (cả khi dock đang ẩn)
        self.ve.mpl_connect("motion_notify_event", self._re_chuot)
        self.ve.mpl_connect("axes_leave_event", self._roi_chuot)
        the_dd = QWidget()
        cot_dd = QVBoxLayout(the_dd)
        cot_dd.addWidget(self.nhan_ts)
        cot_dd.addWidget(self.nhan_kq)
        cot_dd.addWidget(self.nut_3d)
        cot_dd.addWidget(self.ve, 1)

        # ---- thẻ kết quả CFD
        self.nut_mo_cfd = QPushButton(tr("Mở lần thả hạt CFD…"))
        self.nut_mo_cfd.setToolTip(tr("Chọn thư mục erosion/<mã lần thả> (có run_info_*.json), thư mục erosion, hoặc thư mục việc."))
        self.nut_mo_cfd.clicked.connect(lambda: self.mo_cfd(0))
        self.nut_so_sanh = QPushButton(tr("So sánh với…"))
        self.nut_so_sanh.setToolTip(tr("Mở lần thả hạt thứ hai: bảng thêm cột tỉ số, hai bản đồ 3D cùng thang màu."))
        self.nut_so_sanh.clicked.connect(lambda: self.mo_cfd(1))
        self.nut_bo = QPushButton(tr("Bỏ so sánh"))
        self.nut_bo.clicked.connect(self.bo_so_sanh)
        hang_cfd = QHBoxLayout()
        for n in (self.nut_mo_cfd, self.nut_so_sanh, self.nut_bo):
            hang_cfd.addWidget(n)
        hang_cfd.addStretch()
        self.o_chieu = QComboBox()
        for chu, v in CHIEU_MEP_DAN:
            self.o_chieu.addItem(chu, v)
        self.o_chieu.setToolTip(tr("Mép dẫn tự nhận theo áp suất dừng (nước đập vào cánh có áp suất lớn nhất).\n"
                                   "Chỉ ép tay khi chắc chắn — chọn ngược thì mép dẫn / mép thoát bị đổi chỗ."))
        self.o_chieu.currentIndexChanged.connect(self.cap_nhat_cfd)
        hang_chieu = QHBoxLayout()
        hang_chieu.addWidget(QLabel(tr("Mép dẫn")))
        hang_chieu.addWidget(self.o_chieu, 1)
        self.nhan_cfd = QLabel(tr("Chưa mở lần thả hạt nào."))
        self.nhan_cfd.setWordWrap(True)
        self.nhan_cfd.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.bang_cfd = QTableWidget(len(MC.HANG_CHI_SO), 0)
        self.bang_cfd.setVerticalHeaderLabels([h[1] for h in MC.HANG_CHI_SO])
        self.bang_cfd.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.bang_cfd.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.nut_3d_cfd = [QPushButton(), QPushButton()]
        hang_3d = QHBoxLayout()
        for i, n in enumerate(self.nut_3d_cfd):
            n.clicked.connect(lambda checked=False, i=i: self.yeu_cau_3d_cfd.emit(i))
            hang_3d.addWidget(n)
        hang_3d.addStretch()
        the_cfd = QWidget()
        cot_cfd = QVBoxLayout(the_cfd)
        cot_cfd.addLayout(hang_cfd)
        cot_cfd.addLayout(hang_chieu)
        cot_cfd.addWidget(self.bang_cfd)
        cot_cfd.addLayout(hang_3d)
        cot_cfd.addWidget(self.nhan_cfd)
        cot_cfd.addStretch(1)

        self.the = QTabWidget()
        self.the.addTab(the_dd, tr("Dự đoán (mô hình)"))
        self.the.addTab(the_cfd, tr("Kết quả CFD"))
        self.the.currentChanged.connect(lambda i: self._ve_neu_hien() if i == 0 else None)

        cot = QVBoxLayout(self)
        cot.addLayout(hang_mo)
        cot.addLayout(mau)
        cot.addWidget(self.the, 1)

        self._hen = QTimer(self)
        self._hen.setSingleShot(True)
        self._hen.setInterval(150)
        self._hen.timeout.connect(self.cap_nhat)
        self._truc, self._chu_tro = {}, None
        self._hien_bang_cfd()
        self.cap_nhat()

    @staticmethod
    def _so(lo, hi, gt, so_le, buoc, goi_y):
        o = QDoubleSpinBox()
        o.setRange(lo, hi); o.setDecimals(so_le); o.setSingleStep(buoc); o.setValue(gt); o.setToolTip(goi_y)
        return o

    # ---------- mô hình
    def showEvent(self, su_kien):
        super().showEvent(su_kien)
        self.dam_bao_nap()
        self._ve_neu_hien()

    def _ve_neu_hien(self):
        """Vẽ hình 2D chỉ khi nó đang hiện: dock ẩn thì canvas chỉ vài chục px -> constrained_layout báo lỗi.
        Khi dock hiện ra / chuyển về tab Dự đoán thì vẽ bù."""
        if self.ve.isVisible():
            self.ve.draw_idle()

    def dam_bao_nap(self):
        """Nạp mô hình (lần trước dùng hoặc mặc định) nếu chưa thử. Trả về mô hình hoặc None."""
        if not self._da_thu_nap:
            self._da_thu_nap = True
            duong_dan = self._cai_dat.value(self.KHOA_CAI_DAT, "") or self._mac_dinh
            if duong_dan and os.path.exists(duong_dan):
                self.nap(duong_dan)
            else:
                self.nhan_mo_hinh.setText(tr("Chưa nạp mô hình bản đồ mòn: bấm <b>Mở…</b> và chọn mo_hinh_mon.pkl."))
        return self.M

    @staticmethod
    def _ten(duong_dan):
        p = os.path.abspath(duong_dan)
        return "%s/…/%s" % (os.path.basename(os.path.dirname(os.path.dirname(p))), os.path.basename(p))

    def nap(self, duong_dan, dong_bo=False):
        self._da_thu_nap = True
        if dong_bo:
            try:
                M, canh_bao = MH.doc_mo_hinh_mon(duong_dan)
                self._nap_xong(duong_dan, M, canh_bao, None)
            except Exception as e:
                self._nap_xong(duong_dan, None, None, e)
            return self.M is not None
        if self._luong is not None:
            self._cho = duong_dan
            return True
        self.nhan_mo_hinh.setText(tr("Đang nạp mô hình bản đồ mòn %s…") % self._ten(duong_dan))
        self._luong = NapNen(MH.doc_mo_hinh_mon, duong_dan, self)
        self._luong.xong.connect(self._nap_xong)
        self._luong.start()
        return True

    def dang_nap(self):
        return self._luong is not None

    def cho_nap_xong(self):
        for l in (self._luong, self._luong_cfd):
            if l is not None:
                l.wait()

    def _nap_xong(self, duong_dan, M, canh_bao, loi):
        if self._luong is not None:
            self._luong.wait()
            self._luong.deleteLater()
            self._luong = None
        if loi is not None:
            self.M, self.duong_dan, self._vmax_hoc = None, None, None
            self.nhan_mo_hinh.setText(tr("<b>Không nạp được mô hình bản đồ mòn:</b> %s") % chu_loi(loi))
        else:
            self.M, self.duong_dan = M, duong_dan
            self._cai_dat.setValue(self.KHOA_CAI_DAT, duong_dan)
            B = MH.du_doan_bang(M, M["X"]) if len(M.get("X", [])) else MH.du_doan_bang(M, [[0.8, 0.6, 0.5, 1.0, 1.0]])
            self._vmax_hoc = float(np.percentile(B, 99.5)) or 1.0
            h, dk, kd = M["hinh"], M["dieu_kien"], (M.get("kiem_dinh") or {}).get("loo") or {}
            chu = (tr("<b>Mô hình bản đồ mòn:</b> %s<br>%d thiết kế · %d thành phần PCA · bảng 2 mặt × %d × %d ô · học ở J = %g, "
                      "hạt %g µm")
                   % (self._ten(duong_dan), M["gps"][0].X_train_.shape[0], len(M["gps"]), h[1], h[2], dk.get("J", 0.1),
                      dk.get("dp", 1e-4)*1e6))
            if kd:
                chu += tr("<br>Kiểm định bỏ-một-thiết-kế: tốc độ mòn TB lệch ~%.0f %% · phần mòn mép dẫn ~%.1f điểm %%") % (
                    kd.get("tb", float("nan")), kd.get("mep_dan_pct", float("nan")))
            if canh_bao:
                chu += tr("<br><b>Cảnh báo:</b> ") + "; ".join(canh_bao)
            self.nhan_mo_hinh.setText(chu)
            self.nhan_mo_hinh.setToolTip(duong_dan)
        self.cap_nhat()
        self.cap_nhat_cfd()
        self.da_nap.emit()
        if self._cho is not None:
            cho, self._cho = self._cho, None
            if cho != self.duong_dan:
                self.nap(cho)

    def mo(self):
        thu_muc = os.path.dirname(self.duong_dan or self._mac_dinh or "")
        duong_dan, _ = QFileDialog.getOpenFileName(self, tr("Mở mô hình bản đồ mòn"), thu_muc, tr("Mô hình bản đồ (*.pkl);;Tất cả (*)"))
        if duong_dan:
            self.nap(os.path.normpath(duong_dan))

    # ---------- đầu vào từ app
    def dat_tham_so(self, ts):
        """Nhận bộ tham số từ bảng Dự đoán GP (tín hiệu doi_tham_so)."""
        self._ts = {k: float(ts[k]) for k in MH.THU_TU + ["J"] if k in ts}
        self._hen.start()

    def x(self):
        return [self._ts[k] for k in MH.THU_TU]

    def p_mat(self):
        """độ bền vật liệu [Pa]."""
        return self.o_p.value()*1e6

    def he_so(self):
        """hệ số nhân từ bảng của mô hình (điều kiện chuẩn) sang điều kiện đang nhập."""
        if self.M is None:
            return 1.0
        return MH.he_so_dieu_kien(self.M, self.o_ssc.value(), self.o_cat.value(), self.p_mat())

    def thang_log(self):
        return self.o_thang.currentIndex() == 1

    def thang_max(self):
        """đầu thang màu [µm/1000 h] dùng chung cho bản đồ 2D, 3D dự đoán và 3D CFD."""
        if self.o_max.value() > 0:
            return self.o_max.value()
        if self._vmax_hoc is not None:
            return self._vmax_hoc*self.he_so()
        r = [np.percentile(c["kq"]["rate"][c["kq"]["rate"] > 0], 99) for c in self.cfd if c and (c["kq"]["rate"] > 0).any()]
        return max(r) if r else 1.0

    def clim(self):
        hi = self.thang_max()
        return (hi*10.0**-SO_THAP_KY_LOG if self.thang_log() else 0.0, hi)

    def _doi_dieu_kien(self, *_):
        cat = self.o_ssc.value()*self.o_cat.value()
        self.nhan_cat.setText(tr("→ cát %.0f mg/L") % cat)
        self.cap_nhat_cfd(phat=False)
        self._hen.start()

    # ---------- dự đoán
    def cap_nhat(self):
        ts = self._ts
        self.nhan_ts.setText(tr("Thiết kế (theo bảng Dự đoán GP): ") + " · ".join(
            "%s %s" % (TEN_BIEN[k], ("%.3f" if k in ("pd", "ear", "tfac") else "%.2f") % ts[k]) for k in MH.THU_TU))
        if self.nhan_cat.text() == "":
            self.nhan_cat.setText(tr("→ cát %.0f mg/L") % (self.o_ssc.value()*self.o_cat.value()))
        if self.M is None:
            self.bd = self.cs = self.cs_tc = None
            self.nhan_kq.setText("")
            self.nut_3d.setEnabled(False)
            self._ve(None)
            self.da_cap_nhat.emit()
            return
        M, x, f = self.M, self.x(), self.he_so()
        self.bd = MH.bang_cho_app(M, x, f)
        self.cs = {k: float(v[0]) for k, v in MH.chi_so_du_doan(M, x, f, kem_khoang=True).items()}
        tc = M.get("tham_chieu")
        self.cs_tc = {k: float(v[0]) for k, v in MH.chi_so_du_doan(M, tc["x"], f).items()} if tc else None
        dk = M["dieu_kien"]
        J, J_hoc = ts.get("J", dk.get("J", 0.1)), dk.get("J", 0.1)
        dong = [tr("<b>Ở điều kiện:</b> cát %.0f mg/L (SSC %.0f × %.2f) · p vật liệu %.0f MPa · ×%.3g so với bảng học")
                % (self.o_ssc.value()*self.o_cat.value(), self.o_ssc.value(), self.o_cat.value(), self.o_p.value(), f)]
        ten_tc = tc["ten"] if tc else ""
        bang = [tr("<table cellspacing='0' cellpadding='2'><tr><td></td><td align='right'><b>dự đoán</b></td>"
                   "<td align='right'>khoảng 95 %%</td><td align='right'>× %s</td></tr>") % ten_tc]
        for k, nhan, dd, ti_le in HANG_DU_DOAN:
            v, lo, hi = self.cs[k], self.cs[k + "_lo"], self.cs[k + "_hi"]
            ts_tc = ("×%.2f" % (v/self.cs_tc[k])) if (ti_le and self.cs_tc and self.cs_tc[k] > 0) else ""
            bang.append("<tr><td>%s</td><td align='right'><b>%s</b></td><td align='right'>%s – %s</td><td align='right'>%s</td></tr>"
                        % (html.escape(nhan), dd % v, dd % lo, dd % hi, ts_tc))
        bang.append("</table>")
        dong.append("".join(bang))
        if abs(J - J_hoc) > J_HOC_LECH:
            dong.append(tr("<b>J = %.3f, mô hình chỉ học ở J = %g</b> (mỗi thiết kế một lần thả hạt): bản đồ trên là của J = %g — "
                           "chỉ dùng để so sánh tương đối giữa các thiết kế.") % (J, J_hoc, J_hoc))
        ngoai = MH.ngoai_khoang(M, x)
        if ngoai:
            dong.append(tr("<b>NGOẠI SUY</b> — ngoài khoảng chuẩn hoá: ") + ", ".join(
                tr("%s = %g (khoảng %g–%g)") % (TEN_BIEN[k], v, lo, hi) for k, v, lo, hi in ngoai) + tr(". Bản đồ kém tin cậy."))
        else:
            ngoai = MH.ngoai_du_lieu(M, x)
            if ngoai:
                dong.append(tr("<b>Ngoài vùng đã học</b> (chỉ %d thiết kế): ") % len(M["X"]) + ", ".join(
                    tr("%s = %g (đã học %g–%g)") % (TEN_BIEN[k], v, lo, hi) for k, v, lo, hi in ngoai) + tr(" — khoảng 95 % rộng hơn thật."))
        dong.append(tr("* Điểm nóng chưa hội tụ theo số hạt của CFD: chỉ để tham khảo, so sánh bằng tốc độ mòn trung bình / thể tích. "
                       "Giá trị tuyệt đối ở cỡ mô hình (D = %.4g m, n = %g v/s): dùng TỈ SỐ giữa các thiết kế. "
                       "Mép dẫn / mặt hút theo địa chỉ của bản đồ Cpn (x/c, pháp tuyến), khác cách chia của bảng CFD.")
                    % (dk.get("D", 0.3048), dk.get("n", 10.0)))
        self.nhan_kq.setText("<br>".join(dong))
        self.nut_3d.setEnabled(True)
        self._ve(self.bd)
        self.da_cap_nhat.emit()

    def _ve(self, bd):
        from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
        toi = self.palette().window().color().lightness() < 128
        m = MAU_KHUNG["toi" if toi else "sang"]
        self.hinh.clear()
        self.hinh.set_facecolor(m["nen"])
        self._truc, self._chu_tro = {}, None
        if bd is None:
            ax = self.hinh.add_subplot(111)
            ax.set_facecolor(m["nen"])
            ax.axis("off")
            ax.text(0.5, 0.5, tr("chưa có mô hình bản đồ mòn"), transform=ax.transAxes, ha="center", va="center", color=m["chu_phu"])
            self._ve_neu_hien()
            return
        cmap = LinearSegmentedColormap.from_list("do", MAU_DO_TOI if toi else MAU_DO)
        lo, hi = self.clim()
        chuan = LogNorm(lo, hi) if self.thang_log() else Normalize(lo, hi)
        r_mep, x_mep = self.M["r_mep"], self.M["x_mep"]
        ds_ax = self.hinh.subplots(1, 2, sharey=True)
        for ax, (khoa, ten) in zip(ds_ax, (("hut", tr("Mặt hút")), ("day", tr("Mặt đẩy")))):
            ax.set_facecolor(m["nen"])
            gt = np.maximum(bd[khoa], lo) if self.thang_log() else bd[khoa]
            h = ax.pcolormesh(x_mep, r_mep, gt, cmap=cmap, norm=chuan, shading="flat", rasterized=True)
            ax.set_xscale("function", functions=(np.sqrt, np.square))     # thang căn: dải mép dẫn hẹp (nơi mòn nhất) đủ rộng
            ax.set_xticks([0, 0.05, 0.2, 0.5, 1.0])
            ax.set_xticklabels(["0", "0.05", "0.2", "0.5", "1"])
            ax.set_title(ten, fontsize=9, color=m["chu"], loc="left")
            ax.tick_params(colors=m["chu_phu"], labelsize=7.5, length=0)
            for vien in ax.spines.values():
                vien.set_visible(False)
            self._truc[ax] = khoa
        ds_ax[0].set_ylabel("r/R", color=m["chu_phu"], fontsize=8)
        self.hinh.supxlabel(tr("x/c (0 = mép dẫn, thang căn)"), color=m["chu_phu"], fontsize=8)   # một nhãn chung: hai nhãn dài đè nhau
        cb = self.hinh.colorbar(h, ax=list(ds_ax), shrink=0.9, pad=0.02, extend="max")
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=m["chu_phu"], labelsize=7.5, length=0)
        cb.set_label(tr("tốc độ mòn [µm/1000 h]"), color=m["chu_phu"], fontsize=8)
        self._chu_tro = self.hinh.text(0.01, 0.005, "", fontsize=7.5, color=m["chu"], va="bottom",
                                       bbox=dict(boxstyle="round,pad=0.3", fc=m["nen"], ec=m["luoi"]), visible=False)
        self._ve_neu_hien()

    def _re_chuot(self, su_kien):
        khoa = self._truc.get(su_kien.inaxes)
        if khoa is None or self.bd is None or su_kien.xdata is None:
            return
        i = int(np.clip(np.searchsorted(self.M["r_mep"], su_kien.ydata) - 1, 0, len(self.bd["rR"]) - 1))
        j = int(np.clip(np.searchsorted(self.M["x_mep"], su_kien.xdata) - 1, 0, len(self.bd["xc"]) - 1))
        self._chu_tro.set_text(tr("%s · r/R %.2f · x/c %.3f · mòn %.3g µm/1000 h (95 %%: %.3g – %.3g)") % (
            tr("mặt hút") if khoa == "hut" else tr("mặt đẩy"), self.bd["rR"][i], self.bd["xc"][j], self.bd[khoa][i, j],
            self.bd["lo_" + khoa][i, j], self.bd["hi_" + khoa][i, j]))
        self._chu_tro.set_visible(True)
        self.ve.draw_idle()

    def _roi_chuot(self, _):
        if self._chu_tro is not None:
            self._chu_tro.set_visible(False)
            self.ve.draw_idle()

    # ---------- kết quả CFD
    def mo_cfd(self, vi_tri=0):
        bat_dau = self._cai_dat.value(self.KHOA_THU_MUC_CFD, "") or self._thu_muc_cfd or ""
        d = QFileDialog.getExistingDirectory(self, tr("Chọn lần thả hạt CFD (thư mục erosion/<mã>, erosion hoặc thư mục việc)"), bat_dau)
        if d:
            self.nap_cfd(os.path.normpath(d), vi_tri)

    def nap_cfd(self, duong_dan, vi_tri=0, dong_bo=False):
        """Đọc lần thả hạt ở luồng phụ (4 file patch.vtk ~2 MB qua \\\\wsl.localhost: vài giây). dong_bo=True khi chạy thử."""
        self.the.setCurrentIndex(1)
        if dong_bo:
            try:
                G, _ = _doc_cfd(duong_dan)
                self._cfd_xong(duong_dan, G, None, None, vi_tri)
            except Exception as e:
                self._cfd_xong(duong_dan, None, None, e, vi_tri)
            return
        if self._luong_cfd is not None:
            self._cho_cfd = (duong_dan, vi_tri)
            return
        self.nhan_cfd.setText(tr("Đang đọc %s…") % duong_dan)
        for n in (self.nut_mo_cfd, self.nut_so_sanh):
            n.setEnabled(False)
        self._vi_tri_doc = vi_tri
        self._luong_cfd = NapNen(_doc_cfd, duong_dan, self)
        self._luong_cfd.xong.connect(self._cfd_xong_nen)    # phương thức của QObject: chạy ở luồng giao diện (lambda thì không chắc)
        self._luong_cfd.start()

    def _cfd_xong_nen(self, duong_dan, G, canh_bao, loi):
        self._cfd_xong(duong_dan, G, canh_bao, loi, self._vi_tri_doc)

    def _cfd_xong(self, duong_dan, G, _canh_bao, loi, vi_tri):
        if self._luong_cfd is not None:
            self._luong_cfd.wait()
            self._luong_cfd.deleteLater()
            self._luong_cfd = None
        for n in (self.nut_mo_cfd, self.nut_so_sanh):
            n.setEnabled(True)
        if loi is not None:
            self._hien_bang_cfd()
            self.nhan_cfd.setText(tr("<b>Không đọc được lần thả hạt:</b> %s") % chu_loi(loi))
        else:
            if vi_tri == 1 and self.cfd[0] is None:
                vi_tri = 0
            self.cfd[vi_tri] = {"G": G, "kq": None}
            self._cai_dat.setValue(self.KHOA_THU_MUC_CFD, os.path.dirname(G["thu_muc"]))
            self.cap_nhat_cfd()
        if self._cho_cfd is not None:
            cho, self._cho_cfd = self._cho_cfd, None
            self.nap_cfd(*cho)

    def bo_so_sanh(self):
        self.cfd[1] = None
        self.cap_nhat_cfd()

    def cap_nhat_cfd(self, *_, phat=True):
        """Tính lại quy đổi + chỉ số của các lần thả hạt đã đọc (đổi điều kiện / chiều mép dẫn không phải đọc lại file)."""
        omega = self.o_chieu.currentData()
        for c in self.cfd:
            if c is None:
                continue
            MC.dat_chieu(c["G"], omega)
            c["kq"] = MC.phan_tich(c["G"], self.o_ssc.value(), self.o_cat.value(), self.p_mat())
        self._hien_bang_cfd()
        if phat and any(self.cfd):
            self.da_cap_nhat.emit()

    def _hien_bang_cfd(self):
        ds = [c for c in self.cfd if c is not None and c["kq"] is not None]
        b = self.bang_cfd
        b.setColumnCount(len(ds) + (1 if len(ds) == 2 else 0))
        b.setHorizontalHeaderLabels([c["G"]["ten"] for c in ds] + (["%s / %s" % (ds[1]["G"]["ten"], ds[0]["G"]["ten"])]
                                                                    if len(ds) == 2 else []))
        for h, (khoa, _, dd) in enumerate(MC.HANG_CHI_SO):
            for j, c in enumerate(ds):
                b.setItem(h, j, _o(MC.dong_bang(c["kq"]["chi_so"], khoa, dd)))
            if len(ds) == 2:
                ti = ""
                if khoa in MC.TI_SO_CHO and ds[0]["kq"]["chi_so"][khoa]:
                    ti = "×%.2f" % (ds[1]["kq"]["chi_so"][khoa]/ds[0]["kq"]["chi_so"][khoa])
                b.setItem(h, 2, _o(ti))
        b.resizeColumnsToContents()
        b.resizeRowsToContents()
        cao = (b.horizontalHeader().sizeHint().height() + sum(b.rowHeight(i) for i in range(b.rowCount()))
               + b.horizontalScrollBar().sizeHint().height() + 2*b.frameWidth() + 2)
        b.setFixedHeight(cao)
        for i, n in enumerate(self.nut_3d_cfd):
            n.setVisible(i < len(ds))
            if i < len(ds):
                n.setText(tr("Tô lên 3D: %s") % ds[i]["G"]["ten"])
        self.nut_bo.setEnabled(self.cfd[1] is not None)
        self.nut_so_sanh.setEnabled(self.cfd[0] is not None and self._luong_cfd is None)
        if not ds:
            if self._luong_cfd is None:
                self.nhan_cfd.setText(tr("Chưa mở lần thả hạt nào."))
            return
        dong = []
        for c in ds:
            G, kq = c["G"], c["kq"]
            inf = G["info"]
            dong.append(tr("<b>%s</b>: %d cánh · hạt %.0f µm · %d hạt · J = %g · trường %s<br>&nbsp;&nbsp;%s<br>"
                           "&nbsp;&nbsp;C_sim = %.1f mg/L: %s")
                        % (G["ten"], G["nblade"], inf["dp"]*1e6, inf["n_particles"], inf.get("J", float("nan")), G["truong_Q"],
                           G["le_info"], kq["C_sim"]*1e3, kq["cach"]))
            for cb in kq["canh_bao"]:
                dong.append("&nbsp;&nbsp;<b>%s</b> %s" % (tr("Cảnh báo:"), cb))
        dong.append(tr("Phù sa %.0f mg/L × tỉ lệ cát %.2f → cát %.0f mg/L · p vật liệu %.0f MPa. Mặt hút / mép dẫn chia như so_sanh_mon_v2 "
                       "(nhóm pháp tuyến có áp suất thấp hơn; s theo góc trong dải bán kính). Giá trị tuyệt đối ở CỠ MÔ HÌNH: "
                       "kết quả chính là TỈ SỐ giữa hai chân vịt.")
                    % (self.o_ssc.value(), self.o_cat.value(), self.o_ssc.value()*self.o_cat.value(), self.o_p.value()))
        self.nhan_cfd.setText("<br>".join(dong))


if __name__ == "__main__":                              # chạy thử riêng:  python ban_do_mon_v1.py mo_hinh_mon.pkl [thư mục CFD]
    import sys
    app = QApplication(sys.argv)
    k = KhungBanDoMon(sys.argv[1] if len(sys.argv) > 1 else None)
    k.setWindowTitle("Bản đồ mài mòn")
    k.resize(600, 900)
    k.show()
    if len(sys.argv) > 2:
        k.nap_cfd(sys.argv[2])
    sys.exit(app.exec())
