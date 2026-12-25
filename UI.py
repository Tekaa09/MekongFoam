import os, sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
os.environ["QT_API"] = "pyside6"          # phải đặt trước khi import pyvistaqt
from ngon_ngu import tr, NGON_NGU, CAC_NGON_NGU, luu_ngon_ngu, bo_tham_so_ngon_ngu   # chuỗi giao diện: tiếng Việt / tiếng Anh
import numpy as np
from PySide6.QtCore import Qt, QProcess, QEvent, Signal
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFileDialog, QDoubleSpinBox,
                               QFormLayout, QSpinBox, QComboBox, QDockWidget, QTreeWidget, QTreeWidgetItem,
                               QTableWidget, QTableWidgetItem, QAbstractItemView, QStyle, QMessageBox, QInputDialog,
                               QScrollArea, QFrame, QCheckBox)
from PySide6.QtGui import QAction, QActionGroup, QKeySequence      # QAction nằm trong QtGui, không phải QtWidgets
import pyvista as pv
from pyvistaqt import QtInteractor

from khoi_huong import KhoiHuong                                    # khối điều hướng hình chân vịt ở góc trên phải
from bang_nhap_v1 import KhungBangNhap                              # bảng nhập thông số để kỹ sư tự điền
from sinh_canh_v2 import sinh_chan_vit, luu_stl                     # dựng chân vịt từ bảng thông số
from do_thong_so_v2 import do_chan_vit                              # đo thông số hình học từ STL / lưới
from ban_do_nhiet_v2 import (chuan_bi, toa_do_canh, ap_ban_do,
                             doc_be_mat_cfd, to_mau)                # bản đồ nhiệt áp lên mô hình 3D
from du_doan_gp_v1 import KhungDuDoan                               # dự đoán KT, KQ, η bằng mô hình GP
from ban_do_cpn_v1 import KhungBanDoCpn, so_xam_thuc, gioi_han_mau  # bản đồ Cpn dự đoán + vùng xâm thực
from de_xuat_toi_uu_v1 import KhungToiUu                            # đề xuất thiết kế B4 tối ưu
from ban_do_mon_v1 import KhungBanDoMon                             # bản đồ mài mòn: mô hình + kết quả CFD
import mon_cfd_v1                                                   # bề mặt CFD của lần thả hạt -> lưới 3D

# mô hình có sẵn (mục đầu = mặc định lần đầu; sau đó app nhớ mô hình chọn gần nhất)
# Thư mục dữ liệu (mô hình .pkl, kết quả CFD): biến môi trường PROPAPP_DU_LIEU, không đặt thì là du_lieu/ cạnh file này.
GOC_DU_LIEU = os.environ.get("PROPAPP_DU_LIEU") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "du_lieu")
MO_HINH_GP = [(tr("gp_v9 · 104 thiết kế"), GOC_DU_LIEU + r"\thu_tong_v23_gfb\da_loc\ket_qua_gp_v9\mo_hinh_gp.pkl"),   # có nhiễu theo thiết kế
              (tr("gp_v8 · 104 thiết kế"), GOC_DU_LIEU + r"\thu_tong_v23_gfb\da_loc\ket_qua_gp\mo_hinh_gp.pkl"),
              (tr("gp_v8 · 96 thiết kế"), GOC_DU_LIEU + r"\thu_tong_v23\da_loc\ket_qua_gp\mo_hinh_gp.pkl")]
MO_HINH_BANDO = GOC_DU_LIEU + r"\bando_cpn\ket_qua_bando\mo_hinh_bando.pkl"
MO_HINH_MON = GOC_DU_LIEU + r"\bando_mon\ket_qua\mo_hinh_mon.pkl"
THU_MUC_MON_CFD = GOC_DU_LIEU + r"\queue_results"

KIEU_CANH = dict(color="#B0C4DE", smooth_shading=True, split_sharp_edges=True,
                 ambient=0.15, diffuse=0.85, specular=0.6, specular_power=30)
KIEU_HUB = dict(KIEU_CANH, color="#D3D3D3")
DON_VI_STL = [(tr("tự đoán"), None), ("m", "m"), ("mm", "mm"), ("cm", "cm"), ("inch", "inch")]

# ý nghĩa các khoá trong tong_hop của do_chan_vit (khoá đuôi _m = cùng đại lượng, đo theo hệ mặt đẩy)
GIAI_THICH_DO = {"R_m": tr("bán kính chân vịt [m]"), "Z": tr("số cánh"), "xh": tr("tỉ số hub d_hub/D"),
                 "chieu_quay": tr("chiều quay"), "AeA0": tr("tỉ số mặt đĩa AE/A0"),
                 "PD_07": tr("bước / đường kính tại 0.7R"), "cD_07": tr("dây cung / đường kính tại 0.7R"),
                 "tD_07": tr("bề dày / đường kính tại 0.7R"), "tc_07": tr("bề dày / dây cung tại 0.7R"),
                 "fc_07": tr("độ vồng / dây cung tại 0.7R"), "skew_deg": tr("độ xiên [°]"),
                 "rake_deg": tr("độ nghiêng tổng [°]"), "rake_sinh_deg": tr("độ nghiêng đường sinh [°]"),
                 "he_goi_y": tr("hệ quy chiếu bản vẽ gốc (gợi ý)"), "lech_canh": tr("lệch dây cung lớn nhất giữa các cánh"),
                 "so_tram": tr("số trạm đo được")}


def giai_thich(khoa):
    if khoa in GIAI_THICH_DO:
        return GIAI_THICH_DO[khoa]
    if khoa.endswith("_m") and khoa[:-2] in GIAI_THICH_DO:
        return GIAI_THICH_DO[khoa[:-2]] + tr(" (hệ mặt đẩy)")
    return ""


class Main(QMainWindow):
    xong_dia_chi = Signal(object, object)     # (nguồn, future) — luồng nền tính xong địa chỉ trên cánh của STL vừa mở

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PropApp v1")
        self.ds_duong_dan = []
        self.nguon = []                   # thứ đang hiện trong khung 3D: list đường dẫn STL hoặc list lưới pyvista
        self.nguon_la_luoi = False        # True = lưới dựng từ bảng (đơn vị m), False = file STL người dùng mở
        self.cv = None                    # kết quả sinh_chan_vit() gần nhất (để lưu STL)
        self.actor_mo_hinh = []
        self.co_ban_do = False
        self.kieu_ban_do = None           # "cpn" / "mon" / "mon_cfd" / "luoi_rieng": loại bản đồ đang hiện (tự tô lại khi đổi tham số)
        self._mon_cfd_i = 0               # bề mặt CFD mòn đang tô (0 = A, 1 = B)
        self._dia_chi = None              # (nguồn, lưới gộp, địa chỉ trên cánh) — tính một lần cho mỗi mô hình
        self._dia_chi_cho = None          # (nguồn, future) đang tính nền ngay sau khi mở STL
        self._luong = ThreadPoolExecutor(max_workers=1)
        self._luoi_hien = []              # [(tên, lưới)] đang hiện — để tìm cánh 1 cho khối điều hướng
        self._tb_mo = None
        self.xong_dia_chi.connect(self._nhan_dia_chi)
        self._nguon_sigma = tr("nhập tay")    # σn đang lấy từ đâu (hiện ở các bảng)

        bang = QWidget()
        cot = QVBoxLayout(bang)

        # Cây mô hình
        self.cay = QTreeWidget()
        self.cay.setHeaderHidden(True)
        self.muc_goc = None

        # Bảng kết quả đo thông số
        self.bang_tinh = QTableWidget(29, 7)
        self.bang_tinh.setHorizontalHeaderLabels(list("ABCDEFG"))
        self.bang_tinh.setEditTriggers(QAbstractItemView.NoEditTriggers)

        # Form điền điều kiện của môi trường
        self.o_VA = QDoubleSpinBox()
        self.o_VA.setRange(0.1, 30); self.o_VA.setValue(1.2); self.o_VA.setSuffix(" m/s")
        self.o_n = QDoubleSpinBox()
        self.o_n.setRange(0, 3000); self.o_n.setDecimals(1); self.o_n.setValue(300)
        self.o_n_don_vi = QComboBox()
        self.o_n_don_vi.addItems([tr("v/ph"), tr("v/s")])      # thứ tự cố định: 0 = vòng/phút, 1 = vòng/giây
        self.o_n_don_vi.setToolTip(tr("v/ph = vòng/phút, v/s = vòng/giây"))
        hang_n = QHBoxLayout()
        hang_n.setContentsMargins(0, 0, 0, 0)
        hang_n.addWidget(self.o_n, 1)
        hang_n.addWidget(self.o_n_don_vi)
        self.o_D = QDoubleSpinBox()
        self.o_D.setRange(0, 20); self.o_D.setDecimals(4); self.o_D.setSingleStep(0.01); self.o_D.setSuffix(" m")
        self.o_D.setSpecialValueText(tr("chưa có"))      # D = 0: chưa biết đường kính
        self.o_D.setToolTip(tr("Tự điền khi dựng chân vịt từ bảng hoặc đo thông số; sửa tay được.\n"
                            "V_A, n, D phải cùng cỡ (cùng mô hình hoặc cùng tàu thật)."))
        self.nhan_J = QLabel()
        self.nhan_J.setToolTip(tr("J = V_A / (n·D), n tính bằng vòng/giây. Mỗi lần đổi, J được chuyển sang bảng dự đoán GP."))
        self.o_Z = QSpinBox()
        self.o_Z.setRange(2, 8); self.o_Z.setValue(4)
        self.o_Z.setToolTip(tr("Dùng khi đo file chỉ có 1 cánh (không tự đếm được số cánh)"))
        self.o_don_vi = QComboBox()
        for chu, _ in DON_VI_STL:
            self.o_don_vi.addItem(chu)
        self.o_don_vi.setToolTip(tr("Đơn vị toạ độ trong file STL, dùng khi đo thông số"))
        self.o_h = QDoubleSpinBox()
        self.o_h.setRange(0, 50); self.o_h.setDecimals(2); self.o_h.setSingleStep(0.1); self.o_h.setValue(1.5)
        self.o_h.setSuffix(" m")
        self.o_h.setToolTip(tr("Độ ngập tâm trục chân vịt dưới mặt nước. Dùng tính σn và tiêu chuẩn Keller (cỡ thật)."))
        self.o_sigma = QDoubleSpinBox()
        self.o_sigma.setRange(0.05, 999); self.o_sigma.setDecimals(3); self.o_sigma.setSingleStep(0.1); self.o_sigma.setValue(1.7)
        self.o_sigma.setToolTip(tr("Ngưỡng xâm thực: nơi −Cpn > σn trên cánh là nơi bọt khí bắt đầu hình thành.\n"
                                "σn = (p_atm + ρgh − p_v) / (½ρn²D²), ρ = 1000 kg/m³, p_v = 3170 Pa (nước ngọt 25 °C).\n"
                                "1.7 và 1.8 là hai ngưỡng dùng khi kiểm định mô hình bản đồ Cpn."))
        self.o_sigma_tu = QCheckBox(tr("tính từ h, n, D"))
        self.o_sigma_tu.setToolTip(tr("Bật: σn tính từ độ ngập h, số vòng quay n và đường kính D ở trên (cỡ thật)."))
        hang_sigma = QHBoxLayout()
        hang_sigma.setContentsMargins(0, 0, 0, 0)
        hang_sigma.addWidget(self.o_sigma, 1)
        hang_sigma.addWidget(self.o_sigma_tu)
        mau = QFormLayout()
        mau.addRow(tr("Vận tốc tiến"), self.o_VA)
        mau.addRow(tr("Số vòng quay"), hang_n)
        mau.addRow(tr("Đường kính D"), self.o_D)
        mau.addRow(tr("Hệ số tiến J"), self.nhan_J)
        mau.addRow(tr("Độ ngập trục h"), self.o_h)
        mau.addRow(tr("Số xâm thực σn"), hang_sigma)
        mau.addRow(tr("Số cánh"), self.o_Z)
        mau.addRow(tr("Đơn vị STL"), self.o_don_vi)

        cot.addLayout(mau)
        cot.addWidget(self.cay)
        cot.addStretch()

        self.khung3d = QtInteractor(self)
        self.setCentralWidget(self.khung3d.interactor)
        self.khung3d.interactor.installEventFilter(self)      # đổi cỡ khung 3D -> đặt lại thanh màu cho tên thang khỏi bị cắt

        self.khung3d.set_background("#e6e6e6")
        self.khung3d.enable_ssao(radius=0.05)

        den = pv.Light(position=(-1, 1, 1), focal_point=(0, 0, 0),
                       light_type="camera light", intensity=0.2)
        self.khung3d.add_light(den)

        self.khoi = KhoiHuong(self.khung3d)
        self.khung3d.enable_parallel_projection()

        self.dock = QDockWidget(tr("Điều Khiển"), self)
        self.dock.setWidget(bang)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock)

        # Bảng nhập thông số -> bấm "Dựng cánh" thì dựng chân vịt trong khung 3D
        self.khung_nhap = KhungBangNhap()
        self.khung_nhap.yeu_cau_dung.connect(self.dung_tu_bang)
        self.dock_nhap = QDockWidget(tr("Bảng nhập thông số"), self)
        self.dock_nhap.setWidget(self.khung_nhap)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock_nhap)

        self.dock_bang = QDockWidget(tr("Kết quả đo thông số"), self)
        self.dock_bang.setWidget(self.bang_tinh)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock_bang)
        self.tabifyDockWidget(self.dock_nhap, self.dock_bang)
        self.dock_nhap.hide()
        self.dock_bang.hide()

        # Ba bảng bên phải, xếp thành thẻ: dự đoán GP | bản đồ Cpn | đề xuất tối ưu (tự nạp mô hình khi bảng mở lần đầu)
        self.khung_gp = KhungDuDoan(MO_HINH_GP)
        self.dock_gp = self._dock_cuon(tr("Dự đoán KT, KQ, η (GP)"), self.khung_gp)
        self.khung_gp.o["J"].setToolTip(self.khung_gp.o["J"].toolTip()
                                        + tr("\nTự cập nhật khi đổi V_A, n, D ở bảng điều khiển; sửa tay được."))
        self.khung_cpn = KhungBanDoCpn(MO_HINH_BANDO)
        self.dock_cpn = self._dock_cuon(tr("Bản đồ Cpn và xâm thực"), self.khung_cpn)
        self.khung_mon = KhungBanDoMon(MO_HINH_MON, THU_MUC_MON_CFD)
        self.khung_tu = KhungToiUu(self.khung_gp.dam_bao_nap, self.khung_cpn.dam_bao_nap, self.dieu_kien,
                                   lay_mon=self.khung_mon.dam_bao_nap)
        self.dock_tu = self._dock_cuon(tr("Đề xuất tối ưu"), self.khung_tu)
        self.dock_mon = self._dock_cuon(tr("Bản đồ mài mòn"), self.khung_mon)
        self.tabifyDockWidget(self.dock_gp, self.dock_cpn)
        self.tabifyDockWidget(self.dock_cpn, self.dock_tu)
        self.tabifyDockWidget(self.dock_tu, self.dock_mon)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)    # bảng bên phải cao hết cửa sổ, bảng dưới không chui xuống
        for d in (self.dock_gp, self.dock_cpn, self.dock_tu, self.dock_mon):
            d.hide()
        # bản đồ Cpn dùng chung bộ tham số với bảng dự đoán GP; đề xuất "áp dụng" thì đổ vào bảng dự đoán
        self.khung_gp.doi_tham_so.connect(self.khung_cpn.dat_tham_so)
        self.khung_cpn.dat_tham_so(self.khung_gp.tham_so())
        self.khung_cpn.yeu_cau_3d.connect(self.to_ban_do_cpn)
        self.khung_cpn.da_cap_nhat.connect(self._cpn_doi)
        # bản đồ mòn: cùng bộ tham số với bảng dự đoán GP
        self.khung_gp.doi_tham_so.connect(self.khung_mon.dat_tham_so)
        self.khung_mon.dat_tham_so(self.khung_gp.tham_so())
        self.khung_mon.yeu_cau_3d.connect(self.to_ban_do_mon)
        self.khung_mon.yeu_cau_3d_cfd.connect(self.to_ban_do_mon_cfd)
        self.khung_mon.da_cap_nhat.connect(self._mon_doi)
        self.khung_tu.ap_dung.connect(self.ap_dung_de_xuat)

        # J = V_A/(n·D) và σn: tính lại mỗi khi đổi điều kiện vận hành (sau khi đã có các bảng để nhận)
        for o in (self.o_VA, self.o_n, self.o_D):
            o.valueChanged.connect(self.cap_nhat_J)
            o.valueChanged.connect(self.cap_nhat_dieu_kien)
        self.o_n_don_vi.currentIndexChanged.connect(self.cap_nhat_J)
        self.o_n_don_vi.currentIndexChanged.connect(self.cap_nhat_dieu_kien)
        self.o_h.valueChanged.connect(self.cap_nhat_dieu_kien)
        self.o_sigma.valueChanged.connect(self.cap_nhat_dieu_kien)
        self.o_sigma_tu.toggled.connect(self.cap_nhat_dieu_kien)
        self.cap_nhat_J()
        self.cap_nhat_dieu_kien()

        self.tao_menu()
        self.statusBar().showMessage(tr("Mở STL (Ctrl+O) hoặc nhập bảng thông số (F3) để dựng chân vịt."))

    def _dock_cuon(self, tieu_de, khung):
        cuon = QScrollArea()                        # cửa sổ thấp thì cuộn, không cắt mất đồ thị
        cuon.setWidgetResizable(True)
        cuon.setFrameShape(QFrame.NoFrame)
        cuon.setWidget(khung)
        dock = QDockWidget(tieu_de, self)
        dock.setWidget(cuon)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        return dock

    def n_vs(self):
        """số vòng quay theo vòng/giây (None nếu 0)."""
        n = self.o_n.value()/(60.0 if self.o_n_don_vi.currentIndex() == 0 else 1.0)
        return n if n > 0 else None

    def tinh_J(self):
        """J = V_A / (n·D) với n đổi ra vòng/giây. Chưa đủ số liệu (n = 0 hoặc chưa có D) -> None."""
        n, D = self.n_vs(), self.o_D.value()
        return self.o_VA.value()/(n*D) if n and D > 0 else None

    def cap_nhat_J(self, *_):
        J = self.tinh_J()
        if J is None:
            self.nhan_J.setText(tr("— (cần n > 0 và D)"))
            return
        self.nhan_J.setText("%.3f" % J)
        self.khung_gp.dat(J=J)                      # bảng dự đoán GP tính lại theo J mới
        self.khung_tu.dat_J(J)                      # J vận hành của bảng đề xuất

    def dieu_kien(self):
        """điều kiện vận hành cho bảng đề xuất: n [v/s], D [m] (None nếu chưa có), độ ngập h [m], σn."""
        return dict(n_vs=self.n_vs(), D=self.o_D.value() or None, h=self.o_h.value(),
                    sigma=self.o_sigma.value(), nguon_sigma=self._nguon_sigma)

    def cap_nhat_dieu_kien(self, *_):
        """σn (tự tính nếu bật) -> bảng bản đồ Cpn; nhãn lực đẩy, Keller -> bảng đề xuất."""
        tu = self.o_sigma_tu.isChecked()
        self.o_sigma.setReadOnly(tu)
        n, D = self.n_vs(), self.o_D.value()
        if tu and n and D > 0:
            self.o_sigma.blockSignals(True)
            self.o_sigma.setValue(so_xam_thuc(n, D, self.o_h.value()))
            self.o_sigma.blockSignals(False)
            self._nguon_sigma = tr("theo h = %.2f m, n, D") % self.o_h.value()
        elif tu:
            self._nguon_sigma = tr("cần n > 0 và D để tự tính")
        else:
            self._nguon_sigma = tr("nhập tay")
        self.khung_cpn.dat_sigma(self.o_sigma.value(), self._nguon_sigma)
        self.khung_tu.cap_nhat_dieu_kien()

    def ghi_o(self, dong, cot, gia_tri, dam=False):
        if isinstance(gia_tri, float):
            chu = "" if np.isnan(gia_tri) else "%.4f" % gia_tri
        else:
            chu = tr(gia_tri) if isinstance(gia_tri, str) else str(gia_tri)    # (chiều quay, hệ quy chiếu: giá trị chữ)
        o = QTableWidgetItem(chu)
        if dam:
            f = o.font()
            f.setBold(True)
            o.setFont(f)
        self.bang_tinh.setItem(dong, cot, o)

    def tao_menu(self):

        thanh = self.menuBar()

        menu_tep = thanh.addMenu(tr("&Tệp"))

        act_mo = QAction(tr("&Mở STL…"), self)
        act_mo.setShortcut(QKeySequence.Open)            # Ctrl+O
        act_mo.triggered.connect(self.mo_stl)
        menu_tep.addAction(act_mo)
        self.act_luu = QAction(tr("&Lưu chân vịt ra STL…"), self)
        self.act_luu.setShortcut(QKeySequence.Save)      # Ctrl+S
        self.act_luu.setEnabled(False)                   # chỉ bật khi đã dựng chân vịt từ bảng
        self.act_luu.triggered.connect(self.luu_ra_stl)
        menu_tep.addAction(self.act_luu)
        menu_tep.addSeparator()
        act_thoat = QAction(tr("T&hoát"), self)
        act_thoat.setShortcut("Ctrl+Q")
        act_thoat.triggered.connect(self.close)
        menu_tep.addAction(act_thoat)

        menu_xem = thanh.addMenu(tr("&Xem"))
        for dock, chu, phim in ((self.dock, tr("&Bảng điều khiển"), "F2"),
                                (self.dock_nhap, tr("Bảng &nhập thông số"), "F3"),
                                (self.dock_bang, tr("&Kết quả đo thông số"), "F4"),
                                (self.dock_gp, tr("&Dự đoán KT, KQ, η (GP)"), "F6"),
                                (self.dock_cpn, tr("Bản đồ &Cpn và xâm thực"), "F7"),
                                (self.dock_tu, tr("Đề &xuất tối ưu"), "F8"),
                                (self.dock_mon, tr("Bản đồ &mài mòn"), "F9")):
            a = dock.toggleViewAction()                  # mục có dấu tích, bật tắt bảng
            a.setText(chu)
            a.setShortcut(phim)
            menu_xem.addAction(a)
        menu_xem.addSeparator()
        # hướng nhìn theo khối điều hướng hình chân vịt; số phím như NaviCube (Tip ứng với mặt Front)
        for ten, phim, n in [(tr("Góc chéo"), "0", "cheo"), (tr("Mũi cánh (Tip)"), "1", "tip"),
                             (tr("Đầu hub phía sau (Aft Hub)"), "2", "sau"), (tr("Mép thoát (Trailing Edge)"), "3", "thoat"),
                             (tr("Phía đối diện mũi cánh"), "4", "doi_dien"), (tr("Đầu hub phía trước (Forward Hub)"), "5", "truoc"),
                             (tr("Mép dẫn (Leading Edge)"), "6", "dan")]:
            a = QAction(ten, self)
            a.setShortcut(phim)
            # phím số chỉ có tác dụng khi khung 3D đang được chọn, để còn gõ số vào bảng nhập
            a.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            self.khung3d.interactor.addAction(a)
            a.triggered.connect(lambda checked=False, n=n: self.khoi.nhin(n))
            menu_xem.addAction(a)

        menu_pt = thanh.addMenu(tr("&Phân tích"))
        act_do = QAction(tr("&Đo thông số chân vịt"), self)
        act_do.setShortcut("F5")
        act_do.triggered.connect(self.do_thong_so)
        menu_pt.addAction(act_do)
        act_gp = QAction(tr("Dự đoán &KT, KQ, η (mô hình GP)"), self)
        act_gp.triggered.connect(lambda: self._hien_dock(self.dock_gp))
        menu_pt.addAction(act_gp)
        act_bd = QAction(tr("&Bản đồ Cpn và vùng xâm thực (mô hình bản đồ)"), self)
        act_bd.triggered.connect(lambda: self._hien_dock(self.dock_cpn))
        menu_pt.addAction(act_bd)
        act_tu = QAction(tr("Đề &xuất thiết kế tối ưu…"), self)
        act_tu.triggered.connect(lambda: self._hien_dock(self.dock_tu))
        menu_pt.addAction(act_tu)
        act_mon = QAction(tr("Bản đồ &mài mòn (mô hình và kết quả CFD)"), self)
        act_mon.triggered.connect(lambda: self._hien_dock(self.dock_mon))
        menu_pt.addAction(act_mon)
        menu_pt.addSeparator()
        act_cpn3d = QAction(tr("Tô bản đồ Cpn &dự đoán lên mô hình 3D"), self)
        act_cpn3d.setShortcut("Ctrl+B")
        act_cpn3d.triggered.connect(self.to_ban_do_cpn)
        menu_pt.addAction(act_cpn3d)
        act_mon3d = QAction(tr("Tô bản đồ mòn dự đoán &lên mô hình 3D"), self)
        act_mon3d.setShortcut("Ctrl+M")
        act_mon3d.triggered.connect(self.to_ban_do_mon)
        menu_pt.addAction(act_mon3d)
        act_mon_cfd = QAction(tr("Kết quả CFD mài mòn (lần thả &hạt)…"), self)
        act_mon_cfd.triggered.connect(self.mo_mon_cfd)
        menu_pt.addAction(act_mon_cfd)
        act_cfd = QAction(tr("Bản đồ nhiệt từ bề mặt &CFD (patch.vtk)…"), self)
        act_cfd.triggered.connect(self.to_ban_do_cfd)
        menu_pt.addAction(act_cfd)
        self.act_tat_ban_do = QAction(tr("&Tắt bản đồ nhiệt"), self)
        self.act_tat_ban_do.setEnabled(False)
        self.act_tat_ban_do.triggered.connect(self.tat_ban_do)
        menu_pt.addAction(self.act_tat_ban_do)

        # tên menu viết cả hai thứ tiếng: ai không đọc được ngôn ngữ đang hiện vẫn tìm ra
        menu_nn = thanh.addMenu("Ngôn ngữ / &Language")
        nhom = QActionGroup(self)
        nhom.setExclusive(True)
        for ma, ten in CAC_NGON_NGU:
            a = QAction(ten, self, checkable=True)
            a.setChecked(ma == NGON_NGU)
            a.triggered.connect(lambda checked=False, ma=ma: self.doi_ngon_ngu(ma))
            nhom.addAction(a)
            menu_nn.addAction(a)

    # ------------------------------------------------------------------ hiện mô hình
    def _hien_mo_hinh(self, ten_goc, ds_ten, ds_luoi):
        """Xoá cảnh cũ, vẽ các lưới mới (tên "hub.stl"/"Hub" tô màu hub), dựng lại cây mô hình."""
        self.tat_ban_do(ve_lai=False)
        self._dia_chi = None                        # mô hình mới -> địa chỉ trên cánh phải tính lại
        self._dia_chi_cho = None
        self._luoi_hien = list(zip(ds_ten, ds_luoi))
        self.khung3d.clear_actors()
        self.actor_mo_hinh = []
        for ten, luoi in zip(ds_ten, ds_luoi):
            kieu = KIEU_HUB if os.path.splitext(ten)[0].lower() == "hub" else KIEU_CANH
            self.actor_mo_hinh.append(self.khung3d.add_mesh(luoi, **kieu))

        self.cay.clear()
        self.muc_goc = QTreeWidgetItem(self.cay, [ten_goc])
        self.muc_goc.setIcon(0, self.style().standardIcon(QStyle.SP_FileIcon))
        f = self.muc_goc.font(0)
        f.setBold(True)
        self.muc_goc.setFont(0, f)
        for ten in ds_ten:
            QTreeWidgetItem(self.muc_goc, [ten])
        self.muc_goc.setExpanded(True)

        self.khung3d.reset_camera()

    def mo_stl(self):
        ds, _ = QFileDialog.getOpenFileNames(self, tr("Chọn STL"), "", "STL (*.stl)")
        if not ds:
            return                                  # người dùng bấm Huỷ
        if not any(os.path.basename(p).lower() == "hub.stl" for p in ds):
            duong_dan_hub = os.path.join(os.path.dirname(ds[0]), "Hub.stl")
            if os.path.exists(duong_dan_hub):       # tự thêm Hub.stl nằm cùng thư mục
                ds = ds + [duong_dan_hub]
        self.ds_duong_dan = ds
        self.nguon, self.nguon_la_luoi = ds, False
        self.cv = None
        self.act_luu.setEnabled(False)
        ten = os.path.basename(os.path.dirname(ds[0]))
        self._hien_mo_hinh(ten, [os.path.basename(p) for p in ds], [pv.read(p) for p in ds])
        self._tb_mo = tr("Đã mở %d file STL.") % len(ds)
        self.statusBar().showMessage(self._tb_mo + " " + tr("Đang tìm trục quay, chiều quay và mép dẫn…"))
        self._tinh_dia_chi_nen()

    def dung_tu_bang(self, kq):
        """Nhận kết quả của KhungBangNhap (bảng đã hợp lệ) -> dựng chân vịt và hiện trong khung 3D."""
        try:
            with self._dang_tinh(tr("Đang dựng chân vịt…")):
                cv = sinh_chan_vit(kq["bang"], kieu=kq["kieu"], quay_phai=kq["quay_phai"])
        except Exception as e:
            self.khung_nhap.bao(self.khung_nhap.nhan.text() + tr("<br><b>Không dựng được cánh:</b> %s") % e)
            self.statusBar().showMessage(tr("Không dựng được cánh."))
            return
        self.cv = cv
        ds_luoi = cv["canh"] + [cv["hub"]]
        ds_ten = ["Blade%d" % (k + 1) for k in range(len(cv["canh"]))] + ["Hub"]
        self.nguon, self.nguon_la_luoi = ds_luoi, True
        self.ds_duong_dan = []
        self.act_luu.setEnabled(True)
        self._hien_mo_hinh(tr("Chân vịt dựng từ bảng"), ds_ten, ds_luoi)
        self.o_D.setValue(kq["bang"]["D"]/1000.0)   # bảng nhập ghi D theo mm -> J tự tính lại
        ch = cv["chieu"]
        self.khoi.dat_khung(sau=(0, 0, 1) if ch["huong_dong"] == "+z" else (0, 0, -1),
                            tip=np.asarray(cv["canh"][0].center) - np.asarray(cv["hub"].center),
                            quay_phai=ch["chieu_quay"] == "phải", ve_lai=True)
        self.khung_nhap.bao(self.khung_nhap.nhan.text() + tr("<br><b>Đã dựng %d cánh</b> · quay %s · nước chảy theo %s"
                            " · omega trong CFD phải %s. Lưu ra STL: Ctrl+S.")
                            % (len(cv["canh"]), tr(ch["chieu_quay"]), ch["huong_dong"], tr("ÂM") if ch["omega_dau"] < 0 else tr("DƯƠNG")))
        self.statusBar().showMessage(tr("Đã dựng chân vịt %d cánh từ bảng thông số.") % len(cv["canh"]))

    def luu_ra_stl(self):
        if self.cv is None:
            return
        thu_muc = QFileDialog.getExistingDirectory(self, tr("Chọn thư mục lưu STL"))
        if not thu_muc:
            return
        ten = ["Blade%d.stl" % (k + 1) for k in range(len(self.cv["canh"]))] + ["Hub.stl"]
        trung = [t for t in ten if os.path.exists(os.path.join(thu_muc, t))]
        if trung and QMessageBox.question(self, tr("Lưu STL"), tr("Thư mục đã có %s.\nGhi đè?") % ", ".join(trung)) != QMessageBox.Yes:
            return
        try:
            ds = luu_stl(self.cv, thu_muc)
        except OSError as e:
            QMessageBox.warning(self, tr("Lưu STL"), tr("Không lưu được: %s") % e)
            return
        self.statusBar().showMessage(tr("Đã lưu %d file STL (đơn vị m) vào %s") % (len(ds), thu_muc))

    # ------------------------------------------------------------------ đo thông số
    @contextmanager
    def _dang_tinh(self, chu):
        self.statusBar().showMessage(chu)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            yield
        finally:
            QApplication.restoreOverrideCursor()

    def _co_mo_hinh(self):
        if self.nguon:
            return True
        QMessageBox.information(self, tr("Chưa có mô hình"), tr("Hãy mở STL (Ctrl+O) hoặc dựng chân vịt từ bảng (F3) trước."))
        return False

    def do_thong_so(self):
        if not self._co_mo_hinh():
            return
        don_vi = "m" if self.nguon_la_luoi else DON_VI_STL[self.o_don_vi.currentIndex()][1]
        try:
            with self._dang_tinh(tr("Đang đo thông số chân vịt…")):
                try:
                    th, bang, ghi_chu = do_chan_vit(self.nguon, don_vi=don_vi)
                except ValueError:                  # thường là file chỉ có 1 cánh: dùng số cánh ở bảng điều khiển
                    th, bang, ghi_chu = do_chan_vit(self.nguon, Z=self.o_Z.value(), don_vi=don_vi)
                    ghi_chu.insert(0, tr("Số cánh lấy từ bảng điều khiển: Z = %d.") % self.o_Z.value())
        except Exception as e:
            self.statusBar().showMessage(tr("Không đo được thông số."))
            QMessageBox.warning(self, tr("Đo thông số"), tr("Không đo được thông số:\n%s") % e)
            return
        self.hien_ket_qua(th, bang, ghi_chu)
        self.khung_gp.nhan_ket_qua_do(th)           # bật nút "Lấy P/D, Ae/A0 từ kết quả đo" ở bảng dự đoán
        self.o_D.setValue(2*th["R_m"])              # đường kính đo được -> J tự tính lại
        self.dock_bang.show()
        self.dock_bang.raise_()
        self.statusBar().showMessage(tr("Đo xong: %d trạm · P/D(0.7R) = %.3f · AE/A0 = %.3f · D = %.4f m")
                                     % (th["so_tram"], th["PD_07"], th["AeA0"], 2*th["R_m"]))

    def _hien_dock(self, dock):
        dock.show()
        dock.raise_()

    def ap_dung_de_xuat(self, ts):
        """Đề xuất được chọn ở bảng tối ưu -> bảng dự đoán GP (bản đồ Cpn và bản đồ 3D, nếu đang hiện, tự theo)."""
        self.khung_gp.dat(**ts)
        self.statusBar().showMessage(tr("Đã áp dụng đề xuất: P/D %.3f · Ae/A0 %.3f · giảm bước gốc %.2f · xiên %.2f · dày %.3f · J %.3f"
                                     " — xem thẻ Dự đoán GP (F6) và Bản đồ Cpn (F7).")
                                     % (ts["pd"], ts["ear"], ts["alpha"], ts["skew"], ts["tfac"], ts["J"]))

    def hien_ket_qua(self, tong_hop, bang, ghi_chu):
        """Ghi kết quả của do_chan_vit vào bảng: tổng hợp, bảng theo trạm, ghi chú."""
        b = self.bang_tinh
        cot = list(bang.columns)
        so_cot = max(3, len(cot))
        b.clear()
        b.clearSpans()
        b.setColumnCount(so_cot)
        b.setRowCount(1 + len(tong_hop) + 2 + len(bang) + 2 + len(ghi_chu))
        b.setHorizontalHeaderLabels([chr(65 + i) if i < 26 else str(i + 1) for i in range(so_cot)])

        d = 0
        self.ghi_o(d, 0, tr("TỔNG HỢP"), dam=True)
        for khoa, gia_tri in tong_hop.items():
            d += 1
            self.ghi_o(d, 0, khoa, dam=True)
            self.ghi_o(d, 1, gia_tri)
            self.ghi_o(d, 2, giai_thich(khoa))
            b.setSpan(d, 2, 1, so_cot - 2)

        d += 2
        self.ghi_o(d, 0, tr("THEO TRẠM"), dam=True)
        d += 1
        for j, ten in enumerate(cot):
            self.ghi_o(d, j, ten, dam=True)
        for i in range(len(bang)):
            d += 1
            for j in range(len(cot)):
                self.ghi_o(d, j, bang.iat[i, j])

        d += 2
        self.ghi_o(d, 0, tr("GHI CHÚ"), dam=True)
        for chu in ghi_chu:
            d += 1
            self.ghi_o(d, 0, chu)
            b.setSpan(d, 0, 1, so_cot)
        b.resizeColumnsToContents()

    # ------------------------------------------------------------------ bản đồ nhiệt
    def _hien_ban_do(self, luoi, ten, tieu_de, kieu="tuan_tu", clim=None, loai=None, log=False, luoi_rieng=False, dinh_dang="%.3g"):
        """luoi_rieng=True: lưới không phải mô hình đang hiện (bề mặt CFD, đơn vị m) -> đặt lại camera theo lưới đó."""
        for a in self.actor_mo_hinh:                # ẩn mô hình trơn để không chồng lên bản đồ
            a.SetVisibility(False)
        self.khung3d.remove_actor("vien_xam_thuc", render=False)
        if self.co_ban_do is False:
            self.khung3d.disable_ssao()             # bóng đổ làm tối màu -> đọc nhầm giá trị trên thang màu
        # đổi giữa mô hình đang hiện và một lưới riêng (hai cỡ, hai chỗ khác nhau) thì đặt lại camera; cùng loại thì giữ góc nhìn
        dat_lai = self.kieu_ban_do != loai and (luoi_rieng or self.kieu_ban_do in ("mon_cfd", "luoi_rieng"))
        to_mau(self.khung3d, luoi, ten, kieu=kieu, clim=clim, tieu_de=tieu_de, log=log, dinh_dang=dinh_dang)
        self._dat_thanh_mau()
        if not self.actor_mo_hinh or dat_lai:
            self.khung3d.reset_camera()
        self.co_ban_do = True
        self.kieu_ban_do = loai
        self.act_tat_ban_do.setEnabled(True)
        self.khung3d.render()

    def _dat_thanh_mau(self):
        """Thanh màu nhỏ ở góc dưới bên phải khung 3D, cỡ tính theo pixel nên không phình theo cửa sổ:
        khung 56 px × tối đa 210 px, chừa 40 px bên phải cho tên thang (rộng hơn thanh) khỏi bị cắt."""
        rong = max(self.khung3d.interactor.width(), 1)
        cao = max(self.khung3d.interactor.height(), 1)
        w_px, h_px = 56.0, min(210.0, 0.30*cao)
        for thanh_mau in self.khung3d.scalar_bars.values():
            thanh_mau.SetPosition(max(0.0, 1.0 - (w_px + 40.0)/rong), 28.0/cao)
            thanh_mau.SetPosition2(w_px/rong, h_px/cao)

    def eventFilter(self, doi_tuong, su_kien):
        if su_kien.type() == QEvent.Resize and self.co_ban_do and doi_tuong is self.khung3d.interactor:
            try:
                self._dat_thanh_mau()
            except Exception:                       # khung 3D đang đóng
                pass
        return super().eventFilter(doi_tuong, su_kien)

    def tat_ban_do(self, ve_lai=True):
        if not self.co_ban_do:
            return
        luoi_rieng = self.kieu_ban_do in ("mon_cfd", "luoi_rieng")
        self.khung3d.remove_actor("ban_do_nhiet", render=False)
        self.khung3d.remove_actor("vien_xam_thuc", render=False)
        for cu in list(self.khung3d.scalar_bars.keys()):
            self.khung3d.remove_scalar_bar(cu, render=False)
        for a in self.actor_mo_hinh:
            a.SetVisibility(True)
        self.khung3d.enable_ssao(radius=0.05)
        self.co_ban_do = False
        self.kieu_ban_do = None
        self.act_tat_ban_do.setEnabled(False)
        if luoi_rieng and self.actor_mo_hinh:       # vừa xem bề mặt CFD (khác cỡ, khác chỗ): quay camera về mô hình
            self.khung3d.reset_camera()
        if ve_lai:
            self.khung3d.render()

    @staticmethod
    def _tinh_dia_chi(nguon):
        luoi, V = chuan_bi(nguon)
        return luoi, toa_do_canh(V, luoi)

    def _dia_chi_canh(self):
        """(lưới gộp, địa chỉ r/R, x/c, mặt của từng đỉnh) cho mô hình đang hiện; chỉ tính lại khi đổi mô hình.
        Nếu luồng nền đang tính cho đúng mô hình này thì chờ nó xong thay vì tính lại."""
        if self._dia_chi is None or self._dia_chi[0] is not self.nguon:
            cho = self._dia_chi_cho
            if cho is not None and cho[0] is self.nguon:
                luoi, td = cho[1].result()          # lỗi trong luồng nền được ném lại ở đây
            else:
                luoi, td = self._tinh_dia_chi(self.nguon)
            self._dia_chi = (self.nguon, luoi, td)
        return self._dia_chi[1], self._dia_chi[2]

    def _tinh_dia_chi_nen(self):
        """Mở STL xong: tính nền trục quay, chiều nước chảy, chiều quay (cùng địa chỉ trên cánh, dùng lại cho bản đồ)
        rồi xoay khối điều hướng theo mô hình. Cửa sổ vẫn dùng được trong lúc tính."""
        nguon = self.nguon
        fut = self._luong.submit(self._tinh_dia_chi, nguon)
        self._dia_chi_cho = (nguon, fut)
        fut.add_done_callback(lambda f: self.xong_dia_chi.emit(nguon, f))

    def _nhan_dia_chi(self, nguon, fut):
        if self._dia_chi_cho is None or self._dia_chi_cho[1] is not fut or nguon is not self.nguon:
            return                                  # đã mở mô hình khác trong lúc tính
        try:
            luoi, td = fut.result()
            if self._dia_chi is None or self._dia_chi[0] is not nguon:
                self._dia_chi = (nguon, luoi, td)
            ten = self._dat_khung_theo(luoi, td)
            tb = tr("Khối điều hướng: Tip = %s, quay %s, Aft Hub = phía nước chảy ra.") % (ten, tr(td["chieu_quay"]))
        except Exception:
            self.khoi.dat_khung(ve_lai=True)
            tb = tr("Chưa xác định được trục quay / chiều quay: khối điều hướng giữ hướng mặc định (trục z).")
        if self._tb_mo and self.statusBar().currentMessage().startswith(self._tb_mo):
            self.statusBar().showMessage(self._tb_mo + " " + tb)

    def _dat_khung_theo(self, luoi, td):
        """Xoay khối điều hướng theo trục và chiều quay đã tìm. Cánh tham chiếu (Tip) = lưới cánh đầu tiên đang hiện
        (thường là Blade1); nếu chỉ có một lưới gộp thì lấy cánh số 0 của địa chỉ trên cánh. Trả về tên cánh đó."""
        tam = np.asarray(luoi.field_data["truc_tam"], float)
        huong = np.asarray(luoi.field_data["truc_huong"], float)
        sau = huong if td["huong_dong"] == "+z" else -huong
        R = float(np.max(np.linalg.norm(np.cross(np.asarray(luoi.points) - tam, huong), axis=1)))
        ten, tip = None, None
        for t, m in self._luoi_hien:
            if "hub" not in os.path.splitext(t)[0].lower():
                d = np.asarray(m.center) - tam
                if np.linalg.norm(d - (d @ huong)*huong) > 0.15*R:
                    ten, tip = os.path.splitext(t)[0], d
                break
        if tip is None:
            ten = tr("cánh 1")
            tip = np.asarray(luoi.points)[np.asarray(td["canh"]) == 0].mean(0) - tam
        self.khoi.dat_khung(sau=sau, tip=tip, quay_phai=td["chieu_quay"] == "phải", ve_lai=True)
        return ten

    def to_ban_do_cpn(self, *_, tu_dong=False):
        """Bản đồ Cpn dự đoán (bảng Bản đồ Cpn) tô lên cánh đang hiện, viền đen quanh vùng −Cpn > σn.
        tu_dong=True: gọi lại sau khi đổi tham số — lặng lẽ bỏ qua nếu thiếu mô hình."""
        bd = self.khung_cpn.bd
        if bd is None:
            if not tu_dong:
                self._hien_dock(self.dock_cpn)
                QMessageBox.information(self, tr("Bản đồ Cpn"), tr("Chưa có mô hình bản đồ Cpn (đang nạp, hoặc chưa chọn được) — "
                                        "xem bảng Bản đồ Cpn và xâm thực."))
            return
        if not self.nguon:
            if not tu_dong:
                self._co_mo_hinh()
            return
        s = self.khung_cpn.sigma
        L = gioi_han_mau(s)
        try:
            with self._dang_tinh(tr("Đang tô bản đồ Cpn…")):
                luoi, td = self._dia_chi_canh()
                luoi["Cpn"] = ap_ban_do(td, bd)
                self._hien_ban_do(luoi, "Cpn", tr("Cpn dự đoán"), kieu="phan_ky", clim=(-L, L), loai="cpn")
                self._ve_vien_xam_thuc(luoi, td, s)
        except Exception as e:
            self.statusBar().showMessage(tr("Không tô được bản đồ Cpn."))
            if not tu_dong:
                QMessageBox.warning(self, tr("Bản đồ Cpn"), tr("Không tô được bản đồ Cpn:\n%s") % e)
            return
        ts = self.khung_cpn._ts
        self.statusBar().showMessage(
            tr("Bản đồ Cpn dự đoán của P/D %.3f · Ae/A0 %.3f · J %.3f, tra theo (r/R, x/c, mặt) lên cánh đang hiện (%d cánh) · "
            "viền đen: −Cpn = σn = %.2f · tự tô lại khi đổi tham số") % (ts["pd"], ts["ear"], ts["J"], td["Z"], s))

    def _ve_vien_xam_thuc(self, luoi, td, s):
        """Đường −Cpn = σn, vẽ thành ống mảnh (vắt qua bề mặt nên luôn thấy). Tính RIÊNG trên từng mặt (hút / đẩy):
        nếu tính trên cả lưới, chỗ mép cánh nơi mặt hút đang vượt σn giáp mặt đẩy cũng thành một đường, viền cả mép cánh."""
        gt = np.asarray(luoi["Cpn"], float)
        F = luoi.faces.reshape(-1, 4)[:, 1:]
        ds = []
        for dau in (1.0, -1.0):
            chon = np.flatnonzero(np.all(td["mat"][F] == dau, axis=1))   # tam giác nằm trọn trên một mặt
            if chon.size == 0:
                continue
            mat = pv.PolyData(luoi.points, np.column_stack([np.full(chon.size, 3), F[chon]]).ravel())
            mat["c"] = np.where(np.isfinite(gt), gt, 99.0)
            v = mat.contour([-s], scalars="c")
            if v.n_points >= 2:
                ds.append(v)
        if not ds:
            return
        r = 0.0025*float(np.linalg.norm(np.ptp(np.asarray(luoi.points), axis=0)))
        ong = []
        for v in ds:
            try:
                v = v.strip()                           # nối các đoạn thành đường liền -> ống trơn ở chỗ nối
            except Exception:
                pass
            ong.append(v.tube(radius=r, n_sides=8))
        ong = ong[0] if len(ong) == 1 else ong[0].merge(ong[1:])
        if not isinstance(ong, pv.PolyData):
            ong = ong.extract_surface()
        self.khung3d.add_mesh(ong, color="#191919", name="vien_xam_thuc",
                              smooth_shading=True, ambient=0.3, diffuse=0.5, reset_camera=False)

    def _cpn_doi(self):
        """Tham số / σn đổi: nếu bản đồ 3D đang là bản đồ Cpn thì tô lại."""
        if self.kieu_ban_do == "cpn" and self.co_ban_do:
            self.to_ban_do_cpn(tu_dong=True)

    # ------------------------------------------------------------------ bản đồ mài mòn
    def to_ban_do_mon(self, *_, tu_dong=False):
        """Bản đồ mòn dự đoán (bảng Bản đồ mài mòn) tô lên cánh đang hiện, tra theo (r/R, x/c, mặt).
        tu_dong=True: gọi lại sau khi đổi tham số / điều kiện — lặng lẽ bỏ qua nếu thiếu mô hình."""
        k = self.khung_mon
        if k.bd is None:
            if not tu_dong:
                self._hien_dock(self.dock_mon)
                k.dam_bao_nap()
                QMessageBox.information(self, tr("Bản đồ mài mòn"), tr("Chưa có mô hình bản đồ mòn (đang nạp, hoặc chưa chọn được) — "
                                        "xem bảng Bản đồ mài mòn (F9)."))
            return
        if not self.nguon:
            if not tu_dong:
                self._co_mo_hinh()
            return
        lo, hi = k.clim()
        try:
            with self._dang_tinh(tr("Đang tô bản đồ mòn…")):
                luoi, td = self._dia_chi_canh()
                gt = ap_ban_do(td, k.bd)
                luoi["mon"] = np.maximum(gt, lo) if k.thang_log() else gt
                self._hien_ban_do(luoi, "mon", tr("mòn dự đoán\n[µm/1000 h]"), clim=(lo, hi), loai="mon", log=k.thang_log(),
                                  dinh_dang=self._so_thang(hi))
        except Exception as e:
            self.statusBar().showMessage(tr("Không tô được bản đồ mòn."))
            if not tu_dong:
                QMessageBox.warning(self, tr("Bản đồ mài mòn"), tr("Không tô được bản đồ mòn:\n%s") % e)
            return
        ts = k._ts
        self.statusBar().showMessage(
            tr("Bản đồ mòn dự đoán của P/D %.3f · Ae/A0 %.3f (học ở J = 0,1), cát %.0f mg/L, tra theo (r/R, x/c, mặt) lên cánh "
               "đang hiện (%d cánh) · thang 0–%.3g µm/1000 h · tự tô lại khi đổi tham số")
            % (ts["pd"], ts["ear"], k.o_ssc.value()*k.o_cat.value(), td["Z"], hi))

    @staticmethod
    def _so_thang(hi):
        """số trên thanh màu mòn: số nguyên khi thang lớn (1.09e+03 thì tràn khỏi khung 3D)."""
        return "%.0f" if hi >= 20 else "%.3g"

    def mo_mon_cfd(self):
        self._hien_dock(self.dock_mon)
        self.khung_mon.mo_cfd(0)

    def to_ban_do_mon_cfd(self, i=0, tu_dong=False):
        """Tô bề mặt CFD (lần thả hạt thứ i của bảng Bản đồ mài mòn) theo tốc độ mòn, cùng thang với bản đồ dự đoán."""
        k = self.khung_mon
        c = k.cfd[i] if 0 <= i < len(k.cfd) else None
        if c is None or c["kq"] is None:
            return
        lo, hi = k.clim()
        try:
            luoi = mon_cfd_v1.luoi_3d(c["G"], c["kq"]["rate"])
            if k.thang_log():
                luoi.cell_data["mon"] = np.maximum(luoi.cell_data["mon"], lo)
            self._hien_ban_do(luoi, "mon", tr("mòn CFD\n[µm/1000 h]"), clim=(lo, hi), loai="mon_cfd", log=k.thang_log(),
                              luoi_rieng=True, dinh_dang=self._so_thang(hi))
        except Exception as e:
            if not tu_dong:
                QMessageBox.warning(self, tr("Bản đồ mài mòn"), tr("Không tô được bề mặt CFD:\n%s") % e)
            return
        self._mon_cfd_i = i
        cs = c["kq"]["chi_so"]
        self.statusBar().showMessage(tr("Mòn CFD: %s · trung bình %.3g µm/1000 h · thể tích %.3g mm³/1000 h · thang 0–%.3g "
                                        "(cỡ mô hình, D = %.4g m)") % (c["G"]["ten"], cs["tb"], cs["the_tich"], hi, 2*c["G"]["R"]))

    def _mon_doi(self):
        """Tham số / điều kiện / thang đổi: nếu bản đồ 3D đang là bản đồ mòn thì tô lại."""
        if not self.co_ban_do:
            return
        if self.kieu_ban_do == "mon":
            self.to_ban_do_mon(tu_dong=True)
        elif self.kieu_ban_do == "mon_cfd":
            co = [i for i, c in enumerate(self.khung_mon.cfd) if c is not None and c["kq"] is not None]
            if self._mon_cfd_i in co:
                self.to_ban_do_mon_cfd(self._mon_cfd_i, tu_dong=True)
            elif co:                                # vừa bỏ lần thả đang tô (bỏ so sánh): tô lần còn lại
                self.to_ban_do_mon_cfd(co[0], tu_dong=True)
            else:
                self.tat_ban_do()

    def to_ban_do_cfd(self):
        """Đọc bề mặt cánh do OpenFOAM xuất (patch.vtk) và tô theo một đại lượng trong file."""
        duong_dan, _ = QFileDialog.getOpenFileName(self, tr("Chọn bề mặt CFD"), "", tr("VTK (*.vtk *.vtp *.vtu);;Tất cả (*)"))
        if not duong_dan:
            return
        try:
            with self._dang_tinh(tr("Đang đọc bề mặt CFD…")):
                luoi = doc_be_mat_cfd(duong_dan)
        except Exception as e:
            QMessageBox.warning(self, tr("Bề mặt CFD"), tr("Không đọc được file:\n%s") % e)
            return
        DO_LON = tr(" (độ lớn)")
        ds = []
        for ten in luoi.point_data.keys():
            a = np.asarray(luoi.point_data[ten])
            if a.dtype.kind not in "fiu":
                continue
            if a.ndim == 1:
                ds.append(ten)
            elif a.ndim == 2 and a.shape[1] in (2, 3):
                ds.append(ten + DO_LON)
        if not ds:
            QMessageBox.information(self, tr("Bề mặt CFD"), tr("File không có đại lượng số nào để tô."))
            return
        chon, ok = QInputDialog.getItem(self, tr("Bề mặt CFD"), tr("Tô theo đại lượng:"), ds, 0, False)
        if not ok:
            return
        if chon.endswith(DO_LON):
            goc = chon[:-len(DO_LON)]
            chon = "|%s|" % goc
            luoi[chon] = np.linalg.norm(np.asarray(luoi.point_data[goc], float), axis=1)
        gt = np.asarray(luoi[chon], float)
        kieu = "phan_ky" if np.nanmin(gt) < 0 < np.nanmax(gt) else "tuan_tu"   # có dấu quanh 0 -> thang hai màu
        self._hien_ban_do(luoi, chon, chon, kieu=kieu, loai="luoi_rieng", luoi_rieng=True)
        self.statusBar().showMessage(tr("Bề mặt CFD: %s · tô theo %s") % (os.path.basename(duong_dan), chon))

    # ------------------------------------------------------------------ ngôn ngữ
    # Hộp hỏi viết bằng ngôn ngữ VỪA CHỌN (tr() đang cố định theo ngôn ngữ cũ của phiên này): (tiêu đề, báo, hỏi)
    HOI_KHOI_DONG_LAI = {
        "vi": ("Ngôn ngữ", "Giao diện sẽ chuyển sang tiếng Việt khi mở lại app.", "Khởi động lại ngay?"),
        "en": ("Language", "The interface will switch to English when the app is reopened.", "Restart now?")}
    LOI_KHOI_DONG_LAI = "Không tự khởi động lại được — hãy mở lại app.\nCould not restart automatically — please reopen the app."

    def doi_ngon_ngu(self, ma):
        """Lưu ngôn ngữ đã chọn; chuỗi giao diện chỉ đổi khi app mở lại (hỏi có khởi động lại ngay không)."""
        luu_ngon_ngu(ma)
        if ma == NGON_NGU:                          # chọn lại đúng ngôn ngữ đang dùng: chỉ cần nhớ
            return
        tieu_de, bao, hoi = self.HOI_KHOI_DONG_LAI[ma]
        if QMessageBox.question(self, tieu_de, bao + "\n" + hoi) != QMessageBox.Yes:
            self.statusBar().showMessage(bao)
            return
        os.environ["PROPAPP_LANG"] = ma            # app mới thừa hưởng (thắng cả biến môi trường cũ, nếu có)
        thu_tu = bo_tham_so_ngon_ngu(sys.argv)      # bỏ --lang cũ, nếu có
        if getattr(sys, "frozen", False):           # bản đóng gói: sys.executable chính là app
            ok = QProcess.startDetached(sys.executable, thu_tu[1:], os.getcwd())
        else:
            ok = QProcess.startDetached(sys.executable, [os.path.abspath(thu_tu[0])] + thu_tu[1:], os.getcwd())
        if ok[0] if isinstance(ok, tuple) else ok:
            self.close()
        else:
            QMessageBox.warning(self, tieu_de, self.LOI_KHOI_DONG_LAI)

    def closeEvent(self, su_kien):
        self._luong.shutdown(wait=False, cancel_futures=True)
        self.khung_gp.cho_nap_xong()                # luồng nạp mô hình phải xong trước khi huỷ bảng
        self.khung_cpn.cho_nap_xong()
        self.khung_mon.cho_nap_xong()
        self.khung3d.close()                        # tránh lỗi OpenGL khi thoát
        super().closeEvent(su_kien)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Main()
    w.showMaximized()
    sys.exit(app.exec())
