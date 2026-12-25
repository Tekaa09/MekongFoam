# -*- coding: utf-8 -*-
"""
du_doan_gp_v1.py — DÙNG MÔ HÌNH GP (do gp_v9.py hoặc gp_v8.py huấn luyện) TRONG APP: dự đoán KT, 10KQ, η của chân vịt B4 kèm dải bất định.

Mô hình (ket_qua_gp/mo_hinh_gp.pkl):
    KT = KT hồi quy B-series (Oosterveld & van Oossanen 1975) + δKT(x)      KQ tương tự      η = J·KT / (2π·KQ)
    x = (P/D, Ae/A0, alpha, skew, tfac, J), mỗi biến chuẩn hoá về [0, 1] theo khoảng thiết kế BIEN.
    σ đã nhân hệ số hiệu chỉnh c_kt, c_kq, c_eta (từ kiểm định bỏ-một-thiết-kế) -> dải ±2σ ≈ 95 %.
Ý nghĩa tham số (geom_ocp_v4 --b4): pd = P/D tại 0.7R; ear = Ae/A0; alpha = mức giảm bước ở gốc (1 = chuẩn B4, 0 = bước
không đổi); skew = hệ số độ lệch giữa dây cung (1 = chuẩn); tfac = hệ số độ dày (1 = chuẩn t/D = Ar − Br·Z).
CHỈ ĐÚNG cho họ đã học: B 4 cánh, rake 15°, trong khoảng BIEN. Ra ngoài khoảng là ngoại suy.

File pkl chứa đối tượng __main__.MoHinh của gp_v8.py / gp_v9.py. doc_mo_hinh() chuyển nó về lớp MoHinh ở đây (cùng thuộc tính,
cùng công thức) và CHỈ cho nạp lớp của numpy / scikit-learn, vì pickle là mã chạy được.
Cần: pip install scikit-learn==1.9.1 (đúng bản đã lưu mô hình).

Dùng:
    from du_doan_gp_v1 import doc_mo_hinh
    M, canh_bao = doc_mo_hinh(r"...\\mo_hinh_gp.pkl")
    kq = M.du_doan({"pd": [0.8], "ear": [0.6], "alpha": [1.0], "skew": [1.0], "tfac": [1.0], "J": [0.3]})
    # kq: KT, KQ, eta, sKT, sKQ, seta, KT_hq, KQ_hq (mảng numpy)
Trong app: KhungDuDoan (chọn mô hình + ô nhập + kết quả + đồ thị KT, 10KQ, η theo J), đặt vào một QDockWidget.
Mỗi lần tham số đổi, khung phát tín hiệu doi_tham_so(dict) để bảng bản đồ Cpn và bảng đề xuất dùng chung bộ tham số.
Chạy thử riêng:  python du_doan_gp_v1.py duong_dan\\mo_hinh_gp.pkl
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import io
import math
import os
import pickle
import warnings

import numpy as np

# ------------------------------------------------------------------ phần tính (không dính tới giao diện)
BIEN = [("pd", 0.55, 1.00), ("ear", 0.40, 0.90), ("alpha", 0.0, 1.0),
        ("skew", 0.5, 1.8), ("tfac", 0.85, 1.30), ("J", 0.1, 0.5)]          # khoảng chuẩn hoá của gp_v8 (= khoảng đã học)
TEN_BIEN = {"pd": "P/D", "ear": "Ae/A0", "alpha": tr("giảm bước gốc"), "skew": tr("hệ số xiên"), "tfac": tr("hệ số dày"), "J": "J"}
Z = 4

# Hồi quy Wageningen B-series, Oosterveld & van Oossanen (1975), Re = 2e6 — chép nguyên từ bseries_compare_v2.py
# (J, P/D, Ae/A0, Z) -> (hệ số, mũ J, mũ P/D, mũ Ae/A0, mũ Z)
KT_TERMS = [
    (0.00880496,0,0,0,0),(-0.204554,1,0,0,0),(0.166351,0,1,0,0),(0.158114,0,2,0,0),
    (-0.147581,2,0,1,0),(-0.481497,1,1,1,0),(0.415437,0,2,1,0),(0.0144043,0,0,0,1),
    (-0.0530054,2,0,0,1),(0.0143481,0,1,0,1),(0.0606826,1,1,0,1),(-0.0125894,0,0,1,1),
    (0.0109689,1,0,1,1),(-0.133698,0,3,0,0),(0.00638407,0,6,0,0),(-0.00132718,2,6,0,0),
    (0.168496,3,0,1,0),(-0.0507214,0,0,2,0),(0.0854559,2,0,2,0),(-0.0504475,3,0,2,0),
    (0.010465,1,6,2,0),(-0.00648272,2,6,2,0),(-0.00841728,0,3,0,1),(0.0168424,1,3,0,1),
    (-0.00102296,3,3,0,1),(-0.0317791,0,3,1,1),(0.018604,1,0,2,1),(-0.00410798,0,2,2,1),
    (-0.000606848,0,0,0,2),(-0.0049819,1,0,0,2),(0.0025983,2,0,0,2),(-0.000560528,3,0,0,2),
    (-0.00163652,1,2,0,2),(-0.000328787,1,6,0,2),(0.000116502,2,6,0,2),(0.000690904,0,0,1,2),
    (0.00421749,0,3,1,2),(0.0000565229,3,6,1,2),(-0.00146564,0,3,2,2),]
KQ_TERMS = [
    (0.00379368,0,0,0,0),(0.00886523,2,0,0,0),(-0.032241,1,1,0,0),(0.00344778,0,2,0,0),
    (-0.0408811,0,1,1,0),(-0.108009,1,1,1,0),(-0.0885381,2,1,1,0),(0.188561,0,2,1,0),
    (-0.00370871,1,0,0,1),(0.00513696,0,1,0,1),(0.0209449,1,1,0,1),(0.00474319,2,1,0,1),
    (-0.00723408,2,0,1,1),(0.00438388,1,1,1,1),(-0.0269403,0,2,1,1),(0.0558082,3,0,1,0),
    (0.0161886,0,3,1,0),(0.00318086,1,3,1,0),(0.015896,0,0,2,0),(0.0471729,1,0,2,0),
    (0.0196283,3,0,2,0),(-0.0502782,0,1,2,0),(-0.030055,3,1,2,0),(0.0417122,2,2,2,0),
    (-0.0397722,0,3,2,0),(-0.00350024,0,6,2,0),(-0.0106854,3,0,0,1),(0.00110903,3,3,0,1),
    (-0.000313912,0,6,0,1),(0.0035985,3,0,1,1),(-0.00142121,0,6,1,1),(-0.00383637,1,0,2,1),
    (0.0126803,0,2,2,1),(-0.00318278,2,3,2,1),(0.00334268,0,6,2,1),(-0.00183491,1,1,0,2),
    (0.000112451,3,2,0,2),(-0.0000297228,3,6,0,2),(0.000269551,1,0,1,2),(0.00083265,2,0,1,2),
    (0.00155334,0,2,1,2),(0.000302683,0,6,1,2),(-0.0001843,0,0,2,2),(-0.000425399,0,3,2,2),
    (0.0000869243,3,3,2,2),(-0.0004659,0,6,2,2),(0.0000554194,1,6,2,2),]


def _da_thuc(T, J, PD, A, Zc):
    return sum(c*J**s*PD**t*A**u*Zc**v for c, s, t, u, v in T)


def chuan_hoa(cols):
    return np.column_stack([(np.asarray(cols[k], float) - lo)/(hi - lo) for k, lo, hi in BIEN])


def hoi_quy(pd, ear, J):
    pd, ear, J = np.broadcast_arrays(np.asarray(pd, float), np.asarray(ear, float), np.asarray(J, float))
    return _da_thuc(KT_TERMS, J, pd, ear, Z), _da_thuc(KQ_TERMS, J, pd, ear, Z)


class MoHinh:
    """Hai GP: δKT và δKQ; dự đoán KT, KQ, η kèm độ lệch chuẩn. Giống hệt MoHinh của gp_v8.py."""
    def __init__(self, gp_kt, gp_kq, c_kt=1.0, c_kq=1.0, c_eta=1.0):
        self.gkt, self.gkq = gp_kt, gp_kq
        self.c_kt, self.c_kq, self.c_eta = c_kt, c_kq, c_eta

    def du_doan(self, cols):
        X = chuan_hoa(cols)
        kth, kqh = hoi_quy(cols["pd"], cols["ear"], cols["J"])
        mt, st = self.gkt.predict(X, return_std=True)
        mq, sq = self.gkq.predict(X, return_std=True)
        st, sq = st*getattr(self, "c_kt", 1.0), sq*getattr(self, "c_kq", 1.0)
        kt, kq = kth + mt, kqh + mq
        J = np.asarray(cols["J"], float)
        eta = J*kt/(2*np.pi*np.maximum(kq, 1e-9))
        se = np.abs(eta)*np.sqrt((st/np.maximum(np.abs(kt), 1e-9))**2 + (sq/np.maximum(np.abs(kq), 1e-9))**2)
        se = se*getattr(self, "c_eta", 1.0)/max(getattr(self, "c_kt", 1.0), getattr(self, "c_kq", 1.0))
        return dict(KT=kt, KQ=kq, eta=eta, sKT=st, sKQ=sq, seta=se, KT_hq=kth, KQ_hq=kqh)


class _NapCoKiemSoat(pickle.Unpickler):
    """Chỉ cho dựng lớp của numpy / scikit-learn; MoHinh (của bất kỳ module nào, thường là __main__) -> lớp ở trên."""
    def find_class(self, module, name):
        if name == "MoHinh":
            return MoHinh
        if module.split(".")[0] in ("numpy", "sklearn", "scipy") or (module, name) == ("copyreg", "_reconstructor"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(tr("file chứa %s.%s — không phải mô hình GP của gp_v8.py / gp_v9.py") % (module, name))


def doc_mo_hinh(duong_dan):
    """-> (MoHinh, list câu cảnh báo). Lỗi (thiếu scikit-learn, file lạ) -> ValueError có lời giải thích."""
    try:
        import sklearn  # noqa: F401
    except ImportError:
        raise ValueError(tr("chưa cài scikit-learn: chạy  .venv\\Scripts\\python.exe -m pip install scikit-learn==1.9.1"))
    with open(duong_dan, "rb") as f:
        du_lieu = f.read()          # đọc một lần: pickle đọc từng mẩu nhỏ, qua \\wsl.localhost chậm hơn hàng chục lần
    with warnings.catch_warnings(record=True) as ds_canh_bao:
        warnings.simplefilter("always")
        try:
            M = _NapCoKiemSoat(io.BytesIO(du_lieu)).load()
        except (pickle.UnpicklingError, AttributeError, ModuleNotFoundError, EOFError) as e:
            raise ValueError(tr("không đọc được mô hình: %s") % e)
    if not isinstance(M, MoHinh) or not all(hasattr(M, k) for k in ("gkt", "gkq")):
        raise ValueError(tr("file không phải mô hình GP của gp_v8.py / gp_v9.py (không có gkt, gkq)"))
    if M.gkt.n_features_in_ != len(BIEN):
        raise ValueError(tr("mô hình có %d biến đầu vào, app cần %d") % (M.gkt.n_features_in_, len(BIEN)))
    canh_bao = sorted({str(w.message).split("\n")[0] for w in ds_canh_bao
                       if "version" in str(w.message).lower()})                      # vd: lệch phiên bản scikit-learn
    return M, canh_bao


def so_thiet_ke(M):
    """số thiết kế đã học = số bộ 5 tham số hình học khác nhau trong dữ liệu huấn luyện."""
    return len(np.unique(np.round(np.asarray(M.gkt.X_train_)[:, :5], 9), axis=0))


def ngoai_khoang(tham_so):
    """-> list (tên, giá trị, thấp, cao) của các biến nằm ngoài khoảng đã học."""
    return [(k, float(tham_so[k]), lo, hi) for k, lo, hi in BIEN if not lo - 1e-9 <= float(tham_so[k]) <= hi + 1e-9]


def duong_cong(M, tham_so, Js):
    """Dự đoán dọc theo J (các tham số khác giữ nguyên)."""
    Js = np.asarray(Js, float)
    cols = {k: np.full(len(Js), float(tham_so[k])) for k, _, _ in BIEN}
    cols["J"] = Js
    return M.du_doan(cols)


def tu_ket_qua_do(tong_hop):
    """
    Kết quả do_chan_vit (do_thong_so_v2) -> ({"pd", "ear"}, list ghi chú).
    P/D: bản vẽ B-series đo bước trên MẶT ĐẨY, nên dùng PD_07_m khi phép đo thấy mặt đẩy phẳng (he_goi_y = "mặt đẩy"),
    nếu không thì dùng PD_07 (hệ mũi–đuôi) và ghi rõ. alpha, skew, tfac là tham số dựng hình, không suy ngược ở đây.
    """
    ghi_chu = []
    if tong_hop.get("he_goi_y") == "mặt đẩy" and np.isfinite(tong_hop.get("PD_07_m", np.nan)):
        pd = tong_hop["PD_07_m"]
        ghi_chu.append(tr("P/D lấy theo hệ mặt đẩy (PD_07_m = %.3f), như bản vẽ B-series.") % pd)
    else:
        pd = tong_hop["PD_07"]
        ghi_chu.append(tr("P/D lấy theo hệ mũi–đuôi (PD_07 = %.3f): mặt đẩy không phẳng, khác cách đo của B-series.") % pd)
    if tong_hop.get("Z") != Z:
        ghi_chu.append(tr("Chân vịt đo được có Z = %s, nhưng mô hình chỉ học chân vịt B %d cánh.") % (tong_hop.get("Z"), Z))
    ghi_chu.append(tr("Giảm bước gốc, hệ số xiên, hệ số dày: tự điền (1 = chuẩn B4)."))
    return {"pd": float(pd), "ear": float(tong_hop["AeA0"])}, ghi_chu


# ------------------------------------------------------------------ khung giao diện
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal                  # noqa: E402
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,  # noqa: E402
                               QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget)


class NapNen(QThread):
    """Nạp mô hình ở luồng phụ: lần đầu mở ổ \\\\wsl.localhost, Windows phải khởi động WSL (có khi ~20 s), cửa sổ không được treo."""
    xong = Signal(str, object, object, object)          # đường dẫn, mô hình, cảnh báo, lỗi (None nếu được)

    def __init__(self, ham_doc, duong_dan, parent=None):
        super().__init__(parent)
        self._ham_doc, self._duong_dan = ham_doc, duong_dan

    def run(self):
        try:
            M, canh_bao = self._ham_doc(self._duong_dan)
        except Exception as e:                           # mọi lỗi về luồng chính, không để luồng phụ chết lặng
            self.xong.emit(self._duong_dan, None, None, e)
            return
        self.xong.emit(self._duong_dan, M, canh_bao, None)


def chu_loi(e):
    return str(e) if isinstance(e, (OSError, ValueError)) else "%s: %s" % (type(e).__name__, e)

MAC_DINH = {"pd": 0.80, "ear": 0.60, "alpha": 1.0, "skew": 1.0, "tfac": 1.0, "J": 0.30}
PHAM_VI_O = {"pd": (0.3, 1.6), "ear": (0.2, 1.3), "alpha": (0.0, 1.5), "skew": (0.0, 2.5), "tfac": (0.5, 1.8), "J": (0.0, 2.0)}
# màu đồ thị: 3 ô đầu của bảng màu phân loại đã kiểm định (xanh lam, cam, xanh ngọc) — sáng / tối
MAU = {"sang": dict(nen="#ffffff", chu="#191919", chu_phu="#666666", luoi="#e6e6e6", ngoai="#f0efec",
                    loat=("#257de0", "#f47230", "#00b894")),
       "toi": dict(nen="#191919", chu="#efefef", chu_phu="#9c9c9c", luoi="#333333", ngoai="#262626",
                   loat=("#338ced", "#e76624", "#00a888"))}
MAU_NGOAI_KHOANG = "background-color: #fdecc8; color: #1f1f1f;"


def _ten_ngan(duong_dan):
    """\\...\\thu_tong_v23_gfb\\da_loc\\ket_qua_gp\\mo_hinh_gp.pkl -> 'thu_tong_v23_gfb/…/mo_hinh_gp.pkl'"""
    p = os.path.abspath(duong_dan)
    thu_muc = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(p))))
    return "%s/…/%s" % (thu_muc, os.path.basename(p))


class KhungDuDoan(QWidget):
    """Chọn mô hình + ô nhập 6 tham số + kết quả tại J + đồ thị KT, 10KQ, η theo J. Tự nạp mô hình lần đầu được hiện ra.
    mo_hinh_mac_dinh: một đường dẫn, hoặc list (nhãn, đường dẫn) các mô hình có sẵn (mục đầu = mặc định)."""
    doi_tham_so = Signal(dict)          # phát sau mỗi lần tính lại (tham số hoặc mô hình đổi)
    da_nap = Signal()                   # nạp mô hình xong (được hay lỗi)
    KHOA_CAI_DAT = "mo_hinh_gp_chon_v9"    # đổi tên khoá mỗi khi đổi mô hình mặc định: app lưu cả mô hình mặc định đã nạp,
                                           # nên khoá cũ ("mo_hinh_gp", "mo_hinh_gp_chon") vẫn trỏ mô hình cũ -> bỏ qua

    def __init__(self, mo_hinh_mac_dinh=None, parent=None):
        super().__init__(parent)
        self.M, self.duong_dan, self._da_thu_nap = None, None, False
        self._luong, self._cho = None, None            # luồng đang nạp, file chờ nạp tiếp
        self._cai_dat = QSettings("MekongFoam", "PropApp")
        if isinstance(mo_hinh_mac_dinh, str):
            mo_hinh_mac_dinh = [(_ten_ngan(mo_hinh_mac_dinh), mo_hinh_mac_dinh)]
        self._ds_mac_dinh = list(mo_hinh_mac_dinh or [])
        self._th_do = None

        self.chon = QComboBox()
        self.chon.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.chon.setMinimumContentsLength(18)
        for nhan, duong_dan in self._ds_mac_dinh:
            self.chon.addItem(nhan, duong_dan)
            self.chon.setItemData(self.chon.count() - 1, duong_dan, Qt.ToolTipRole)
        self.chon.activated.connect(self._chon_mo_hinh)        # chỉ khi người dùng chọn, không phải khi code đặt
        nut_mo = QPushButton(tr("Mở…"))
        nut_mo.setToolTip(tr("Mở một file mo_hinh_gp.pkl khác (do gp_v8.py / gp_v9.py lưu)"))
        nut_mo.clicked.connect(self.mo)
        hang_mo = QHBoxLayout()
        hang_mo.addWidget(QLabel(tr("Mô hình")))
        hang_mo.addWidget(self.chon, 1)
        hang_mo.addWidget(nut_mo)
        self.nhan_mo_hinh = QLabel(tr("Chưa nạp mô hình GP."))
        self.nhan_mo_hinh.setWordWrap(True)
        self.nhan_mo_hinh.setTextInteractionFlags(Qt.TextSelectableByMouse)

        mau = QFormLayout()
        self.o = {}
        for k, lo, hi in BIEN:
            o = QDoubleSpinBox()
            o.setDecimals(3)
            o.setRange(*PHAM_VI_O[k])
            o.setSingleStep(0.05 if k == "J" else 0.01)
            o.setValue(MAC_DINH[k])
            o.setToolTip(tr("Khoảng đã học: %g – %g. Ngoài khoảng này là ngoại suy (ô tô vàng).") % (lo, hi))
            o.valueChanged.connect(self._hen_cap_nhat)
            self.o[k] = o
            mau.addRow("%s  [%g–%g]" % (TEN_BIEN[k], lo, hi), o)

        self.nut_do = QPushButton(tr("Lấy P/D, Ae/A0 từ kết quả đo"))
        self.nut_do.setEnabled(False)
        self.nut_do.setToolTip(tr("Đo thông số trước (Phân tích → Đo thông số, F5)"))
        self.nut_do.clicked.connect(self.lay_tu_ket_qua_do)
        nut_chuan = QPushButton(tr("B4 chuẩn"))
        nut_chuan.setToolTip(tr("Giảm bước gốc = hệ số xiên = hệ số dày = 1"))
        nut_chuan.clicked.connect(self.b4_chuan)
        hang_nut = QHBoxLayout()
        hang_nut.addWidget(self.nut_do)
        hang_nut.addWidget(nut_chuan)
        hang_nut.addStretch()

        self.nhan_ghi_chu = QLabel("")
        self.nhan_ghi_chu.setWordWrap(True)
        self.nhan_kq = QLabel("")
        self.nhan_kq.setWordWrap(True)
        self.nhan_kq.setTextInteractionFlags(Qt.TextSelectableByMouse)

        from matplotlib.figure import Figure                                          # nạp muộn: chỉ khi có khung
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        self.hinh = Figure(figsize=(4.2, 3.2), layout="constrained")
        self.ve = FigureCanvasQTAgg(self.hinh)
        self.ve.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.ve.setMinimumHeight(260)
        self.ve.mpl_connect("motion_notify_event", self._re_chuot)
        self.ve.mpl_connect("axes_leave_event", self._roi_chuot)

        cot = QVBoxLayout(self)
        cot.addLayout(hang_mo)
        cot.addWidget(self.nhan_mo_hinh)
        cot.addLayout(mau)
        cot.addLayout(hang_nut)
        cot.addWidget(self.nhan_ghi_chu)
        cot.addWidget(self.nhan_kq)
        cot.addWidget(self.ve, 1)

        self._hen = QTimer(self)
        self._hen.setSingleShot(True)
        self._hen.setInterval(120)
        self._hen.timeout.connect(self.cap_nhat)
        self._duong = None
        self.cap_nhat()

    # ---------- mô hình
    def showEvent(self, su_kien):
        super().showEvent(su_kien)
        self.dam_bao_nap()

    def dam_bao_nap(self):
        """Nạp mô hình đã chọn lần trước (hoặc mục mặc định) nếu chưa thử. Trả về mô hình hoặc None."""
        if not self._da_thu_nap:
            self._da_thu_nap = True
            duong_dan = self._cai_dat.value(self.KHOA_CAI_DAT, "") or (self._ds_mac_dinh[0][1] if self._ds_mac_dinh else "")
            if duong_dan and os.path.exists(duong_dan):
                self.nap(duong_dan)
            else:
                self.nhan_mo_hinh.setText(tr("Chưa nạp mô hình GP: chọn trong danh sách hoặc bấm <b>Mở…</b> (mo_hinh_gp.pkl)."))
        return self.M

    def _dat_muc(self, duong_dan):
        """Chọn mục của đường dẫn trong danh sách (thêm mục mới nếu là file người dùng tự mở)."""
        i = self.chon.findData(duong_dan)
        if i < 0:
            self.chon.addItem(_ten_ngan(duong_dan), duong_dan)
            i = self.chon.count() - 1
            self.chon.setItemData(i, duong_dan, Qt.ToolTipRole)
        self.chon.setCurrentIndex(i)

    def _chon_mo_hinh(self, i):
        duong_dan = self.chon.itemData(i)
        if duong_dan and duong_dan != self.duong_dan:
            self.nap(duong_dan)

    def nap(self, duong_dan, dong_bo=False):
        """Nạp mô hình ở luồng phụ (dong_bo=True: nạp ngay, chờ xong — dùng khi chạy thử)."""
        self._da_thu_nap = True
        self._dat_muc(duong_dan)
        if dong_bo:
            try:
                M, canh_bao = doc_mo_hinh(duong_dan)
                self._nap_xong(duong_dan, M, canh_bao, None)
            except Exception as e:
                self._nap_xong(duong_dan, None, None, e)
            return self.M is not None
        if self._luong is not None:                     # đang nạp file khác: nạp file này khi xong
            self._cho = duong_dan
            return True
        self.nhan_mo_hinh.setText(tr("Đang nạp %s… (lần đầu mở ổ WSL có thể mất vài chục giây)") % _ten_ngan(duong_dan))
        self._luong = NapNen(doc_mo_hinh, duong_dan, self)
        self._luong.xong.connect(self._nap_xong)
        self._luong.start()
        return True

    def dang_nap(self):
        return self._luong is not None

    def cho_nap_xong(self):
        """Chờ luồng nạp (gọi trước khi đóng app)."""
        if self._luong is not None:
            self._luong.wait()

    def _nap_xong(self, duong_dan, M, canh_bao, loi):
        if self._luong is not None:
            self._luong.wait()
            self._luong.deleteLater()
            self._luong = None
        if loi is not None:
            self.M, self.duong_dan = None, None
            self.nhan_mo_hinh.setText(tr("<b>Không nạp được mô hình:</b> %s") % chu_loi(loi))
        else:
            self.M, self.duong_dan = M, duong_dan
            self._cai_dat.setValue(self.KHOA_CAI_DAT, duong_dan)
            n = self.M.gkt.X_train_.shape[0]
            chu = (tr("%d thiết kế, %d điểm huấn luyện · nhân σ: KT ×%.2f, KQ ×%.2f, η ×%.2f")
                   % (so_thiet_ke(self.M), n, self.M.c_kt, self.M.c_kq, self.M.c_eta))
            self.nhan_mo_hinh.setToolTip(duong_dan)                                   # đường dẫn đầy đủ khi rê chuột
            if canh_bao:
                chu += tr("<br><b>Cảnh báo:</b> ") + "; ".join(canh_bao)
            self.nhan_mo_hinh.setText(chu)
        self.cap_nhat()
        self.da_nap.emit()
        if self._cho is not None:
            cho, self._cho = self._cho, None
            if cho != self.duong_dan:
                self.nap(cho)

    def mo(self):
        mac_dinh = self._ds_mac_dinh[0][1] if self._ds_mac_dinh else ""
        thu_muc = os.path.dirname(self.duong_dan or mac_dinh)
        duong_dan, _ = QFileDialog.getOpenFileName(self, tr("Mở mô hình GP"), thu_muc, tr("Mô hình GP (*.pkl);;Tất cả (*)"))
        if duong_dan:
            self.nap(os.path.normpath(duong_dan))

    # ---------- tham số
    def tham_so(self):
        return {k: self.o[k].value() for k, _, _ in BIEN}

    def dat(self, **gia_tri):
        for k, v in gia_tri.items():
            self.o[k].setValue(v)

    def b4_chuan(self):
        self.dat(alpha=1.0, skew=1.0, tfac=1.0)

    def nhan_ket_qua_do(self, tong_hop):
        """App gọi sau mỗi lần đo thông số xong."""
        self._th_do = tong_hop
        self.nut_do.setEnabled(True)
        self.nut_do.setToolTip("P/D = %.3f, Ae/A0 = %.3f (Z = %s)" % (tong_hop["PD_07"], tong_hop["AeA0"], tong_hop["Z"]))

    def lay_tu_ket_qua_do(self):
        if self._th_do is None:
            return
        gt, ghi_chu = tu_ket_qua_do(self._th_do)
        self.dat(**gt)
        self.nhan_ghi_chu.setText("<br>".join(ghi_chu))

    def _hen_cap_nhat(self, *_):
        self._hen.start()

    # ---------- tính và vẽ
    def cap_nhat(self):
        ts = self.tham_so()
        ngoai = ngoai_khoang(ts)
        ten_ngoai = {k for k, *_ in ngoai}
        for k, o in self.o.items():
            o.setStyleSheet(MAU_NGOAI_KHOANG if k in ten_ngoai else "")
        if self.M is None:
            self.nhan_kq.setText("")
            self._duong = None
            self._ve_do_thi(ts)
            self.doi_tham_so.emit(ts)
            return
        r = duong_cong(self.M, ts, [ts["J"]])
        g = {k: float(v[0]) for k, v in r.items()}
        co_luc = g["KT"] > 0 and g["KQ"] > 0                                         # η chỉ có nghĩa khi còn lực đẩy
        eta_hq = ts["J"]*g["KT_hq"]/(2*math.pi*g["KQ_hq"]) if g["KT_hq"] > 0 and g["KQ_hq"] > 0 else float("nan")
        lech = lambda a, b: "%+.1f %%" % (100*(a - b)/b) if b and math.isfinite(b) else "—"
        so = lambda v: "%.4f" % v if math.isfinite(v) else "—"
        bang = [tr("<table cellspacing='0' cellpadding='2'><tr><td></td><td align='right'><b>GP</b></td><td></td>"
                "<td align='right'>B-series</td><td align='right'>chênh</td></tr>")]
        hang = [("KT", g["KT"], g["sKT"], g["KT_hq"]), ("10KQ", 10*g["KQ"], 10*g["sKQ"], 10*g["KQ_hq"])]
        if co_luc:
            hang.append(("η", g["eta"], g["seta"], eta_hq))
        for ten, m, s, hq in hang:
            bang.append("<tr><td><b>%s</b></td><td align='right'><b>%.4f</b></td><td>± %.4f</td>"
                        "<td align='right'>%s</td><td align='right'>%s</td></tr>" % (ten, m, 2*s, so(hq), lech(m, hq)))
        bang.append("</table>")
        dong = [tr("<b>Tại J = %.3f</b> · dải ±2σ ≈ 95 %%") % ts["J"], "".join(bang)]
        if ngoai:
            dong.append(tr("<b>NGOẠI SUY</b> — ngoài khoảng đã học: ") + ", ".join(
                tr("%s = %g (học %g–%g)") % (TEN_BIEN[k], v, lo, hi) for k, v, lo, hi in ngoai)
                + tr(". Kết quả kém tin cậy, dải ±2σ có thể quá hẹp."))
        if not co_luc:
            dong.append(tr("KT hoặc KQ ≤ 0: chân vịt không còn tạo lực đẩy ở J này, η không có nghĩa."))
        self.nhan_kq.setText("<br>".join(dong))
        self._ve_do_thi(ts)
        self.doi_tham_so.emit(ts)

    def _ve_do_thi(self, ts):
        toi = self.palette().window().color().lightness() < 128
        m = MAU["toi" if toi else "sang"]
        self.hinh.clear()
        self.hinh.set_facecolor(m["nen"])
        ax = self.hinh.add_subplot(111)
        ax.set_facecolor(m["nen"])
        for vien in ("top", "right"):
            ax.spines[vien].set_visible(False)
        for vien in ("left", "bottom"):
            ax.spines[vien].set_color(m["luoi"])
        ax.tick_params(colors=m["chu_phu"], labelsize=8, length=0)
        ax.grid(True, color=m["luoi"], linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("J", color=m["chu_phu"], fontsize=9)
        self._ax = ax
        if self.M is None:
            ax.text(0.5, 0.5, tr("chưa có mô hình"), transform=ax.transAxes, ha="center", va="center", color=m["chu_phu"])
            ax.set_xticks([]); ax.set_yticks([])
            self.ve.draw_idle()
            return
        lo, hi = BIEN[-1][1], BIEN[-1][2]
        j0, j1 = min(lo, ts["J"]), max(hi, ts["J"])
        Js = np.linspace(j0, j1, 81)
        r = duong_cong(self.M, ts, Js)
        kt_hq, kq_hq = r["KT_hq"], r["KQ_hq"]
        co_luc = (r["KT"] > 0) & (r["KQ"] > 0)          # quá J lực đẩy bằng 0 thì η vô nghĩa (và vọt rất lớn): bỏ
        eta_hq = np.where((kt_hq > 0) & (kq_hq > 0), Js*kt_hq/(2*np.pi*np.maximum(kq_hq, 1e-9)), np.nan)
        loat = [("KT", r["KT"], r["sKT"], kt_hq), ("10KQ", 10*r["KQ"], 10*r["sKQ"], 10*kq_hq),
                ("η", np.where(co_luc, r["eta"], np.nan), np.where(co_luc, r["seta"], np.nan), eta_hq)]
        if j0 < lo:
            ax.axvspan(j0, lo, color=m["ngoai"], lw=0)
        if j1 > hi:
            ax.axvspan(hi, j1, color=m["ngoai"], lw=0)
        for (ten, y, s, yhq), mau in zip(loat, m["loat"]):
            ax.fill_between(Js, y - 2*s, y + 2*s, color=mau, alpha=0.18, lw=0)
            ax.plot(Js, yhq, color=mau, lw=1.0, ls=(0, (4, 3)), alpha=0.8)
            ax.plot(Js, y, color=mau, lw=2.0, label=ten, solid_capstyle="round")
            if np.isfinite(y[-1]) and y[-1] >= 0:                                    # nhãn trực tiếp ở mép phải
                ax.text(Js[-1] + 0.008*(j1 - j0), y[-1], ten, color=m["chu"], fontsize=8, va="center")
                # (đường cắt 0 trước mép phải thì không ghi nhãn: các nhãn dồn về cùng một chỗ; chú giải vẫn có)
        r0 = duong_cong(self.M, ts, [ts["J"]])
        eta0 = r0["eta"] if r0["KT"][0] > 0 and r0["KQ"][0] > 0 else [np.nan]
        for y, mau in zip((r0["KT"], 10*r0["KQ"], eta0), m["loat"]):                # điểm tại J đang chọn
            ax.plot([ts["J"]], y, "o", ms=8, color=mau, mec=m["nen"], mew=2, zorder=5)
        ax.axvline(ts["J"], color=m["chu_phu"], lw=0.8, zorder=1)
        ax.plot([], [], color=m["chu_phu"], lw=1.0, ls=(0, (4, 3)), label=tr("B-series (hồi quy)"))
        ax.fill_between([], [], [], color=m["chu_phu"], alpha=0.25, lw=0, label="±2σ")
        ax.set_xlim(j0, j1 + 0.09*(j1 - j0))
        dinh = np.concatenate([y + 2*s for _, y, s, _ in loat])
        dinh = dinh[np.isfinite(dinh)]
        ax.set_ylim(0, max(0.1, float(dinh.max())*1.08 if dinh.size else 0.1))
        ax.legend(loc="upper center", ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.13),
                  handlelength=1.6, columnspacing=1.0, labelcolor=m["chu"])
        # lớp rê chuột: đường dọc + giá trị tại J gần nhất
        self._duong = (Js, loat)
        self._con_tro = ax.axvline(Js[0], color=m["chu_phu"], lw=0.8, ls=":", visible=False)
        self._chu_tro = ax.text(0.02, 0.03, "", transform=ax.transAxes, fontsize=8, color=m["chu"], va="bottom",
                                bbox=dict(boxstyle="round,pad=0.3", fc=m["nen"], ec=m["luoi"]), visible=False)
        self.ve.draw_idle()

    def _re_chuot(self, su_kien):
        if self._duong is None or su_kien.inaxes is not self._ax or su_kien.xdata is None:
            return
        Js, loat = self._duong
        i = int(np.abs(Js - su_kien.xdata).argmin())
        self._con_tro.set_xdata([Js[i], Js[i]])
        self._chu_tro.set_text("J = %.3f\n" % Js[i] + "\n".join(
            ("%-5s %.4f ± %.4f" % (ten, y[i], 2*s[i])) if np.isfinite(y[i]) else "%-5s —" % ten for ten, y, s, _ in loat))
        self._con_tro.set_visible(True)
        self._chu_tro.set_visible(True)
        self.ve.draw_idle()

    def _roi_chuot(self, _):
        if self._duong is not None:
            self._con_tro.set_visible(False)
            self._chu_tro.set_visible(False)
            self.ve.draw_idle()


if __name__ == "__main__":                              # chạy thử riêng:  python du_doan_gp_v1.py mo_hinh_gp.pkl
    import sys
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    k = KhungDuDoan(sys.argv[1] if len(sys.argv) > 1 else None)
    k.setWindowTitle("Dự đoán KT, KQ, η (GP)")
    k.resize(520, 760)
    k.show()
    sys.exit(app.exec())
