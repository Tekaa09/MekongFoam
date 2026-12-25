# -*- coding: utf-8 -*-
"""
ban_do_cpn_v1.py — DÙNG MÔ HÌNH BẢN ĐỒ Cpn (do gp_bando_v2.py huấn luyện) TRONG APP: dự đoán bản đồ áp suất trên hai mặt cánh
và suy ra vùng khởi phát xâm thực (bọt khí), cho một thiết kế B4 bất kỳ trong khoảng đã học.

Mô hình (ket_qua_bando/mo_hinh_bando.pkl) là một dict thuần:
    tb (bảng trung bình), V (k hình mẫu PCA), gps (k GP, một GP cho mỗi hệ số), hinh = (2 mặt, nr, nx),
    r_mep, x_mep (mép ô theo r/R và x/c), bien (khoảng chuẩn hoá), dt_tb (phần diện tích từng ô, mỗi mặt cộng = 1),
    sigma (các ngưỡng σn dùng khi kiểm định), c_sd (hệ số nhân σ để dải ±2σ ≈ 95 %).
    Bảng Cpn = tb + Σ hệ số_i × V_i, mỗi hệ số_i = GP_i(P/D, Ae/A0, alpha, skew, tfac, J).
    Mặt 0 = mặt hút (lưng), mặt 1 = mặt đẩy; x/c = 0 ở mép dẫn. Cpn = (p − p0) / (½ ρ n² D²).
Xâm thực: nơi −Cpn > σn,  σn = (p_atm + ρ g h − p_v) / (½ ρ n² D²)  (h = độ ngập tâm trục).
Các hàm du_doan_bang, dt_vuot giống hệt gp_bando_v2.py (đã kiểm tra khớp với bản gốc).

Dùng:
    from ban_do_cpn_v1 import doc_mo_hinh_bando, bang_cho_app, chi_so_xam_thuc
    M, canh_bao = doc_mo_hinh_bando(r"...\\mo_hinh_bando.pkl")
    bd = bang_cho_app(M, [0.8, 0.6, 1.0, 1.0, 1.0, 0.3])     # {"rR", "xc", "hut", "day", "sd_hut", "sd_day"} -> ap_ban_do()
    cs = chi_so_xam_thuc(M, X, sigma=1.7)                    # % diện tích vượt σn, Cpn nhỏ nhất (cho nhiều thiết kế)
Trong app: KhungBanDoCpn (kết quả + bản đồ trải phẳng hai mặt), đặt vào một QDockWidget.
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import io
import os
import pickle
import warnings

import numpy as np

# ------------------------------------------------------------------ phần tính (không dính tới giao diện)
BIEN_MAC_DINH = [("pd", 0.55, 1.00), ("ear", 0.40, 0.90), ("alpha", 0.0, 1.0),
                 ("skew", 0.5, 1.8), ("tfac", 0.85, 1.30), ("J", 0.1, 0.5)]
THU_TU = [k for k, _, _ in BIEN_MAC_DINH]
KHOA_CAN = ("tb", "V", "gps", "hinh", "r_mep", "x_mep")
# hằng số cho σn và tiêu chuẩn Keller (giống gp_v8.py): nước ngọt ~25 °C
P_ATM, RHO, G, P_V = 101325.0, 1000.0, 9.81, 3170.0


class _NapBanDo(pickle.Unpickler):
    """Chỉ cho dựng lớp của numpy / scikit-learn / scipy (pickle là mã chạy được)."""
    def find_class(self, module, name):
        if module.split(".")[0] in ("numpy", "sklearn", "scipy") or (module, name) == ("copyreg", "_reconstructor"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(tr("file chứa %s.%s — không phải mô hình bản đồ của gp_bando_v2.py") % (module, name))


def doc_mo_hinh_bando(duong_dan):
    """-> (dict mô hình, list câu cảnh báo). Lỗi -> ValueError có lời giải thích."""
    try:
        import sklearn  # noqa: F401
    except ImportError:
        raise ValueError(tr("chưa cài scikit-learn: chạy  .venv\\Scripts\\python.exe -m pip install scikit-learn==1.9.1"))
    with open(duong_dan, "rb") as f:
        du_lieu = f.read()          # đọc một lần: pickle đọc từng mẩu nhỏ, qua \\wsl.localhost chậm hơn hàng chục lần
    with warnings.catch_warnings(record=True) as ds_canh_bao:
        warnings.simplefilter("always")
        try:
            M = _NapBanDo(io.BytesIO(du_lieu)).load()
        except (pickle.UnpicklingError, AttributeError, ModuleNotFoundError, EOFError) as e:
            raise ValueError(tr("không đọc được mô hình: %s") % e)
    if not isinstance(M, dict) or any(k not in M for k in KHOA_CAN):
        raise ValueError(tr("file không phải mô hình bản đồ Cpn của gp_bando_v2.py (thiếu %s)")
                         % [k for k in KHOA_CAN if not isinstance(M, dict) or k not in M])
    if M["gps"][0].n_features_in_ != 6:
        raise ValueError(tr("mô hình có %d biến đầu vào, app cần 6") % M["gps"][0].n_features_in_)
    hinh = tuple(int(v) for v in M["hinh"])
    if len(hinh) != 3 or hinh[0] != 2 or int(np.prod(hinh)) != M["tb"].size:
        raise ValueError(tr("bảng của mô hình có hình %s, app cần (2 mặt, nr, nx)") % (hinh,))
    if [b[0] for b in M.get("bien", BIEN_MAC_DINH)] != THU_TU:
        raise ValueError(tr("thứ tự biến của mô hình khác (pd, ear, alpha, skew, tfac, J)"))
    if "dt_tb" not in M:                       # không có diện tích ô: coi mọi ô bằng nhau
        M["dt_tb"] = np.full(hinh, 1.0/(hinh[1]*hinh[2]))
    canh_bao = sorted({str(w.message).split("\n")[0] for w in ds_canh_bao if "version" in str(w.message).lower()})
    return M, canh_bao


def chuan_hoa(M, X):
    X = np.atleast_2d(np.asarray(X, float))
    return np.column_stack([(X[:, i] - lo)/(hi - lo) for i, (_, lo, hi) in enumerate(M.get("bien", BIEN_MAC_DINH))])


def du_doan_bang(M, X, kem_sd=False):
    """X: (n, 6) theo thứ tự pd, ear, alpha, skew, tfac, J (giá trị thật). Trả bảng (n, 2, nr, nx) [+ độ lệch chuẩn đã nhân c_sd].
    Không cần σ thì không tính (nhanh hơn nhiều khi dự đoán hàng nghìn ứng viên)."""
    Xn = chuan_hoa(M, X)
    hinh = (-1,) + tuple(int(v) for v in M["hinh"])
    if not kem_sd:
        mu = np.column_stack([g.predict(Xn) for g in M["gps"]])
        return (M["tb"] + mu @ M["V"]).reshape(hinh)
    mu, sd = zip(*[g.predict(Xn, return_std=True) for g in M["gps"]])
    mu, sd = np.column_stack(mu), np.column_stack(sd)
    Y = M["tb"] + mu @ M["V"]
    S = np.sqrt((sd**2) @ (M["V"]**2))*M.get("c_sd", 1.0)
    return Y.reshape(hinh), S.reshape(hinh)


def tam_o(M):
    """toạ độ tâm ô: (r/R, x/c)."""
    r, x = np.asarray(M["r_mep"], float), np.asarray(M["x_mep"], float)
    return 0.5*(r[1:] + r[:-1]), 0.5*(x[1:] + x[:-1])


def bang_cho_app(M, x):
    """Một thiết kế x = (pd, ear, alpha, skew, tfac, J) -> dict dùng thẳng cho ap_ban_do() của ban_do_nhiet_v2."""
    B, S = du_doan_bang(M, np.atleast_2d(x), kem_sd=True)
    rR, xc = tam_o(M)
    return {"rR": rR, "xc": xc, "hut": B[0, 0], "day": B[0, 1], "sd_hut": S[0, 0], "sd_day": S[0, 1]}


def dt_vuot(B, dt, s, mat=0):
    """% diện tích của một mặt (0 = hút, 1 = đẩy) có −Cpn > s. B: (n, 2, nr, nx); dt: (2, nr, nx) phần diện tích ô."""
    return ((B[:, mat] < -s)*dt[mat]).sum((1, 2))*100.0


def chi_so_xam_thuc(M, X, sigma, B=None):
    """Cho nhiều thiết kế: % diện tích mặt hút / mặt đẩy có −Cpn > σn và Cpn nhỏ nhất mỗi mặt (diện tích ô lấy trung bình bộ dữ liệu)."""
    B = du_doan_bang(M, X) if B is None else B
    dt = M["dt_tb"]
    return {"dt_hut": dt_vuot(B, dt, sigma, 0), "dt_day": dt_vuot(B, dt, sigma, 1),
            "min_hut": B[:, 0].min((1, 2)), "min_day": B[:, 1].min((1, 2))}


def so_xam_thuc(n_vs, D, h, rho=RHO, p_v=P_V):
    """σn = (p_atm + ρgh − p_v) / (½ρn²D²); n theo vòng/giây, D và h theo m."""
    return (P_ATM + rho*G*h - p_v)/(0.5*rho*n_vs**2*D**2)


def ngoai_khoang(M, x):
    return [(k, float(v), lo, hi) for (k, lo, hi), v in zip(M.get("bien", BIEN_MAC_DINH), x) if not lo - 1e-9 <= v <= hi + 1e-9]


# ------------------------------------------------------------------ khung giao diện
from PySide6.QtCore import QSettings, Qt, QTimer, Signal                           # noqa: E402
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QPushButton,  # noqa: E402
                               QSizePolicy, QVBoxLayout, QWidget)

from du_doan_gp_v1 import NapNen, chu_loi                                          # noqa: E402

TEN_BIEN = {"pd": "P/D", "ear": "Ae/A0", "alpha": tr("giảm bước gốc"), "skew": tr("hệ số xiên"), "tfac": tr("hệ số dày"), "J": "J"}
# thang phân kỳ xanh <-> đỏ, giữa là xám (Cpn âm = hút = xanh, như hình của gp_bando_v2). Tối: chọn riêng, giữa xám tối.
MAU_PK = {"sang": ["#184f95", "#3987e5", "#9ec5f4", "#efefef", "#f8aaa3", "#e34948", "#921d21"],
          "toi": ["#9dc8f7", "#519ced", "#1b64be", "#383838", "#bc2f32", "#ef7e76", "#f8aaa3"]}
MAU_KHUNG = {"sang": dict(nen="#ffffff", chu="#191919", chu_phu="#666666", luoi="#e6e6e6", vien="#191919"),
             "toi": dict(nen="#191919", chu="#efefef", chu_phu="#9c9c9c", luoi="#333333", vien="#efefef")}


def gioi_han_mau(sigma):
    """thang màu cố định ±L (giữa = 0): phía âm dồn màu quanh ngưỡng −σn, như gp_bando_v2 (L = 1,6 σn, ít nhất 2)."""
    return max(1.6*sigma, 2.0)


class KhungBanDoCpn(QWidget):
    """Kết quả xâm thực + bản đồ Cpn trải phẳng (mặt hút | mặt đẩy) cho bộ tham số của bảng Dự đoán GP."""
    da_cap_nhat = Signal()          # sau mỗi lần tính lại (app dùng để tô lại bản đồ 3D nếu đang hiện)
    yeu_cau_3d = Signal()           # người dùng bấm "Tô lên mô hình 3D"
    da_nap = Signal()               # nạp mô hình xong (được hay lỗi)
    KHOA_CAI_DAT = "mo_hinh_bando"

    def __init__(self, duong_dan_mac_dinh=None, parent=None):
        super().__init__(parent)
        self.M, self.duong_dan, self._da_thu_nap = None, None, False
        self._luong, self._cho = None, None
        self._cai_dat = QSettings("MekongFoam", "PropApp")
        self._mac_dinh = duong_dan_mac_dinh
        self._ts = {"pd": 0.80, "ear": 0.60, "alpha": 1.0, "skew": 1.0, "tfac": 1.0, "J": 0.30}
        self.sigma, self._nguon_sigma = 1.7, tr("nhập tay")
        self.bd = None              # bản đồ của bộ tham số hiện tại (dict cho ap_ban_do) hoặc None

        self.nhan_mo_hinh = QLabel(tr("Chưa nạp mô hình bản đồ."))
        self.nhan_mo_hinh.setWordWrap(True)
        self.nhan_mo_hinh.setTextInteractionFlags(Qt.TextSelectableByMouse)
        nut_mo = QPushButton(tr("Mở…"))
        nut_mo.setToolTip(tr("Mở một file mo_hinh_bando.pkl khác (do gp_bando_v2.py lưu)"))
        nut_mo.clicked.connect(self.mo)
        hang_mo = QHBoxLayout()
        hang_mo.addWidget(self.nhan_mo_hinh, 1)
        hang_mo.addWidget(nut_mo)

        self.nhan_ts = QLabel("")
        self.nhan_ts.setWordWrap(True)
        self.nhan_kq = QLabel("")
        self.nhan_kq.setWordWrap(True)
        self.nhan_kq.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.nut_3d = QPushButton(tr("Tô bản đồ Cpn lên mô hình 3D"))
        self.nut_3d.setToolTip(tr("Tra bản đồ theo địa chỉ (r/R, x/c, mặt) của từng đỉnh trên cánh đang hiện.\n"
                               "Viền đen = ranh giới −Cpn = σn. Đổi tham số thì bản đồ 3D tự tô lại."))
        self.nut_3d.clicked.connect(self.yeu_cau_3d)
        self.nut_3d.setEnabled(False)

        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg              # nạp muộn: chỉ khi có khung
        from matplotlib.figure import Figure
        self.hinh = Figure(figsize=(4.4, 3.4), layout="constrained")
        self.ve = FigureCanvasQTAgg(self.hinh)
        self.ve.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.ve.setMinimumHeight(280)
        self.ve.mpl_connect("motion_notify_event", self._re_chuot)
        self.ve.mpl_connect("axes_leave_event", self._roi_chuot)

        cot = QVBoxLayout(self)
        cot.addLayout(hang_mo)
        cot.addWidget(self.nhan_ts)
        cot.addWidget(self.nhan_kq)
        cot.addWidget(self.nut_3d)
        cot.addWidget(self.ve, 1)

        self._hen = QTimer(self)
        self._hen.setSingleShot(True)
        self._hen.setInterval(120)
        self._hen.timeout.connect(self.cap_nhat)
        self._truc, self._chu_tro = {}, None
        self.cap_nhat()

    # ---------- mô hình
    def showEvent(self, su_kien):
        super().showEvent(su_kien)
        self.dam_bao_nap()

    def dam_bao_nap(self):
        """Nạp mô hình (lần trước dùng hoặc mặc định) nếu chưa thử. Trả về mô hình hoặc None."""
        if not self._da_thu_nap:
            self._da_thu_nap = True
            duong_dan = self._cai_dat.value(self.KHOA_CAI_DAT, "") or self._mac_dinh
            if duong_dan and os.path.exists(duong_dan):
                self.nap(duong_dan)
            else:
                self.nhan_mo_hinh.setText(tr("Chưa nạp mô hình bản đồ: bấm <b>Mở…</b> và chọn mo_hinh_bando.pkl."))
        return self.M

    @staticmethod
    def _ten(duong_dan):
        p = os.path.abspath(duong_dan)
        return "%s/…/%s" % (os.path.basename(os.path.dirname(os.path.dirname(p))), os.path.basename(p))

    def nap(self, duong_dan, dong_bo=False):
        """Nạp mô hình ở luồng phụ (dong_bo=True: nạp ngay, chờ xong — dùng khi chạy thử)."""
        self._da_thu_nap = True
        if dong_bo:
            try:
                M, canh_bao = doc_mo_hinh_bando(duong_dan)
                self._nap_xong(duong_dan, M, canh_bao, None)
            except Exception as e:
                self._nap_xong(duong_dan, None, None, e)
            return self.M is not None
        if self._luong is not None:
            self._cho = duong_dan
            return True
        self.nhan_mo_hinh.setText(tr("Đang nạp mô hình bản đồ %s…") % self._ten(duong_dan))
        self._luong = NapNen(doc_mo_hinh_bando, duong_dan, self)
        self._luong.xong.connect(self._nap_xong)
        self._luong.start()
        return True

    def dang_nap(self):
        return self._luong is not None

    def cho_nap_xong(self):
        if self._luong is not None:
            self._luong.wait()

    def _nap_xong(self, duong_dan, M, canh_bao, loi):
        if self._luong is not None:
            self._luong.wait()
            self._luong.deleteLater()
            self._luong = None
        if loi is not None:
            self.M, self.duong_dan = None, None
            self.nhan_mo_hinh.setText(tr("<b>Không nạp được mô hình bản đồ:</b> %s") % chu_loi(loi))
        else:
            self.M, self.duong_dan = M, duong_dan
            self._cai_dat.setValue(self.KHOA_CAI_DAT, duong_dan)
            h = self.M["hinh"]
            chu = (tr("<b>Mô hình bản đồ:</b> %s<br>%d điểm huấn luyện · %d thành phần PCA · bảng 2 mặt × %d × %d ô · nhân σ ×%.2f")
                   % (self._ten(duong_dan), self.M["gps"][0].X_train_.shape[0], len(self.M["gps"]), h[1], h[2],
                      self.M.get("c_sd", 1.0)))
            if canh_bao:
                chu += tr("<br><b>Cảnh báo:</b> ") + "; ".join(canh_bao)
            self.nhan_mo_hinh.setText(chu)
            self.nhan_mo_hinh.setToolTip(duong_dan)
        self.cap_nhat()
        self.da_nap.emit()
        if self._cho is not None:
            cho, self._cho = self._cho, None
            if cho != self.duong_dan:
                self.nap(cho)

    def mo(self):
        thu_muc = os.path.dirname(self.duong_dan or self._mac_dinh or "")
        duong_dan, _ = QFileDialog.getOpenFileName(self, tr("Mở mô hình bản đồ Cpn"), thu_muc, tr("Mô hình bản đồ (*.pkl);;Tất cả (*)"))
        if duong_dan:
            self.nap(os.path.normpath(duong_dan))

    # ---------- đầu vào từ app
    def dat_tham_so(self, ts):
        """Nhận bộ tham số từ bảng Dự đoán GP (tín hiệu doi_tham_so)."""
        self._ts = {k: float(ts[k]) for k in THU_TU}
        self._hen.start()

    def dat_sigma(self, sigma, nguon=tr("nhập tay")):
        if sigma != self.sigma or nguon != self._nguon_sigma:
            self.sigma, self._nguon_sigma = float(sigma), nguon
            self._hen.start()

    def x(self):
        return [self._ts[k] for k in THU_TU]

    # ---------- tính và vẽ
    def cap_nhat(self):
        ts = self._ts
        self.nhan_ts.setText(tr("Thiết kế (theo bảng Dự đoán GP): ") + " · ".join(
            "%s %s" % (TEN_BIEN[k], ("%.3f" if k in ("pd", "ear", "tfac", "J") else "%.2f") % ts[k]) for k in THU_TU))
        if self.M is None:
            self.bd = None
            self.nhan_kq.setText("")
            self.nut_3d.setEnabled(False)
            self._ve(None)
            self.da_cap_nhat.emit()
            return
        x = self.x()
        self.bd = bang_cho_app(self.M, x)
        s = self.sigma
        B = np.stack([self.bd["hut"], self.bd["day"]])[None]
        S = np.stack([self.bd["sd_hut"], self.bd["sd_day"]])[None]
        dt = self.M["dt_tb"]
        dong = [tr("<b>Tại J = %.3f</b> · σn = %.3f (%s) · dải ±2σ ≈ 95 %%") % (ts["J"], s, self._nguon_sigma)]
        bang = [tr("<table cellspacing='0' cellpadding='2'><tr><td></td><td align='right'><b>dự đoán</b></td>"
                "<td align='right'>khoảng ±2σ</td></tr>")]
        for mat, ten in ((0, tr("mặt hút")), (1, tr("mặt đẩy"))):
            v = dt_vuot(B, dt, s, mat)[0]
            lo, hi = dt_vuot(B + 2*S, dt, s, mat)[0], dt_vuot(B - 2*S, dt, s, mat)[0]
            bang.append(tr("<tr><td>%% diện tích %s có −Cpn &gt; σn</td><td align='right'><b>%.1f %%</b></td>"
                        "<td align='right'>%.1f – %.1f %%</td></tr>") % (ten, v, lo, hi))
        for mat, ten in ((0, tr("mặt hút")), (1, tr("mặt đẩy"))):
            i = np.unravel_index(np.argmin(B[0, mat]), B[0, mat].shape)
            bang.append(tr("<tr><td>−Cpn lớn nhất, %s</td><td align='right'><b>%.2f</b></td><td align='right'>± %.2f</td></tr>")
                        % (ten, -B[0, mat][i], 2*S[0, mat][i]))
        bang.append("</table>")
        dong.append("".join(bang))
        ngoai = ngoai_khoang(self.M, x)
        if ngoai:
            dong.append(tr("<b>NGOẠI SUY</b> — ngoài khoảng đã học: ") + ", ".join(
                tr("%s = %g (học %g–%g)") % (TEN_BIEN[k], v, lo, hi) for k, v, lo, hi in ngoai) + tr(". Bản đồ kém tin cậy."))
        dong.append(tr("Vùng −Cpn &gt; σn: áp suất xuống dưới áp suất hơi, bọt khí bắt đầu hình thành. "
                    "Diện tích ô lấy trung bình bộ dữ liệu, như gp_bando_v2."))
        self.nhan_kq.setText("<br>".join(dong))
        self.nut_3d.setEnabled(True)
        self._ve(self.bd)
        self.da_cap_nhat.emit()

    def _ve(self, bd):
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        toi = self.palette().window().color().lightness() < 128
        m = MAU_KHUNG["toi" if toi else "sang"]
        self.hinh.clear()
        self.hinh.set_facecolor(m["nen"])
        self._truc, self._chu_tro = {}, None
        if bd is None:
            ax = self.hinh.add_subplot(111)
            ax.set_facecolor(m["nen"])
            ax.axis("off")
            ax.text(0.5, 0.5, tr("chưa có mô hình bản đồ"), transform=ax.transAxes, ha="center", va="center", color=m["chu_phu"])
            self.ve.draw_idle()
            return
        cmap = LinearSegmentedColormap.from_list("pk", MAU_PK["toi" if toi else "sang"])
        L = gioi_han_mau(self.sigma)
        chuan = Normalize(-L, L)
        r_mep, x_mep = self.M["r_mep"], self.M["x_mep"]
        rc, xc = bd["rR"], bd["xc"]
        ds_ax = self.hinh.subplots(1, 2, sharey=True)
        for ax, (khoa, ten) in zip(ds_ax, (("hut", tr("Mặt hút")), ("day", tr("Mặt đẩy")))):
            ax.set_facecolor(m["nen"])
            h = ax.pcolormesh(x_mep, r_mep, bd[khoa], cmap=cmap, norm=chuan, shading="flat", rasterized=True)
            if (bd[khoa] < -self.sigma).any() and (bd[khoa] > -self.sigma).any():
                ax.contour(xc, rc, bd[khoa], levels=[-self.sigma], colors=m["vien"], linewidths=1.4, linestyles="solid")
            ax.set_title(ten, fontsize=9, color=m["chu"], loc="left")
            ax.tick_params(colors=m["chu_phu"], labelsize=7.5, length=0)
            for vien in ax.spines.values():
                vien.set_visible(False)
            self._truc[ax] = khoa
        ds_ax[0].set_ylabel("r/R", color=m["chu_phu"], fontsize=8)
        self.hinh.supxlabel(tr("x/c (0 = mép dẫn)"), color=m["chu_phu"], fontsize=8)   # một nhãn chung: dock hẹp thì hai nhãn đè nhau
        cb = self.hinh.colorbar(h, ax=list(ds_ax), shrink=0.9, pad=0.02, extend="both")
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=m["chu_phu"], labelsize=7.5, length=0)
        cb.set_label(tr("Cpn  (viền: −Cpn = σn = %.2f)") % self.sigma, color=m["chu_phu"], fontsize=8)
        cb.ax.axhline(-self.sigma, color=m["vien"], lw=1.4)
        self._chu_tro = self.hinh.text(0.01, 0.005, "", fontsize=7.5, color=m["chu"], va="bottom",
                                       bbox=dict(boxstyle="round,pad=0.3", fc=m["nen"], ec=m["luoi"]), visible=False)
        self.ve.draw_idle()

    def _re_chuot(self, su_kien):
        khoa = self._truc.get(su_kien.inaxes)
        if khoa is None or self.bd is None or su_kien.xdata is None:
            return
        i = int(np.clip(np.searchsorted(self.M["r_mep"], su_kien.ydata) - 1, 0, len(self.bd["rR"]) - 1))
        j = int(np.clip(np.searchsorted(self.M["x_mep"], su_kien.xdata) - 1, 0, len(self.bd["xc"]) - 1))
        v, s = self.bd[khoa][i, j], self.bd["sd_" + khoa][i, j]
        self._chu_tro.set_text("%s · r/R %.2f · x/c %.2f · Cpn %.2f ± %.2f%s" % (
            tr("mặt hút") if khoa == "hut" else tr("mặt đẩy"), self.bd["rR"][i], self.bd["xc"][j], v, 2*s,
            tr(" · vượt σn") if v < -self.sigma else ""))
        self._chu_tro.set_visible(True)
        self.ve.draw_idle()

    def _roi_chuot(self, _):
        if self._chu_tro is not None:
            self._chu_tro.set_visible(False)
            self.ve.draw_idle()


if __name__ == "__main__":                              # chạy thử riêng:  python ban_do_cpn_v1.py mo_hinh_bando.pkl
    import sys
    app = QApplication(sys.argv)
    k = KhungBanDoCpn(sys.argv[1] if len(sys.argv) > 1 else None)
    k.setWindowTitle("Bản đồ Cpn và xâm thực")
    k.resize(560, 760)
    k.show()
    sys.exit(app.exec())
