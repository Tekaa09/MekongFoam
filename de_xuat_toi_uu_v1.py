# -*- coding: utf-8 -*-
"""
de_xuat_toi_uu_v1.py — ĐỀ XUẤT THIẾT KẾ B4 TỐI ƯU (hoặc thiết kế nên chạy CFD tiếp theo) bằng mô hình GP, ngay trong app.

Thuật toán là de_xuat() của gp_v8.py, chép nguyên (cùng hạt giống -> cùng đề xuất, đã kiểm tra với bản gốc):
  * sinh n ứng viên bằng lấy mẫu siêu khối Latin trong khoảng 5 biến hình học;
  * "toiuu"  : chấm điểm = cải thiện kỳ vọng của η ở J vận hành so với η tốt nhất của các thiết kế đã chạy CFD,
               nhân xác suất KT ≥ KT_min (lấy mẫu Monte Carlo theo σ của GP);
    "khampha": chấm điểm = độ bất định của KT, KQ (học chủ động: chọn chỗ mô hình biết ít nhất);
  * chọn lần lượt từng đề xuất; sau mỗi lần chọn, coi như thiết kế đó đã chạy ("kriging believer") để lần chọn sau
    dời sang vùng khác; mọi đề xuất cách nhau và cách thiết kế đã chạy ít nhất kc_min (có trọng số theo độ nhạy).
Ràng buộc:
  * Ae/A0 ≥ Ae/A0_min, đặt tay hoặc theo Keller: (Ae/A0)min = (1.3 + 0.3Z)·T / ((p_atm + ρgh − p_v)·D²) + K, T = KT_min·ρn²D⁴;
  * MỚI so với gp_v8: % diện tích mặt hút có −Cpn > σn ≤ giới hạn, dự đoán bằng mô hình bản đồ Cpn (gp_bando_v2)
    ở J vận hành. Ràng buộc này áp cho cả ứng viên lẫn mốc "η tốt nhất hiện có".
  * MỚI: tốc độ mòn trung bình do cát ≤ x lần TL-74, dự đoán bằng mô hình bản đồ mòn (hoc_ban_do_mon_v1). Mô hình này
    chỉ học ở J = 0,1 nên ràng buộc là so sánh TƯƠNG ĐỐI giữa các thiết kế; tỉ số không phụ thuộc nồng độ phù sa.
Bộ dữ liệu đã chạy (cần cho mốc η và khoảng cách) được DỰNG LẠI từ chính mô hình GP (X_train_, y_train_),
nên không cần file dulieu.csv.
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import csv
import math

import numpy as np

from du_doan_gp_v1 import BIEN, Z, MoHinh, chuan_hoa, hoi_quy
from ban_do_cpn_v1 import G, P_ATM, P_V, RHO, chi_so_xam_thuc, du_doan_bang
import mo_hinh_mon_v1 as MH

TEN_BIEN = {"pd": "P/D", "ear": "Ae/A0", "alpha": tr("giảm bước gốc"), "skew": tr("hệ số xiên"), "tfac": tr("hệ số dày"), "J": "J"}


# ------------------------------------------------------------------ phần tính (chép từ gp_v8.py)
def tao_gp(n_restarts=8, kernel=None, toi_uu=True):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    if kernel is None:
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=[0.5]*len(BIEN), length_scale_bounds=(0.03, 30.0), nu=2.5)
                  + WhiteKernel(1e-3, (1e-6, 0.3)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0,
                                    n_restarts_optimizer=n_restarts if toi_uu else 0,
                                    optimizer="fmin_l_bfgs_b" if toi_uu else None)


def do_dai(gp):
    """độ dài đặc trưng ℓ đã học (một số cho mỗi biến)."""
    return np.atleast_1d(gp.kernel_.k1.k2.length_scale)


def du_lieu_tu_mo_hinh(M):
    """Dựng lại bộ dữ liệu huấn luyện {pd, ear, alpha, skew, tfac, J, KT, KQ, KT_hq, KQ_hq, tk} từ mô hình GP."""
    Xn = np.asarray(M.gkt.X_train_, float)
    if not np.allclose(Xn, np.asarray(M.gkq.X_train_, float)):
        raise ValueError(tr("hai GP của mô hình không cùng bộ dữ liệu"))
    D = {k: lo + (hi - lo)*Xn[:, i] for i, (k, lo, hi) in enumerate(BIEN)}

    def phan_chenh(gp):
        y = np.asarray(gp.y_train_, float).ravel()
        return y*float(np.ravel(gp._y_train_std)[0]) + float(np.ravel(gp._y_train_mean)[0]) if gp.normalize_y else y
    D["KT_hq"], D["KQ_hq"] = hoi_quy(D["pd"], D["ear"], D["J"])
    D["KT"] = D["KT_hq"] + phan_chenh(M.gkt)
    D["KQ"] = D["KQ_hq"] + phan_chenh(M.gkq)
    _, nhom = np.unique(np.round(Xn[:, :5], 9), axis=0, return_inverse=True)
    D["tk"] = np.array(["tk%03d" % g for g in np.ravel(nhom)])
    return D


def lhs(n, d, rng):
    u = (rng.random((n, d)) + np.arange(n)[:, None])/n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def ung_vien(n, seed):
    u = lhs(n, 5, np.random.default_rng(seed))
    return {k: lo + (hi - lo)*u[:, i] for i, (k, lo, hi) in enumerate(BIEN[:5])}


def lap_lai_J(C, Js):
    """nhân bản mỗi thiết kế ứng viên cho từng J."""
    n = len(C["pd"])
    out = {k: np.repeat(np.asarray(C[k]), len(Js)) for k in C}
    out["J"] = np.tile(np.asarray(Js, float), n)
    return out


def them_gia(M, D, chon):
    """'kriging believer': thêm thiết kế vừa chọn như thể đã chạy (giá trị = dự đoán) rồi tính lại GP với tham số cố định."""
    Js = [0.1, 0.3, 0.5]
    C = lap_lai_J({k: np.array([chon[k]]) for k, _, _ in BIEN[:5]}, Js)
    r = M.du_doan(C)
    D2 = {k: np.concatenate([D[k], C[k]]) for k, _, _ in BIEN}
    D2["KT"] = np.concatenate([D["KT"], r["KT"]]); D2["KQ"] = np.concatenate([D["KQ"], r["KQ"]])
    D2["KT_hq"] = np.concatenate([D["KT_hq"], r["KT_hq"]]); D2["KQ_hq"] = np.concatenate([D["KQ_hq"], r["KQ_hq"]])
    D2["tk"] = np.concatenate([D["tk"], ["gia"]*len(Js)])
    X = chuan_hoa(D2)
    gkt = tao_gp(kernel=M.gkt.kernel_, toi_uu=False).fit(X, D2["KT"] - D2["KT_hq"])
    gkq = tao_gp(kernel=M.gkq.kernel_, toi_uu=False).fit(X, D2["KQ"] - D2["KQ_hq"])
    return MoHinh(gkt, gkq, M.c_kt, M.c_kq, M.c_eta), D2


def de_xuat(D, M, che_do, lo, j_op, kt_min, n_ung_vien, seed, kc_min=0.2, ear_min=0.0, loc=None, ghi=None, ten_loc=None):
    """de_xuat() của gp_v8.py. Thêm: loc(dict 5 biến) -> mảng bool (ràng buộc khác, vd xâm thực, mòn; ten_loc = tên của nó);
    ghi(chuỗi) thay print."""
    ghi = ghi or (lambda chu: None)
    C = ung_vien(n_ung_vien, seed); chon = []
    if ear_min > 0:                                   # ràng buộc bọt khí (Keller): chỉ giữ ứng viên đủ diện tích cánh
        giu = C["ear"] >= ear_min
        C = {k: v[giu] for k, v in C.items()}
        if not giu.all():
            ghi(tr("ràng buộc Ae/A0 ≥ %.3f: còn %d ứng viên") % (ear_min, len(C["ear"])))
    if loc is not None:
        giu = loc(C)
        C = {k: v[giu] for k, v in C.items()}
        ghi(tr("ràng buộc %s: còn %d ứng viên") % (ten_loc or tr("xâm thực"), len(C["ear"])))
    if len(C["pd"]) == 0:
        return chon
    sd_kt = np.std(D["KT"] - D["KT_hq"]); sd_kq = np.std(D["KQ"] - D["KQ_hq"])
    wt = np.maximum(1/do_dai(M.gkt)[:5], 1/do_dai(M.gkq)[:5]); wt = wt/wt.max()   # trọng số độ nhạy

    def chuan5(c):
        return np.column_stack([(np.asarray(c[k], float) - lo_)/(hi_ - lo_) for k, lo_, hi_ in BIEN[:5]])*wt
    da_co = np.unique(chuan5({k: D[k] for k, _, _ in BIEN[:5]}).round(6), axis=0)
    Mc, Dc = M, D
    rng = np.random.default_rng(seed + 1)
    ob = {k: np.array([D[k][D["tk"] == g][0] for g in np.unique(D["tk"])]) for k, _, _ in BIEN[:5]}
    ok_ob = (ob["ear"] >= ear_min) & (loc(ob) if loc is not None else True)
    ob["J"] = np.full(len(ob["pd"]), j_op)
    for b in range(lo):
        if che_do == "khampha":
            Js = [0.1, 0.3, 0.5]; CJ = lap_lai_J(C, Js); r = Mc.du_doan(CJ)
            w = (r["KT"] >= 0.08).astype(float)                 # chỉ tính điểm có lực đẩy đủ lớn
            sc = (r["sKT"]/sd_kt + r["sKQ"]/sd_kq)*w
            diem = sc.reshape(-1, len(Js)).sum(1)/np.maximum(w.reshape(-1, len(Js)).sum(1), 1)
        else:
            CJ = dict(C); CJ["J"] = np.full(len(C["pd"]), j_op); r = Mc.du_doan(CJ)
            ro = Mc.du_doan(ob)                                 # η tốt nhất hiện có ở J vận hành (thiết kế đã chạy, đủ lực đẩy)
            ok = (ro["KT"] >= kt_min) & ok_ob
            best = ro["eta"][ok].max() if ok.any() else 0.0
            S = 300
            kt_s = r["KT"][None, :] + r["sKT"][None, :]*rng.standard_normal((S, len(r["KT"])))
            kq_s = r["KQ"][None, :] + r["sKQ"][None, :]*rng.standard_normal((S, len(r["KQ"])))
            eta_s = j_op*kt_s/(2*np.pi*np.maximum(kq_s, 1e-9))
            diem = np.mean(np.maximum(eta_s - best, 0)*(kt_s >= kt_min), axis=0)   # cải thiện kỳ vọng × khả thi
        U = chuan5(C)
        xa = np.min(np.linalg.norm(U[:, None, :] - da_co[None, :, :], axis=2), axis=1) >= kc_min*0.75
        if chon:
            Uc = chuan5({k: np.array([c[k] for c in chon]) for k, _, _ in BIEN[:5]})
            xa &= np.min(np.linalg.norm(U[:, None, :] - Uc[None, :, :], axis=2), axis=1) >= kc_min
        if not xa.any():
            ghi(tr("hết ứng viên đủ xa nhau sau %d đề xuất (giảm khoảng cách tối thiểu nếu cần thêm)") % len(chon)); break
        diem = np.where(xa, diem, -np.inf)
        i = int(np.argmax(diem))
        c = {k: float(C[k][i]) for k, _, _ in BIEN[:5]}
        CJ1 = {k: np.array([c[k]]) for k in c}; CJ1["J"] = np.array([j_op]); r1 = M.du_doan(CJ1)
        c.update(diem=float(diem[i]), KT_op=float(r1["KT"][0]), sKT_op=float(r1["sKT"][0]),
                 eta_op=float(r1["eta"][0]), seta_op=float(r1["seta"][0]))
        chon.append(c)
        Mc, Dc = them_gia(Mc, Dc, c)
        for k in C:
            C[k] = np.delete(C[k], i)
    return chon


def keller(kt_min, n_vs, D, h, K, Zc=Z):
    """Ae/A0 tối thiểu theo Keller ở cỡ thật; T = KT_min·ρn²D⁴. Trả (Ae/A0 min, T [N])."""
    T = kt_min*RHO*n_vs**2*D**4
    return (1.3 + 0.3*Zc)*T/((P_ATM + RHO*G*h - P_V)*D**2) + K, T


def _X(C, J):
    return np.column_stack([np.asarray(C[k], float) for k, _, _ in BIEN[:5]] + [np.full(len(C["pd"]), float(J))])


def ti_so_mon(Mmon, C):
    """tốc độ mòn trung bình dự đoán / của thiết kế tham chiếu (TL-74) — cùng điều kiện nên hệ số phù sa triệt tiêu."""
    tc = Mmon.get("tham_chieu")
    goc = MH.chi_so_du_doan(Mmon, tc["x"])["tb"][0] if tc else 1.0
    return MH.chi_so_du_doan(Mmon, np.column_stack([np.asarray(C[k], float) for k in MH.THU_TU]))["tb"]/goc


def tim_de_xuat(Mgp, Mbd, che_do="toiuu", lo=6, j_op=0.3, kt_min=0.0, ear_min=0.0, sigma=None, dt_max=None,
                n_ung_vien=3000, seed=7, kc_min=0.2, Mmon=None, mon_max=None):
    """
    Chạy de_xuat() + tính thêm những gì app cần để hiện kết quả.
    Mbd + sigma + dt_max: ràng buộc % diện tích mặt hút có −Cpn > σn ≤ dt_max (bỏ qua nếu một trong ba là None).
    Mmon (+ mon_max): cột tốc độ mòn trung bình × thiết kế tham chiếu; có mon_max thì thêm ràng buộc ≤ mon_max.
    Trả dict: chon (list đề xuất, mỗi cái có thêm dt_hut, cpn_min nếu có Mbd; mon, mon_lo, mon_hi nếu có Mmon), ghi_chu,
              tot_nhat (η tốt nhất hiện có), ung_vien / da_chay (để vẽ: tham số + dự đoán ở J vận hành), cac_rang_buoc.
    """
    D = du_lieu_tu_mo_hinh(Mgp)
    ghi_chu = []
    co_bd = Mbd is not None and sigma is not None
    co_mon = Mmon is not None
    ds_loc, ten_loc = [], []
    if co_bd and dt_max is not None:
        ds_loc.append(lambda C: chi_so_xam_thuc(Mbd, _X(C, j_op), sigma)["dt_hut"] <= dt_max + 1e-12)
        ten_loc.append(tr("xâm thực"))
    if co_mon and mon_max is not None:
        ds_loc.append(lambda C: ti_so_mon(Mmon, C) <= mon_max + 1e-12)
        ten_loc.append(tr("mòn"))
    loc = (lambda C: np.logical_and.reduce([f(C) for f in ds_loc])) if ds_loc else None
    chon = de_xuat(D, Mgp, che_do, lo, j_op, kt_min, n_ung_vien, seed, kc_min, ear_min, loc, ghi_chu.append,
                   " + ".join(ten_loc) or None)
    if che_do == "toiuu":           # điểm 0 = không còn khả năng vượt η tốt nhất mà vẫn đủ KT: gp_v8 vẫn chọn, app bỏ đi
        bo = [c for c in chon if not c["diem"] > 0]
        if bo:
            chon = [c for c in chon if c["diem"] > 0]
            ghi_chu.append(tr("bỏ %d đề xuất có điểm 0 (không có khả năng vượt η tốt nhất mà vẫn đủ KT).") % len(bo))

    # ---- số liệu để vẽ và so sánh (mô hình gốc, ở J vận hành)
    C0 = ung_vien(n_ung_vien, seed)
    r0 = Mgp.du_doan(dict(C0, J=np.full(n_ung_vien, j_op)))
    ug = dict(C0, KT=r0["KT"], eta=np.where((r0["KT"] > 0) & (r0["KQ"] > 0), r0["eta"], np.nan))
    tk = np.unique(D["tk"])
    ob = {k: np.array([D[k][D["tk"] == g][0] for g in tk]) for k, _, _ in BIEN[:5]}
    ro = Mgp.du_doan(dict(ob, J=np.full(len(tk), j_op)))
    dc = dict(ob, KT=ro["KT"], sKT=ro["sKT"], eta=np.where((ro["KT"] > 0) & (ro["KQ"] > 0), ro["eta"], np.nan), seta=ro["seta"])
    if co_bd:
        cs = chi_so_xam_thuc(Mbd, _X(C0, j_op), sigma); ug["dt_hut"] = cs["dt_hut"]
        cs = chi_so_xam_thuc(Mbd, _X(ob, j_op), sigma); dc["dt_hut"] = cs["dt_hut"]; dc["cpn_min"] = cs["min_hut"]
        if chon:
            Cc = {k: np.array([c[k] for c in chon]) for k, _, _ in BIEN[:5]}
            B, S = du_doan_bang(Mbd, _X(Cc, j_op), kem_sd=True)
            cs = chi_so_xam_thuc(Mbd, None, sigma, B=B)
            cs_bi_quan = chi_so_xam_thuc(Mbd, None, sigma, B=B - 2*S)
            for i, c in enumerate(chon):
                c.update(dt_hut=float(cs["dt_hut"][i]), dt_hut_cao=float(cs_bi_quan["dt_hut"][i]), cpn_min=float(cs["min_hut"][i]))
    if co_mon:
        ug["mon"], dc["mon"] = ti_so_mon(Mmon, C0), ti_so_mon(Mmon, ob)
        if chon:
            Cc = np.array([[c[k] for k in MH.THU_TU] for c in chon])
            tc = Mmon.get("tham_chieu")
            goc = MH.chi_so_du_doan(Mmon, tc["x"])["tb"][0] if tc else 1.0
            cs = MH.chi_so_du_doan(Mmon, Cc, kem_khoang=True)
            for i, c in enumerate(chon):
                c.update(mon=float(cs["tb"][i]/goc), mon_lo=float(cs["tb_lo"][i]/goc), mon_hi=float(cs["tb_hi"][i]/goc))
        if (Mmon.get("dieu_kien") or {}).get("J") is not None and abs(j_op - Mmon["dieu_kien"]["J"]) > 0.03:
            ghi_chu.append(tr("cột mòn dùng bản đồ mòn học ở J = %g (J vận hành %.3f): chỉ so sánh tương đối giữa các thiết kế.")
                           % (Mmon["dieu_kien"]["J"], j_op))
    kha_thi_ug = (ug["KT"] >= kt_min) & (C0["ear"] >= ear_min)
    kha_thi_dc = (dc["KT"] >= kt_min) & (ob["ear"] >= ear_min)
    if co_bd and dt_max is not None:
        kha_thi_ug &= ug["dt_hut"] <= dt_max + 1e-12
        kha_thi_dc &= dc["dt_hut"] <= dt_max + 1e-12
    if co_mon and mon_max is not None:
        kha_thi_ug &= ug["mon"] <= mon_max + 1e-12
        kha_thi_dc &= dc["mon"] <= mon_max + 1e-12
    ug["kha_thi"], dc["kha_thi"] = kha_thi_ug, kha_thi_dc
    tot = None
    if kha_thi_dc.any():
        i = int(np.nanargmax(np.where(kha_thi_dc, dc["eta"], -np.inf)))
        tot = {k: float(dc[k][i]) for k in dc if k != "kha_thi"}
    return {"chon": chon, "ghi_chu": ghi_chu, "tot_nhat": tot, "ung_vien": ug, "da_chay": dc, "so_thiet_ke": len(tk),
            "con_lai": int(kha_thi_ug.sum())}


def luu_csv(duong_dan, kq, j_op, hubl=0.65):
    """Ghi đề xuất như de_xuat_<chế độ>.csv của gp_v8 (thêm cột xâm thực), kèm chuỗi tham số cho geom_ocp_v4 --b4."""
    with open(duong_dan, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ten", "pd", "ear", "alpha", "skew", "tfac", "diem", "J_op", "KT_op", "sKT_op", "eta_op", "seta_op",
                    "dt_xam_thuc_pct", "cpn_min_hut", "mon_tb_x_tham_chieu", "geom"])
        for i, c in enumerate(kq["chon"]):
            geom = "--b4 --ear %.3f --pd %.3f --alpha %.2f --skew %.2f --tfac %.3f --hubl %.2f" % (
                c["ear"], c["pd"], c["alpha"], c["skew"], c["tfac"], hubl)
            w.writerow(["de-xuat-%02d" % (i + 1)] + ["%.4f" % c[k] for k in ("pd", "ear", "alpha", "skew", "tfac")]
                       + ["%.4g" % c["diem"], "%.3f" % j_op] + ["%.5f" % c[k] for k in ("KT_op", "sKT_op", "eta_op", "seta_op")]
                       + [("%.2f" % c["dt_hut"]) if "dt_hut" in c else "", ("%.3f" % c["cpn_min"]) if "cpn_min" in c else "",
                          ("%.3f" % c["mon"]) if "mon" in c else "", geom])


# ------------------------------------------------------------------ khung giao diện
from PySide6.QtCore import Qt, Signal                                                # noqa: E402
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,  # noqa: E402
                               QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                               QPushButton, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

MAU = {"sang": dict(nen="#ffffff", chu="#191919", chu_phu="#666666", luoi="#e6e6e6", diem="#8a8a8a",
                    loat=("#257de0", "#f47230")),
       "toi": dict(nen="#191919", chu="#efefef", chu_phu="#9c9c9c", luoi="#333333", diem="#8a8a8a",
                   loat=("#338ced", "#e76624"))}
COT = ["#", "P/D", "Ae/A0", tr("giảm bước\ngốc"), tr("hệ số\nxiên"), tr("hệ số\ndày"), "KT ± 2σ", "η ± 2σ", tr("Δη so với\ntốt nhất"),
       tr("% mặt hút\n−Cpn > σn"), tr("−Cpn\nlớn nhất"), tr("mòn TB\n× TL-74"), tr("điểm")]
COT_MON, COT_DIEM = 11, 12


def _o(chu, can_phai=True):
    o = QTableWidgetItem(chu)
    o.setTextAlignment((Qt.AlignRight if can_phai else Qt.AlignLeft) | Qt.AlignVCenter)
    return o


class KhungToiUu(QWidget):
    """Ô chọn ràng buộc + nút tìm + bảng đề xuất + đồ thị η – xâm thực. Mô hình và điều kiện vận hành lấy từ app qua hàm gọi lại."""
    ap_dung = Signal(dict)              # tham số của đề xuất được chọn (kèm J = J vận hành)

    def __init__(self, lay_gp, lay_bd, dieu_kien, parent=None, lay_mon=None):
        """lay_gp() -> MoHinh | None; lay_bd() -> dict mô hình bản đồ | None (tự nạp nếu chưa);
        dieu_kien() -> dict(n_vs, D, h, sigma, nguon_sigma) — n_vs, D = None khi chưa biết;
        lay_mon() -> dict mô hình bản đồ mòn | None (tuỳ chọn: cột và ràng buộc mòn)."""
        super().__init__(parent)
        self._lay_gp, self._lay_bd, self._dieu_kien = lay_gp, lay_bd, dieu_kien
        self._lay_mon = lay_mon or (lambda: None)
        self.kq, self._j_op = None, None

        self.o_che_do = QComboBox()
        self.o_che_do.addItem(tr("Tối ưu η ở J vận hành"), "toiuu")
        self.o_che_do.addItem(tr("Khám phá: chỗ mô hình biết ít nhất (chọn ca CFD tiếp theo)"), "khampha")
        self.o_che_do.setToolTip(tr("Tối ưu: cải thiện kỳ vọng của η so với thiết kế tốt nhất đã chạy, nhân xác suất KT ≥ KT min.\n"
                                 "Khám phá: điểm = độ bất định của KT, KQ ở J = 0.1, 0.3, 0.5 (như gp_v8 --de_xuat khampha)."))
        self.o_J = self._so(0.05, 1.0, 0.30, 3, 0.05, tr("J vận hành; tự theo J ở bảng điều khiển, sửa tay được."))
        self.o_kt = self._so(0.0, 0.6, 0.15, 3, 0.01, tr("KT tối thiểu ở J vận hành (lực đẩy cần có)."))
        self.nhan_T = QLabel("")
        self.o_ear = self._so(0.0, 0.9, 0.40, 3, 0.01, tr("Ae/A0 tối thiểu đặt tay (khoảng đã học 0.40–0.90)."))
        self.o_keller = QCheckBox(tr("theo Keller, K"))
        self.o_keller.setToolTip(tr("(Ae/A0)min = (1.3 + 0.3Z)·T / ((p_atm + ρgh − p_v)·D²) + K, T = KT_min·ρn²D⁴\n"
                                 "Dùng n, D, độ ngập h ở bảng điều khiển. K ≈ 0.2 chân vịt đơn, 0–0.1 tàu hai chân vịt."))
        self.o_K = self._so(0.0, 0.5, 0.20, 2, 0.05, tr("Hằng số K của Keller."))
        self.nhan_keller = QLabel("")
        self.o_xt = QCheckBox("≤")
        self.o_xt.setChecked(True)
        self.o_xt.setToolTip(tr("Dùng mô hình bản đồ Cpn: bỏ ứng viên có quá nhiều diện tích mặt hút dưới áp suất hơi ở J vận hành."))
        self.o_dt = self._so(0.0, 100.0, 5.0, 1, 1.0, tr("% diện tích mặt hút được phép có −Cpn > σn."))
        self.o_dt.setSuffix(" %")
        self.nhan_sigma = QLabel("")
        self.o_mon = QCheckBox("≤")
        self.o_mon.setToolTip(tr("Dùng mô hình bản đồ mòn: bỏ ứng viên có tốc độ mòn trung bình do cát lớn hơn x lần TL-74.\n"
                                 "Mô hình mòn chỉ học ở J = 0,1: là so sánh TƯƠNG ĐỐI giữa các thiết kế."))
        self.o_mon_max = self._so(0.1, 5.0, 1.20, 2, 0.05, tr("Tốc độ mòn trung bình tối đa, tính theo lần TL-74 (cùng điều kiện phù sa)."))
        self.o_mon_max.setPrefix("× ")
        self.nhan_mon = QLabel(tr("lần TL-74 (bản đồ mòn ở J = 0,1)"))
        self.o_lo = QSpinBox(); self.o_lo.setRange(1, 20); self.o_lo.setValue(6)
        self.o_kc = self._so(0.0, 1.0, 0.20, 2, 0.05, tr("Khoảng cách tối thiểu giữa các đề xuất (không gian chuẩn hoá 5 biến, có trọng số độ nhạy)."))
        self.o_n = QSpinBox(); self.o_n.setRange(200, 20000); self.o_n.setSingleStep(500); self.o_n.setValue(3000)
        self.o_n.setToolTip(tr("Số ứng viên lấy mẫu siêu khối Latin."))
        self.o_seed = QSpinBox(); self.o_seed.setRange(0, 99999); self.o_seed.setValue(7)
        self.o_seed.setToolTip(tr("Hạt giống ngẫu nhiên (gp_v8 mặc định 7). Cùng hạt giống -> cùng đề xuất."))
        for o in (self.o_kt, self.o_K, self.o_ear):
            o.valueChanged.connect(self.cap_nhat_dieu_kien)
        self.o_keller.toggled.connect(self.cap_nhat_dieu_kien)

        def hang(*ds):
            h = QHBoxLayout(); h.setContentsMargins(0, 0, 0, 0)
            for w in ds:
                h.addWidget(w) if isinstance(w, QWidget) else h.addStretch()
            khung = QWidget(); khung.setLayout(h)
            return khung
        mau = QFormLayout()
        mau.addRow(tr("Chế độ"), self.o_che_do)
        mau.addRow(tr("J vận hành"), self.o_J)
        mau.addRow(tr("KT tối thiểu"), hang(self.o_kt, self.nhan_T, None))
        mau.addRow(tr("Ae/A0 tối thiểu"), hang(self.o_ear, self.o_keller, self.o_K, None))
        mau.addRow("", self.nhan_keller)
        mau.addRow(tr("Xâm thực mặt hút"), hang(self.o_xt, self.o_dt, self.nhan_sigma, None))
        mau.addRow(tr("Mòn do cát"), hang(self.o_mon, self.o_mon_max, self.nhan_mon, None))
        mau.addRow(tr("Số đề xuất"), hang(self.o_lo, QLabel(tr("cách nhau ≥")), self.o_kc, None))
        mau.addRow(tr("Số ứng viên"), hang(self.o_n, QLabel(tr("hạt giống")), self.o_seed, None))

        self.nut_tim = QPushButton(tr("Tìm đề xuất"))
        self.nut_tim.setDefault(True)
        self.nut_tim.clicked.connect(self.tim)
        self.nhan_kq = QLabel(tr("Chọn ràng buộc rồi bấm <b>Tìm đề xuất</b>."))
        self.nhan_kq.setWordWrap(True)
        self.nhan_kq.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.bang = QTableWidget(0, len(COT))
        self.bang.setHorizontalHeaderLabels(COT)
        self.bang.verticalHeader().setVisible(False)
        self.bang.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.bang.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.bang.setSelectionMode(QAbstractItemView.SingleSelection)
        self.bang.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.bang.setMinimumHeight(150)
        self.bang.itemDoubleClicked.connect(lambda *_: self._ap_dung())
        self.bang.itemSelectionChanged.connect(self._ve_lai_chon)
        self.bang.horizontalHeaderItem(COT_DIEM).setToolTip(tr("Tối ưu: cải thiện kỳ vọng của η × xác suất đủ lực đẩy. Khám phá: độ bất định."))
        self.bang.horizontalHeaderItem(COT_MON).setToolTip(tr("Tốc độ mòn trung bình do cát chia cho của TL-74 (mô hình bản đồ mòn, J = 0,1);\n"
                                                              "trong ngoặc: khoảng 95 %. Trống khi chưa nạp mô hình mòn (bảng F9)."))
        self.bang.horizontalHeaderItem(9).setToolTip(tr("dự đoán (trong ngoặc: giá trị bi quan khi Cpn lệch −2σ)"))
        self.bang.horizontalHeaderItem(8).setToolTip(tr("η dự đoán của đề xuất trừ η tốt nhất trong các thiết kế đã chạy CFD (thoả ràng buộc)"))

        self.nut_ap = QPushButton(tr("Áp dụng vào bảng dự đoán"))
        self.nut_ap.setToolTip(tr("Đưa tham số của đề xuất đang chọn (và J vận hành) sang bảng Dự đoán GP và bản đồ Cpn. Nhấp đúp hàng cũng được."))
        self.nut_ap.clicked.connect(self._ap_dung)
        self.nut_luu = QPushButton(tr("Lưu CSV…"))
        self.nut_luu.setToolTip(tr("Ghi đề xuất ra CSV (như de_xuat_*.csv của gp_v8) kèm chuỗi tham số cho geom_ocp_v4 --b4."))
        self.nut_luu.clicked.connect(self.luu)
        for n in (self.nut_ap, self.nut_luu):
            n.setEnabled(False)
        hang_nut = QHBoxLayout()
        hang_nut.addWidget(self.nut_ap)
        hang_nut.addWidget(self.nut_luu)
        hang_nut.addStretch()

        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.hinh = Figure(figsize=(4.4, 3.2), layout="constrained")
        self.ve = FigureCanvasQTAgg(self.hinh)
        self.ve.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.ve.setMinimumHeight(270)
        self.ve.mpl_connect("motion_notify_event", self._re_chuot)
        self.ve.mpl_connect("axes_leave_event", self._roi_chuot)
        self._diem_ve = None

        cot = QVBoxLayout(self)
        cot.addLayout(mau)
        cot.addWidget(self.nut_tim)
        cot.addWidget(self.nhan_kq)
        cot.addWidget(self.bang)
        cot.addLayout(hang_nut)
        cot.addWidget(self.ve, 1)
        self.cap_nhat_dieu_kien()
        self._ve()

    @staticmethod
    def _so(lo, hi, gt, so_le, buoc, goi_y):
        o = QDoubleSpinBox()
        o.setRange(lo, hi); o.setDecimals(so_le); o.setSingleStep(buoc); o.setValue(gt); o.setToolTip(goi_y)
        return o

    # ---------- điều kiện vận hành (app gọi mỗi khi n, D, h, σn đổi)
    def dat_J(self, J):
        self.o_J.setValue(J)

    def _ear_min(self):
        """-> (Ae/A0 min dùng cho tìm, chữ giải thích)."""
        dk = self._dieu_kien()
        ear = self.o_ear.value()
        if not self.o_keller.isChecked():
            return ear, ""
        if not dk.get("n_vs") or not dk.get("D"):
            return ear, tr("Keller cần n > 0 và D ở bảng điều khiển — đang bỏ qua.")
        ear_k, T = keller(self.o_kt.value(), dk["n_vs"], dk["D"], dk["h"], self.o_K.value())
        return max(ear, ear_k), ("Keller: T = %.2f kN, h = %.2f m → Ae/A0 ≥ %.3f" % (T/1e3, dk["h"], ear_k))

    def cap_nhat_dieu_kien(self, *_):
        dk = self._dieu_kien()
        if dk.get("n_vs") and dk.get("D"):
            self.nhan_T.setText(tr("≈ T = %.2f kN (n, D hiện tại)") % (self.o_kt.value()*RHO*dk["n_vs"]**2*dk["D"]**4/1e3))
        else:
            self.nhan_T.setText("")
        self.o_K.setEnabled(self.o_keller.isChecked())
        self.nhan_keller.setText(self._ear_min()[1])
        self.nhan_keller.setVisible(bool(self.nhan_keller.text()))
        self.nhan_sigma.setText("σn = %.3f (%s)" % (dk["sigma"], dk.get("nguon_sigma", "")))

    def showEvent(self, su_kien):
        super().showEvent(su_kien)
        self._lay_gp()                  # bắt đầu nạp các mô hình (luồng phụ) ngay khi bảng hiện, để lúc bấm Tìm đã có
        self._lay_bd()
        self._lay_mon()

    # ---------- tìm
    def tim(self):
        Mgp = self._lay_gp()
        if Mgp is None:
            QMessageBox.information(self, tr("Đề xuất tối ưu"), tr("Chưa có mô hình GP (đang nạp, hoặc chưa chọn được): "
                                    "xem dòng trạng thái ở bảng Dự đoán KT, KQ, η (F6) rồi bấm Tìm lại."))
            return
        dk = self._dieu_kien()
        Mbd = self._lay_bd() if self.o_xt.isChecked() else None
        if self.o_xt.isChecked() and Mbd is None:
            QMessageBox.information(self, tr("Đề xuất tối ưu"), tr("Chưa có mô hình bản đồ Cpn (đang nạp, hoặc chưa chọn được): "
                                    "xem bảng Bản đồ Cpn và xâm thực (F7), hoặc bỏ dấu ràng buộc xâm thực."))
            return
        Mmon = self._lay_mon()
        if self.o_mon.isChecked() and Mmon is None:
            QMessageBox.information(self, tr("Đề xuất tối ưu"), tr("Chưa có mô hình bản đồ mòn (đang nạp, hoặc chưa chọn được): "
                                    "xem bảng Bản đồ mài mòn (F9), hoặc bỏ dấu ràng buộc mòn."))
            return
        ear_min, _ = self._ear_min()
        if ear_min >= 0.90:
            QMessageBox.warning(self, tr("Đề xuất tối ưu"), tr("Ae/A0 tối thiểu %.3f vượt khoảng thiết kế (0.40–0.90): không có ứng viên hợp lệ.") % ear_min)
            return
        j_op = self.o_J.value()
        if not 0.1 - 1e-9 <= j_op <= 0.5 + 1e-9:
            if QMessageBox.question(self, tr("Đề xuất tối ưu"), tr("J vận hành %.3f nằm ngoài khoảng đã học (0.1–0.5): mọi dự đoán là ngoại suy.\n"
                                    "Vẫn tìm?") % j_op) != QMessageBox.Yes:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            kq = tim_de_xuat(Mgp, Mbd, self.o_che_do.currentData(), self.o_lo.value(), j_op, self.o_kt.value(), ear_min,
                             dk["sigma"] if Mbd is not None else None, self.o_dt.value() if Mbd is not None else None,
                             self.o_n.value(), self.o_seed.value(), self.o_kc.value(),
                             Mmon, self.o_mon_max.value() if self.o_mon.isChecked() else None)
        except Exception as e:
            QMessageBox.warning(self, tr("Đề xuất tối ưu"), tr("Không tìm được đề xuất:\n%s") % e)
            return
        finally:
            QApplication.restoreOverrideCursor()
        kq.update(sigma=dk["sigma"] if Mbd is not None else None, dt_max=self.o_dt.value() if Mbd is not None else None,
                  kt_min=self.o_kt.value(), ear_min=ear_min, che_do=self.o_che_do.currentData(),
                  mon_max=self.o_mon_max.value() if self.o_mon.isChecked() and Mmon is not None else None)
        self.kq, self._j_op = kq, j_op
        self._hien(kq, j_op)

    def _hien(self, kq, j_op):
        tot, chon = kq["tot_nhat"], kq["chon"]
        dong = [tr("<b>%s</b> ở J = %.3f · KT ≥ %.3f · Ae/A0 ≥ %.3f%s · %d / %d ứng viên thoả ràng buộc")
                % (tr("Tối ưu η") if kq["che_do"] == "toiuu" else tr("Khám phá"), j_op, kq["kt_min"], kq["ear_min"],
                   ((tr(" · mặt hút −Cpn > σn (%.2f) ≤ %.1f %%") % (kq["sigma"], kq["dt_max"])) if kq["sigma"] is not None else "")
                   + ((tr(" · mòn TB ≤ ×%.2f TL-74") % kq["mon_max"]) if kq.get("mon_max") is not None else ""),
                   kq["con_lai"], len(kq["ung_vien"]["pd"]))]
        if tot:
            dong.append(tr("η tốt nhất trong %d thiết kế đã chạy CFD (thoả ràng buộc, theo mô hình): <b>%.4f</b> "
                        "(P/D %.3f, Ae/A0 %.3f, giảm bước gốc %.2f, xiên %.2f, dày %.3f)")
                        % (kq["so_thiet_ke"], tot["eta"], tot["pd"], tot["ear"], tot["alpha"], tot["skew"], tot["tfac"]))
        else:
            dong.append(tr("Không thiết kế đã chạy nào thoả ràng buộc: mốc η = 0."))
        if not chon:
            dong.append(tr("<b>Không có đề xuất nào</b> — nới ràng buộc (KT min, Ae/A0 min, giới hạn xâm thực, giới hạn mòn) hoặc giảm khoảng cách."))
        elif kq["che_do"] == "toiuu" and tot and max(c["eta_op"] for c in chon) <= tot["eta"]:
            dong.append(tr("Chưa đề xuất nào có η <i>dự đoán</i> vượt thiết kế tốt nhất đã chạy: theo mô hình, thiết kế đó đã gần tối ưu "
                        "trong ràng buộc này. Các đề xuất là chỗ còn <i>khả năng</i> vượt (nhờ độ bất định) — đáng chạy CFD để kiểm tra."))
        dong += kq["ghi_chu"]
        dong.append(tr("Đề xuất là dự đoán của mô hình: cần chạy CFD để xác nhận trước khi dùng."))
        self.nhan_kq.setText("<br>".join(dong))
        # hàng đầu = thiết kế tốt nhất đã chạy (để so), sau đó là các đề xuất
        self._hang = ([(tr("đã có"), dict(tot, KT_op=tot["KT"], sKT_op=tot["sKT"], eta_op=tot["eta"], seta_op=tot["seta"]))] if tot else [])
        self._hang += [("%d" % (i + 1), c) for i, c in enumerate(chon)]
        b = self.bang
        b.setRowCount(len(self._hang))
        eta_tot = tot["eta"] if tot else float("nan")
        for i, (nhan, c) in enumerate(self._hang):
            xt = "—"
            if "dt_hut" in c:
                xt = ("%.1f (≤ %.1f)" % (c["dt_hut"], c["dt_hut_cao"])) if "dt_hut_cao" in c else "%.1f" % c["dt_hut"]
            gt = [nhan, "%.3f" % c["pd"], "%.3f" % c["ear"], "%.2f" % c["alpha"], "%.2f" % c["skew"], "%.3f" % c["tfac"],
                  "%.4f ± %.4f" % (c["KT_op"], 2*c["sKT_op"]), "%.4f ± %.4f" % (c["eta_op"], 2*c["seta_op"]),
                  ("%+.4f" % (c["eta_op"] - eta_tot)) if math.isfinite(eta_tot) else "—", xt,
                  ("%.2f" % -c["cpn_min"]) if "cpn_min" in c else "—",
                  (("%.2f (%.2f–%.2f)" % (c["mon"], c["mon_lo"], c["mon_hi"])) if "mon_lo" in c else ("%.2f" % c["mon"]))
                  if "mon" in c else "—",
                  ("%.3g" % c["diem"]) if "diem" in c else ""]
            for j, chu in enumerate(gt):
                o = _o(chu)
                if nhan == tr("đã có"):
                    f = o.font(); f.setItalic(True); o.setFont(f)
                    o.setToolTip(tr("Thiết kế tốt nhất trong các thiết kế đã chạy CFD (thoả ràng buộc), theo mô hình — để so sánh."))
                b.setItem(i, j, o)
        b.resizeRowsToContents()                        # bảng cao vừa đủ mọi hàng: khỏi cuộn lồng trong bảng đã cuộn
        cao = (b.horizontalHeader().sizeHint().height() + sum(b.rowHeight(i) for i in range(b.rowCount()))
               + b.horizontalScrollBar().sizeHint().height() + 2*b.frameWidth() + 2)
        b.setFixedHeight(max(cao, 120))
        if chon:
            b.selectRow(1 if tot else 0)
        self.nut_ap.setEnabled(bool(self._hang))
        self.nut_luu.setEnabled(bool(chon))
        self._ve()

    def _chon_hien_tai(self):
        """-> (chỉ số đề xuất hoặc -1 nếu là hàng 'đã có', dict) của hàng đang chọn, hoặc None."""
        hang = self.bang.currentRow()
        if self.kq is None or not 0 <= hang < len(getattr(self, "_hang", [])):
            return None
        nhan, c = self._hang[hang]
        return (-1 if nhan == tr("đã có") else int(nhan) - 1), c

    def _ap_dung(self):
        chon = self._chon_hien_tai()
        if chon is None:
            return
        c = chon[1]
        self.ap_dung.emit({k: c[k] for k, _, _ in BIEN[:5]} | {"J": self._j_op})

    def luu(self):
        if not self.kq or not self.kq["chon"]:
            return
        duong_dan, _ = QFileDialog.getSaveFileName(self, tr("Lưu đề xuất"), "de_xuat_%s.csv" % self.kq["che_do"], "CSV (*.csv)")
        if not duong_dan:
            return
        try:
            luu_csv(duong_dan, self.kq, self._j_op)
        except OSError as e:
            QMessageBox.warning(self, tr("Lưu đề xuất"), tr("Không lưu được: %s") % e)

    # ---------- đồ thị: η ở J vận hành theo % diện tích xâm thực (hoặc theo KT khi không có mô hình bản đồ)
    def _ve_lai_chon(self):
        if self.kq is not None:
            self._ve()

    def _ve(self):
        toi = self.palette().window().color().lightness() < 128
        m = MAU["toi" if toi else "sang"]
        self.hinh.clear()
        self.hinh.set_facecolor(m["nen"])
        ax = self.hinh.add_subplot(111)
        self._ax, self._diem_ve = ax, None
        ax.set_facecolor(m["nen"])
        for vien in ("top", "right"):
            ax.spines[vien].set_visible(False)
        for vien in ("left", "bottom"):
            ax.spines[vien].set_color(m["luoi"])
        ax.tick_params(colors=m["chu_phu"], labelsize=8, length=0)
        ax.grid(True, color=m["luoi"], linewidth=0.8)
        ax.set_axisbelow(True)
        kq = self.kq
        if kq is None:
            ax.text(0.5, 0.5, tr("chưa có đề xuất"), transform=ax.transAxes, ha="center", va="center", color=m["chu_phu"])
            ax.set_xticks([]); ax.set_yticks([])
            self.ve.draw_idle()
            return
        ug, dc, chon = kq["ung_vien"], kq["da_chay"], kq["chon"]
        theo_xt = "dt_hut" in ug
        kx = "dt_hut" if theo_xt else "KT"
        ax.set_xlabel((tr("%% diện tích mặt hút có −Cpn > σn = %.2f") % kq["sigma"]) if theo_xt else "KT", color=m["chu_phu"], fontsize=9)
        ax.set_ylabel(tr("η ở J = %.3f") % self._j_op, color=m["chu_phu"], fontsize=9)
        kt = ug["kha_thi"]
        ax.scatter(ug[kx][~kt], ug["eta"][~kt], s=5, color=m["diem"], alpha=0.15, lw=0, label=tr("ứng viên vi phạm ràng buộc"))
        ax.scatter(ug[kx][kt], ug["eta"][kt], s=7, color=m["diem"], alpha=0.55, lw=0, label=tr("ứng viên thoả ràng buộc"))
        ax.scatter(dc[kx], dc["eta"], s=34, color=m["loat"][0], edgecolor=m["nen"], linewidth=1.2, zorder=3,
                   label=tr("thiết kế đã chạy CFD"))
        if chon:
            x = np.array([c[kx] if kx in c else c["KT_op"] for c in chon])
            y = np.array([c["eta_op"] for c in chon])
            ax.scatter(x, y, s=70, color=m["loat"][1], edgecolor=m["nen"], linewidth=1.5, zorder=4, label=tr("đề xuất"))
            for i, (xi, yi) in enumerate(zip(x, y)):
                ax.annotate("%d" % (i + 1), (xi, yi), xytext=(5, 4), textcoords="offset points", fontsize=8,
                            color=m["chu"], zorder=5)
            self._diem_ve = (x, y)
        chon_hang = self._chon_hien_tai()
        if chon_hang is not None:                       # vòng quanh điểm của hàng đang chọn trong bảng
            c = chon_hang[1]
            ax.scatter([c[kx] if kx in c else c["KT_op"]], [c["eta_op"]], s=190, facecolor="none", edgecolor=m["chu"],
                       linewidth=1.2, zorder=5)
        if kq["tot_nhat"]:
            ax.axhline(kq["tot_nhat"]["eta"], color=m["chu_phu"], lw=1.0, ls=(0, (4, 3)), zorder=2)
            ax.annotate(tr("η tốt nhất đã có"), (1.0, kq["tot_nhat"]["eta"]), xycoords=("axes fraction", "data"),
                        xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=7.5, color=m["chu_phu"])
        gh = kq["dt_max"] if theo_xt else kq["kt_min"]
        if gh is not None and gh > 0:
            ax.axvline(gh, color=m["chu_phu"], lw=1.0, ls=(0, (4, 3)), zorder=2)
            ax.annotate(tr("giới hạn") if theo_xt else "KT min", (gh, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, -10), textcoords="offset points", fontsize=7.5, color=m["chu_phu"])
        y_hl = np.concatenate([ug["eta"][kt], dc["eta"]] + ([self._diem_ve[1]] if chon else []))
        y_hl = y_hl[np.isfinite(y_hl)]
        if y_hl.size:
            lo, hi = np.percentile(y_hl, 1), y_hl.max()
            ax.set_ylim(lo - 0.05*(hi - lo), hi + 0.08*(hi - lo))
        if theo_xt:
            ax.set_xlim(left=-0.5)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5, frameon=False,
                  labelcolor=m["chu"], handletextpad=0.3, columnspacing=1.0, markerscale=1.3)
        self._chu_tro = ax.text(0.98, 0.03, "", transform=ax.transAxes, fontsize=7.5, color=m["chu"], va="bottom", ha="right",
                                bbox=dict(boxstyle="round,pad=0.3", fc=m["nen"], ec=m["luoi"]), visible=False, zorder=6)
        self._kx = kx
        self.ve.draw_idle()

    def _re_chuot(self, su_kien):
        if self.kq is None or su_kien.inaxes is not self._ax or su_kien.xdata is None:
            return
        dc = self.kq["da_chay"]
        ung = [(tr("đề xuất %d") % (i + 1), c, c[self._kx] if self._kx in c else c["KT_op"], c["eta_op"]) for i, c in enumerate(self.kq["chon"])]
        ung += [(tr("đã chạy CFD"), {k: dc[k][i] for k in dc}, dc[self._kx][i], dc["eta"][i]) for i in range(len(dc["pd"]))]
        # khoảng cách tính theo điểm ảnh, để trục x và y khác thang vẫn chọn đúng điểm gần chuột
        P = self._ax.transData.transform(np.array([[u[2], u[3]] for u in ung], float))
        d = np.hypot(P[:, 0] - su_kien.x, P[:, 1] - su_kien.y)
        d[~np.isfinite(d)] = np.inf
        i = int(np.argmin(d))
        if d[i] > 14:
            self._roi_chuot(None)
            return
        ten, c, x, y = ung[i]
        chu = tr("%s\nP/D %.3f · Ae/A0 %.3f\ngiảm bước gốc %.2f · xiên %.2f · dày %.3f\nη %.4f") % (
            ten, c["pd"], c["ear"], c["alpha"], c["skew"], c["tfac"], y)
        if self._kx == "dt_hut":
            chu += tr(" · xâm thực %.1f %%") % x
        if "mon" in c and np.isfinite(c["mon"]):
            chu += tr(" · mòn ×%.2f TL-74") % c["mon"]
        self._chu_tro.set_text(chu)
        self._chu_tro.set_visible(True)
        self.ve.draw_idle()

    def _roi_chuot(self, _):
        if self.kq is not None and getattr(self, "_chu_tro", None) is not None and self._chu_tro.get_visible():
            self._chu_tro.set_visible(False)
            self.ve.draw_idle()
