# -*- coding: utf-8 -*-
"""
mo_hinh_mon_v1.py — PHẦN TÍNH của mô hình bản đồ mài mòn (do hoc_ban_do_mon_v1.py huấn luyện), không dính giao diện:
dùng chung cho app (ban_do_mon_v1.KhungBanDoMon) và cho script học (kiểm định bằng đúng các hàm này).

Mô hình (mo_hinh_mon.pkl) là một dict thuần (numpy + scikit-learn):
    tb, V, gps      bảng log10(mòn + eps) = tb + Σ hệ số_i × V_i, hệ số_i = GP_i(P/D, Ae/A0, alpha, skew, tfac)
    hinh            (2 mặt, nr, nx); mặt 0 = hút, 1 = đẩy; x/c = 0 ở mép dẫn — cùng địa chỉ và lưới ô với bản đồ Cpn
    r_mep, x_mep    mép ô;  eps  [µm/1000 h]
    sd_o, c_sd      độ bất định từng ô (log10): σ = c_sd·√(σ_GP² + sd_o²); sd_o = phần sai số bỏ-một-thiết-kế mà σ của GP
                    không giải thích (phần bản đồ PCA bỏ đi, nhiễu hạt CFD) — không biến mất ở thiết kế đã học
    san_gop         sàn sai số của từng chỉ số gộp (log cho tb / thể tích / điểm nóng, điểm % cho các phần), cùng nguồn
    dt_tb           phần diện tích của từng ô trong mặt (trung bình bộ dữ liệu)
    dien_tich       {"he_so": (2 mặt, 2)}: diện tích một mặt của cả Z cánh [m²] ≈ a + b·(Ae/A0)  (cỡ mô hình D = 0,3048 m)
    dieu_kien       điều kiện của các lần thả hạt: ssc, cat (bảng học ở đây), p_run, dp, rho_p, n, D, Z, J
    tham_chieu      {"ten", "x", "cfd"}: thiết kế so sánh (TL-74) — app lấy tỉ số mòn so với dự đoán tại x của nó
    kiem_dinh       sai số bỏ-một-thiết-kế của các chỉ số gộp (để app báo độ tin cậy)
Tốc độ mòn [µm/1000 h] tỉ lệ thuận với nồng độ cát và tỉ lệ nghịch với độ bền vật liệu (Finnie: Q ∝ m v² / p):
    mòn(điều kiện) = mòn(bảng) × (SSC × tỉ lệ cát)/(SSC₀ × tỉ lệ cát₀) × p_run / p_vật liệu
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import io
import pickle
import warnings

import numpy as np

BIEN_MAC_DINH = [("pd", 0.55, 1.00), ("ear", 0.40, 0.90), ("alpha", 0.0, 1.0), ("skew", 0.5, 1.8), ("tfac", 0.85, 1.30)]
THU_TU = [k for k, _, _ in BIEN_MAC_DINH]
KHOA_CAN = ("tb", "V", "gps", "hinh", "r_mep", "x_mep", "eps", "dt_tb", "dien_tich", "dieu_kien")
SO_MAU_MC = 400                     # số mẫu Monte Carlo cho khoảng ±2σ của các chỉ số gộp
CHI_SO_GOP = ("tb", "the_tich", "nong", "day_pct", "mep_dan_pct", "mui_pct")


class _NapMon(pickle.Unpickler):
    """Chỉ cho dựng lớp của numpy / scikit-learn / scipy (pickle là mã chạy được)."""
    def find_class(self, module, name):
        if module.split(".")[0] in ("numpy", "sklearn", "scipy") or (module, name) == ("copyreg", "_reconstructor"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(tr("file chứa %s.%s — không phải mô hình bản đồ mòn của hoc_ban_do_mon_v1.py") % (module, name))


def doc_mo_hinh_mon(duong_dan):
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
            M = _NapMon(io.BytesIO(du_lieu)).load()
        except (pickle.UnpicklingError, AttributeError, ModuleNotFoundError, EOFError) as e:
            raise ValueError(tr("không đọc được mô hình: %s") % e)
    if not isinstance(M, dict) or any(k not in M for k in KHOA_CAN):
        raise ValueError(tr("file không phải mô hình bản đồ mòn của hoc_ban_do_mon_v1.py (thiếu %s)")
                         % [k for k in KHOA_CAN if not isinstance(M, dict) or k not in M])
    if M["gps"][0].n_features_in_ != len(THU_TU):
        raise ValueError(tr("mô hình có %d biến đầu vào, app cần %d") % (M["gps"][0].n_features_in_, len(THU_TU)))
    hinh = tuple(int(v) for v in M["hinh"])
    if len(hinh) != 3 or hinh[0] != 2 or int(np.prod(hinh)) != M["tb"].size:
        raise ValueError(tr("bảng của mô hình có hình %s, app cần (2 mặt, nr, nx)") % (hinh,))
    if [b[0] for b in M.get("bien", BIEN_MAC_DINH)] != THU_TU:
        raise ValueError(tr("thứ tự biến của mô hình khác (pd, ear, alpha, skew, tfac)"))
    canh_bao = sorted({str(w.message).split("\n")[0] for w in ds_canh_bao if "version" in str(w.message).lower()})
    return M, canh_bao


def chuan_hoa(M, X):
    X = np.atleast_2d(np.asarray(X, float))
    return np.column_stack([(X[:, i] - lo)/(hi - lo) for i, (_, lo, hi) in enumerate(M.get("bien", BIEN_MAC_DINH))])


def he_so_dieu_kien(M, ssc=None, cat=None, p_mat=None):
    """hệ số nhân từ bảng (điều kiện chuẩn của mô hình) sang điều kiện người dùng. p_mat [Pa], None = như lúc chạy."""
    dk = M["dieu_kien"]
    f = 1.0
    if ssc is not None and cat is not None:
        f *= (ssc*cat)/(dk["ssc"]*dk["cat"])
    if p_mat:
        f *= dk.get("p_run", 1e9)/p_mat
    return f


def du_doan_log(M, X):
    """-> (trung bình hệ số (n,k), độ lệch chuẩn hệ số (n,k)) — chưa nhân c_sd."""
    Xn = chuan_hoa(M, X)
    mu, sd = zip(*[g.predict(Xn, return_std=True) for g in M["gps"]])
    return np.column_stack(mu), np.column_stack(sd)


def tu_log(M, Y):
    """log10(mòn + eps) -> mòn [µm/1000 h] ở điều kiện chuẩn (không âm)."""
    return np.maximum(10.0**Y - M["eps"], 0.0)


def du_doan_bang(M, X, kem_sd=False):
    """X: (n, 5) theo thứ tự pd, ear, alpha, skew, tfac. Trả bảng mòn (n, 2, nr, nx) ở điều kiện chuẩn
    [+ (thấp, cao) của dải ±2σ từng ô, đã nhân c_sd]."""
    hinh = (-1,) + tuple(int(v) for v in M["hinh"])
    Xn = chuan_hoa(M, X)
    if not kem_sd:
        mu = np.column_stack([g.predict(Xn) for g in M["gps"]])
        return tu_log(M, M["tb"] + mu @ M["V"]).reshape(hinh)
    mu, sd = du_doan_log(M, X)
    Y = M["tb"] + mu @ M["V"]
    S = sd_o_log(M, sd)
    return tu_log(M, Y).reshape(hinh), (tu_log(M, Y - 2*S).reshape(hinh), tu_log(M, Y + 2*S).reshape(hinh))


def sd_o_log(M, sd):
    """σ từng ô (log10) từ σ của các hệ số PCA: c_sd·√(σ_GP² + sd_o²)."""
    S2 = (sd**2) @ (M["V"]**2) + np.asarray(M.get("sd_o", 0.0))**2
    return np.sqrt(S2)*M.get("c_sd", 1.0)


def dien_tich_mat(M, X):
    """diện tích từng mặt của cả Z cánh [m²] (cỡ mô hình), (n, 2)."""
    X = np.atleast_2d(np.asarray(X, float))
    hs = np.asarray(M["dien_tich"]["he_so"], float)                 # (2 mặt, [hằng số, hệ số Ae/A0])
    return hs[:, 0][None] + X[:, [THU_TU.index("ear")]]*hs[:, 1][None]


def tam_o(M):
    r, x = np.asarray(M["r_mep"], float), np.asarray(M["x_mep"], float)
    return 0.5*(r[1:] + r[:-1]), 0.5*(x[1:] + x[:-1])


def chi_so_bang(B, A_o, rc, xc):
    """Các chỉ số gộp từ bảng mòn B (…, 2, nr, nx) [µm/1000 h] và diện tích ô A_o (cùng hình hoặc phát được) [m²].
    Trả dict mảng: tb [µm/1000 h] = thể tích / diện tích, the_tich [mm³/1000 h], nong (ô lớn nhất), day_pct, mep_dan_pct
    (x/c < 0,1), mui_pct (r/R > 0,9)."""
    Q = B*A_o
    tong = np.maximum(Q.sum((-3, -2, -1)), 1e-300)
    return {"tb": Q.sum((-3, -2, -1))/np.broadcast_to(A_o, Q.shape).sum((-3, -2, -1)),
            "the_tich": Q.sum((-3, -2, -1))*1e3,
            "nong": B.max((-3, -2, -1)),
            "day_pct": 100*Q[..., 1, :, :].sum((-2, -1))/tong,
            "mep_dan_pct": 100*Q[..., :, :, xc < 0.1].sum((-3, -2, -1))/tong,
            "mui_pct": 100*Q[..., :, rc > 0.9, :].sum((-3, -2, -1))/tong}


def o_dien_tich(M, X):
    """diện tích từng ô (n, 2, nr, nx) [m²] cho các thiết kế X (phần diện tích ô trung bình bộ dữ liệu × diện tích mặt)."""
    return np.asarray(M["dt_tb"])[None]*dien_tich_mat(M, X)[:, :, None, None]


LOAI_TI_LE = ("tb", "the_tich", "nong")     # chỉ số dương: sai số tính theo tỉ lệ (log); các phần [%]: theo hiệu


def chi_so_du_doan(M, X, f=1.0, kem_khoang=False, so_mau=SO_MAU_MC, hat=0):
    """Chỉ số gộp dự đoán cho các thiết kế X (n, 5) ở hệ số điều kiện f. kem_khoang: thêm "<khoá>_lo", "<khoá>_hi" = khoảng
    95 %: nửa khoảng Monte Carlo trên hệ số PCA (σ của GP) cộng bình phương với sàn san_gop[khoá] lấy từ kiểm định
    bỏ-một-thiết-kế (σ của GP gần 0 ở thiết kế đã học, nhưng mô hình vẫn lệch CFD do phần PCA bỏ đi và nhiễu hạt)."""
    X = np.atleast_2d(np.asarray(X, float))
    rc, xc = tam_o(M)
    A_o = o_dien_tich(M, X)
    hinh = (-1,) + tuple(int(v) for v in M["hinh"])
    mu, sd = du_doan_log(M, X)
    B = f*tu_log(M, M["tb"] + mu @ M["V"]).reshape(hinh)
    out = chi_so_bang(B, A_o, rc, xc)
    if kem_khoang:
        rng = np.random.default_rng(hat)
        san = M.get("san_gop") or {}
        for i in range(len(X)):
            z = rng.standard_normal((so_mau, mu.shape[1]))
            Bm = f*tu_log(M, M["tb"] + (mu[i] + z*sd[i]) @ M["V"]).reshape(hinh)
            cm = chi_so_bang(Bm, A_o[i], rc, xc)
            for k in CHI_SO_GOP:
                lo, hi = np.percentile(cm[k], [2.5, 97.5])
                p, h0 = out[k][i], float(san.get(k, 0.0))
                if k in LOAI_TI_LE and p > 0:
                    a = np.log(p/lo) if lo > 0 else np.inf
                    b = np.log(max(hi, p)/p)
                    lo, hi = p*np.exp(-np.hypot(max(a, 0.0), h0)), p*np.exp(np.hypot(b, h0))
                else:
                    lo, hi = max(0.0, p - np.hypot(p - min(lo, p), h0)), min(100.0, p + np.hypot(max(hi, p) - p, h0))
                out.setdefault(k + "_lo", np.zeros(len(X)))[i] = lo
                out.setdefault(k + "_hi", np.zeros(len(X)))[i] = hi
    return out


def san_sai_so(P, T):
    """sàn sai số h0 của từng chỉ số gộp sao cho √(nửa khoảng GP² + h0²) ≥ |sai số| ở 95 % ca kiểm định.
    P: dự đoán bỏ-một-thiết-kế kèm _lo/_hi CHƯA có sàn; T: giá trị CFD."""
    out = {}
    for k in CHI_SO_GOP:
        p, t, lo, hi = P[k], T[k], P[k + "_lo"], P[k + "_hi"]
        if k in LOAI_TI_LE:
            nua = np.where(t > p, np.log(np.maximum(hi, p)/p), np.log(p/np.maximum(lo, 1e-300)))
            lech = np.abs(np.log(t/p))
        else:
            nua, lech = np.where(t > p, hi - p, p - lo), np.abs(t - p)
        out[k] = float(np.quantile(np.sqrt(np.maximum(lech**2 - nua**2, 0.0)), 0.95))
    return out


def bang_cho_app(M, x, f=1.0):
    """Một thiết kế x = (pd, ear, alpha, skew, tfac) -> dict cho ap_ban_do() của ban_do_nhiet_v2 (mòn ở hệ số điều kiện f)
    + dải ±2σ từng ô: "lo_hut", "hi_hut", "lo_day", "hi_day"."""
    B, (lo, hi) = du_doan_bang(M, np.atleast_2d(x), kem_sd=True)
    rR, xc = tam_o(M)
    return {"rR": rR, "xc": xc, "hut": f*B[0, 0], "day": f*B[0, 1],
            "lo_hut": f*lo[0, 0], "hi_hut": f*hi[0, 0], "lo_day": f*lo[0, 1], "hi_day": f*hi[0, 1]}


def ngoai_khoang(M, x):
    return [(k, float(v), lo, hi) for (k, lo, hi), v in zip(M.get("bien", BIEN_MAC_DINH), x) if not lo - 1e-9 <= v <= hi + 1e-9]


def ngoai_du_lieu(M, x):
    """các biến nằm ngoài khoảng của các thiết kế ĐÃ HỌC (hẹp hơn khoảng chuẩn hoá): (tên, giá trị, min, max)."""
    X = np.asarray(M.get("X", []), float)
    if X.size == 0:
        return []
    return [(k, float(v), float(X[:, i].min()), float(X[:, i].max())) for i, (k, v) in enumerate(zip(THU_TU, x))
            if not X[:, i].min() - 1e-9 <= v <= X[:, i].max() + 1e-9]
