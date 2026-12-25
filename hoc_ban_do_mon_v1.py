# -*- coding: utf-8 -*-
"""
hoc_ban_do_mon_v1.py — MÔ HÌNH THAY THẾ CHO BẢN ĐỒ MÀI MÒN TRÊN MẶT CÁNH (PCA + GP), học từ các lần thả hạt CFD đã chạy.

BƯỚC 1 (bộ dữ liệu): mỗi thiết kế -> bảng 2 mặt × nr × nx tốc độ mòn [µm/1000 h] theo địa chỉ (r/R, x/c, mặt) — CÙNG định nghĩa
   và CÙNG lưới ô với bản đồ Cpn (tao_bando_cpn_v1: khung dây cung, x/c = 0 ở mép dẫn, mặt 0 = hút, 1 = đẩy), gộp 4 cánh.
   Quy đổi tốc độ mòn giống so_sanh_mon_v2 (mon_cfd_v1) ở điều kiện CHUẨN: phù sa 200 mg/L, tỉ lệ cát 0,15, p vật liệu = p lúc
   chạy. Tốc độ mòn tỉ lệ thuận với SSC × tỉ lệ cát × p_chạy/p_vật liệu, nên app nhân lại theo điều kiện người dùng nhập.
BƯỚC 2 (học): y = log10(tốc độ mòn + ε) -> PCA -> mỗi hệ số một GP theo (P/D, Ae/A0, giảm bước gốc, độ xiên, độ dày), như
   gp_bando_v2 (cùng hàm nhân Matern 5/2 ARD + nhiễu trắng). Chỉ một J (J = 0,1 của các lần thả hạt) -> 5 biến.
KIỂM ĐỊNH: (a) theo vai trò trong dulieu_dai_dien.csv: học "da co" + "hoc", thử trên "kiem tra";
           (b) bỏ-một-thiết-kế trên cả bộ. So bằng các CHỈ SỐ GỘP (tốc độ mòn trung bình, thể tích, phần ở mép dẫn / mũi /
               mặt đẩy) — điểm nóng (ô lớn nhất) chưa hội tụ theo số hạt nên chỉ báo, không dùng để chọn mô hình.
Mô hình cuối học trên TẤT CẢ các thiết kế; hệ số nhân σ (c_sd) lấy từ kiểm định bỏ-một-thiết-kế.

  .venv\\Scripts\\python.exe hoc_ban_do_mon_v1.py                       (mặc định: hàng đợi gfc, ghi vào <thư mục dữ liệu>/bando_mon)
  .venv\\Scripts\\python.exe hoc_ban_do_mon_v1.py --k 4 --eps 0.1      (chọn tay số thành phần, ε)
  --lam_lai   đọc lại CFD dù đã có bando_mon.npz

Ghi vào <ra>: bando_mon.npz (bộ dữ liệu), ket_qua/mo_hinh_mon.pkl (dict thuần: numpy + scikit-learn), ket_qua/bao_cao_mon.txt,
ket_qua/kiem_dinh_mon.csv, ket_qua/kiem_dinh_mon.png.
Cần: numpy, scipy, scikit-learn, matplotlib; tao_bando_cpn_v1.py ở thư mục dữ liệu (lấy hàm địa chỉ của bản đồ Cpn).
"""
import argparse
import csv
import glob
import os
import pickle
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mon_cfd_v1 as MC                                             # noqa: E402

# thư mục dữ liệu: biến môi trường PROPAPP_DU_LIEU; không đặt thì là du_lieu/ cạnh file này (Windows, như UI.py) hoặc ~/run (Linux / WSL)
GOC_DU_LIEU = os.environ.get("PROPAPP_DU_LIEU") or (os.path.join(os.path.dirname(os.path.abspath(__file__)), "du_lieu")
                                                     if os.name == "nt" else os.path.expanduser("~/run"))
BIEN = [("pd", 0.55, 1.00), ("ear", 0.40, 0.90), ("alpha", 0.0, 1.0), ("skew", 0.5, 1.8), ("tfac", 0.85, 1.30)]
J_HOC = 0.1
DIEU_KIEN_CHUAN = dict(ssc=MC.SSC_MD, cat=MC.CAT_MD)


def ten_thu_muc(thiet_ke):
    """tên trong dulieu_dai_dien.csv -> thư mục việc trong hàng đợi: gfa:gde-d030 -> gfa-gde-d030, gfa:gea-04 -> gea04,
    TL-74 -> tl74dai (các việc gửi lại bằng LAI mang tên ngắn)."""
    dac_biet = {"TL-74": "tl74dai", "gfa:gea-04": "gea04"}
    return dac_biet.get(thiet_ke, thiet_ke.replace(":", "-"))


# ------------------------------------------------------------------ BƯỚC 1: bộ dữ liệu
def bang_mot_thiet_ke(thu_muc, TB, r_mep, x_mep, chia=1):
    """-> dict: Qk (2,nr,nx) thể tích mòn × k [µm·m²/1000 h], Sa (2,nr,nx) diện tích [m²], co, A_mat (2,), chi_so (so_sanh_mon_v2)."""
    G = MC.doc_lan_chay(thu_muc)
    kq = MC.phan_tich(G, **DIEU_KIEN_CHUAN)
    k, R = kq["k"], G["R"]
    nr, nx = len(r_mep) - 1, len(x_mep) - 1
    n = 2*nr*nx
    SQ, SA = np.zeros(n), np.zeros(n)
    lech_diem = np.cumsum([0] + G["so_diem"])                       # điểm / đa giác của cánh b nằm liền nhau trong G
    lech_o = np.cumsum([0] + G["so_da_giac"])
    for b in range(G["nblade"]):
        chon = slice(lech_o[b], lech_o[b + 1])
        polys = [p - lech_diem[b] for p in G["polys"][chon]]
        P = G["P"][lech_diem[b]:lech_diem[b + 1]]
        T, fidx = MC._tam_giac_quat(polys)
        m = TB.mau_canh(P, T, np.zeros(len(P)), R, 1.0, chia)
        so_mau = len(m["rR"])//len(T)
        A_tg = m["w"].reshape(len(T), so_mau).sum(1)
        A_poly = np.bincount(fidx, A_tg, len(polys))
        Q_tg = G["Q"][chon][fidx]*A_tg/np.maximum(A_poly[fidx], 1e-300)
        q = np.repeat(Q_tg/so_mau, so_mau)
        ir = np.clip(np.searchsorted(r_mep, m["rR"], side="right") - 1, 0, nr - 1)
        ix = np.clip(np.searchsorted(x_mep, m["xc"], side="right") - 1, 0, nx - 1)
        f = np.where(m["mat"] > 0, 0, 1)*nr*nx + ir*nx + ix
        SQ += np.bincount(f, q*k, n)
        SA += np.bincount(f, m["w"], n)
    SQ, SA = SQ.reshape(2, nr, nx), SA.reshape(2, nr, nx)
    return dict(Qk=SQ, Sa=SA, co=SA > 0, A_mat=SA.sum((1, 2)), chi_so=kq["chi_so"], le_info=G["le_info"],
                tong_Qk=float(G["Q"].sum()*k), A_tong=float(G["A"].sum()), info=G["info"])


def lap_o_trong(M, co, xc):
    """lấp ô không có diện tích (như tao_bando_cpn_v1._lap): nội suy theo x/c trong hàng; hàng trống hẳn chép hàng gần nhất."""
    M = M.copy()
    hang_co = co.any(1)
    for i in np.flatnonzero(hang_co):
        if not co[i].all():
            M[i, ~co[i]] = np.interp(xc[~co[i]], xc[co[i]], M[i, co[i]])
    if hang_co.any() and not hang_co.all():
        ds = np.flatnonzero(hang_co)
        for i in np.flatnonzero(~hang_co):
            M[i] = M[ds[np.abs(ds - i).argmin()]]
    return M


def tao_bo_du_lieu(csv_dl, hang_doi, ra, nr=24, nx=24, r_min=0.16, mu=1.5, chia=1):
    sys.path.insert(0, GOC_DU_LIEU)
    import tao_bando_cpn_v1 as TB                                   # địa chỉ trên cánh: đúng hàm của bản đồ Cpn
    r_mep, x_mep = TB.luoi_o(nr, nx, r_min, mu)
    xc = 0.5*(x_mep[1:] + x_mep[:-1])
    with open(csv_dl, encoding="utf-8") as f:
        dong = list(csv.DictReader(f))
    TK, VT, X, BANG, SA, AM, CS, THIEU = [], [], [], [], [], [], [], []
    for d in dong:
        thu_muc = os.path.join(hang_doi, ten_thu_muc(d["thiet_ke"]))
        try:
            lc = MC.thu_muc_lan_chay(thu_muc)
        except Exception:
            THIEU.append(d["thiet_ke"])
            continue
        t0 = time.time()
        b = bang_mot_thiet_ke(lc, TB, r_mep, x_mep, chia)
        if abs(float(b["info"].get("J", J_HOC)) - J_HOC) > 1e-6:
            print("  BO QUA %s: J = %s khac %g" % (d["thiet_ke"], b["info"].get("J"), J_HOC))
            continue
        toc_do = np.where(b["co"], b["Qk"]/np.maximum(b["Sa"], 1e-300), 0.0)
        toc_do = np.array([lap_o_trong(toc_do[s], b["co"][s], xc) for s in range(2)])
        TK.append(d["thiet_ke"]); VT.append(d.get("vai_tro", ""))
        X.append([float(d[k]) for k, _, _ in BIEN]); BANG.append(toc_do); SA.append(b["Sa"]); AM.append(b["A_mat"]); CS.append(b["chi_so"])
        cs = b["chi_so"]
        print("  %-16s %-9s %5.1fs | TB %.3g um/1000h, V %.3g mm3 (so_sanh_mon_v2) | bang: V %.3g mm3, mat day %.0f %%"
              % (d["thiet_ke"], VT[-1], time.time() - t0, cs["tb"], cs["the_tich"], (b["Qk"].sum())*1e3,
                 100*b["Qk"][1].sum()/max(b["Qk"].sum(), 1e-30)))
    if THIEU:
        print("  THIEU ket qua mon (bo qua): %s" % ", ".join(THIEU))
    cot_cs = [k for k, _, _ in MC.HANG_CHI_SO if k and k != "nong_mat"] + ["mat_hut_pct", "mat_day_pct"]
    os.makedirs(ra, exist_ok=True)
    np.savez_compressed(os.path.join(ra, "bando_mon.npz"), tk=np.array(TK), vai_tro=np.array(VT), X=np.array(X),
                        mon=np.array(BANG), Sa=np.array(SA), A_mat=np.array(AM), r_mep=r_mep, x_mep=x_mep,
                        cot_cs=np.array(cot_cs), cs=np.array([[c[k] for k in cot_cs] for c in CS]),
                        nong_mat=np.array([c["nong_mat"] for c in CS]), ssc=DIEU_KIEN_CHUAN["ssc"], cat=DIEU_KIEN_CHUAN["cat"], J=J_HOC)
    return os.path.join(ra, "bando_mon.npz")


# ------------------------------------------------------------------ BƯỚC 2: học PCA + GP
import mo_hinh_mon_v1 as MH                                         # noqa: E402  (dùng đúng hàm dự đoán của app để kiểm định)

MAU_DO = ["#fed4d0", "#f8aaa3", "#ef7e76", "#e34948", "#bc2f32", "#921d21", "#681013"]   # thang tuần tự của app (ban_do_nhiet_v2)
XANH, CAM, LUC = "#257de0", "#f47230", "#00b894"
MUC, MUC2, MO, LUOI = "#191919", "#52514e", "#898781", "#e6e6e6"


def tao_gp(n_bien, kernel=None, n_restarts=3):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    if kernel is None:
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))*Matern(length_scale=[0.5]*n_bien, length_scale_bounds=(0.03, 30.0), nu=2.5)
                  + WhiteKernel(1e-2, (1e-6, 2.0)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0, n_restarts_optimizer=n_restarts)


def hoc(X, B, Sa, A_mat, r_mep, x_mep, k, eps, n_restarts=3):
    """PCA trên log10(mòn + eps) + k GP; trả dict mô hình đúng định dạng mo_hinh_mon_v1 (chưa có c_sd, kiểm định)."""
    N = len(X)
    Y = np.log10(B.reshape(N, -1) + eps)
    tb = Y.mean(0)
    U, S, Vt = np.linalg.svd(Y - tb, full_matrices=False)
    k = min(k, N - 1)
    A = (U*S)[:, :k]
    Xn = np.column_stack([(X[:, i] - lo)/(hi - lo) for i, (_, lo, hi) in enumerate(BIEN)])
    gps = [tao_gp(len(BIEN), n_restarts=n_restarts).fit(Xn, A[:, i]) for i in range(k)]
    F = np.column_stack([np.ones(N), X[:, 1]])                       # diện tích mặt ~ a + b·(Ae/A0)
    he_so = np.array([np.linalg.lstsq(F, A_mat[:, s], rcond=None)[0] for s in range(2)])
    dt = Sa/np.maximum(Sa.sum((2, 3), keepdims=True), 1e-300)
    return {"loai": "ban_do_mon", "phien_ban": 1, "tb": tb, "V": Vt[:k], "gps": gps, "hinh": tuple(B.shape[1:]),
            "r_mep": np.asarray(r_mep), "x_mep": np.asarray(x_mep), "bien": list(BIEN), "eps": float(eps),
            "truong": "log10(mon + eps), mon [um/1000 h] o dieu kien chuan", "dt_tb": dt.mean(0), "dien_tich": {"he_so": he_so},
            "phuong_sai": (S**2/np.sum(S**2))[:k], "X": np.asarray(X, float)}


def chi_so_that(B, Sa, r_mep, x_mep):
    rc, xc = 0.5*(r_mep[1:] + r_mep[:-1]), 0.5*(x_mep[1:] + x_mep[:-1])
    return MH.chi_so_bang(B, Sa, rc, xc)


def kiem_dinh_nhom(X, B, Sa, A_mat, r_mep, x_mep, k, eps, nhom_thu, dieu_kien, n_restarts=2):
    """Học trên phần còn lại, thử trên từng nhóm trong nhom_thu (list mảng bool). Trả list (chỉ số thử, mô hình nhóm)."""
    out = []
    for te in nhom_thu:
        M = hoc(X[~te], B[~te], Sa[~te], A_mat[~te], r_mep, x_mep, k, eps, n_restarts)
        M["dieu_kien"] = dieu_kien
        out.append((np.flatnonzero(te), M))
    return out


def danh_gia(ds_nhom, X, B, Sa, r_mep, x_mep, san_gop=None, sd_o=None, c_sd=1.0):
    """dự đoán các ca bị bỏ ra bằng mô hình nhóm -> (P chỉ số dự đoán + khoảng 95 %, T chỉ số thật, phần dư từng ô (log10),
    σ từng ô (log10), bảng dự đoán). san_gop, sd_o, c_sd: độ bất định thêm vào (None = chỉ σ của GP)."""
    N = len(X)
    T = chi_so_that(B, Sa, r_mep, x_mep)
    P = {k: np.full(N, np.nan) for k in list(MH.CHI_SO_GOP) + [k + h for k in MH.CHI_SO_GOP for h in ("_lo", "_hi")]}
    Rd, Sd, BP = np.full(B.reshape(N, -1).shape, np.nan), np.full(B.reshape(N, -1).shape, np.nan), np.full(B.shape, np.nan)
    for idx, M in ds_nhom:
        M.update(san_gop=san_gop, sd_o=0.0 if sd_o is None else sd_o, c_sd=c_sd)
        cs = MH.chi_so_du_doan(M, X[idx], kem_khoang=True)
        for kk, v in cs.items():
            P[kk][idx] = v
        mu, sd = MH.du_doan_log(M, X[idx])
        Yp = M["tb"] + mu @ M["V"]
        Sd[idx] = MH.sd_o_log(M, sd)
        Rd[idx] = np.log10(B[idx].reshape(len(idx), -1) + M["eps"]) - Yp
        BP[idx] = MH.tu_log(M, Yp).reshape((len(idx),) + B.shape[1:])
    return P, T, Rd, Sd, BP


def sai_so(P, T, chon=None):
    """sai số các chỉ số gộp: % (trung bình nhân) cho tb / thể tích / điểm nóng, điểm % (RMSE) cho các phần."""
    chon = np.ones(len(T["tb"]), bool) if chon is None else chon
    out = {}
    for k in ("tb", "the_tich", "nong"):
        e = np.log(P[k][chon]/T[k][chon])
        out[k] = float(100*(np.exp(np.sqrt(np.mean(e**2))) - 1))
    for k in ("day_pct", "mep_dan_pct", "mui_pct"):
        out[k] = float(np.sqrt(np.mean((P[k][chon] - T[k][chon])**2)))
    for k in MH.CHI_SO_GOP:
        if not np.isnan(P[k + "_lo"][chon]).any():
            out[k + "_phu"] = float(np.mean((T[k][chon] >= P[k + "_lo"][chon]) & (T[k][chon] <= P[k + "_hi"][chon]))*100)
    return out


def ve_kiem_dinh(duong, tk, vt, B, BP_loo, T, P, r_mep, x_mep, chon_ve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list("do", MAU_DO)
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": LUOI, "axes.labelcolor": MUC2, "xtick.color": MUC2, "ytick.color": MUC2})
    n = len(chon_ve)
    fig = plt.figure(figsize=(11, 2.5*n + 3.4), layout="constrained")
    sf = fig.subfigures(2, 1, height_ratios=[3.4, 2.5*n])
    # (1) thể tích mòn: CFD vs dự đoán bỏ-một-thiết-kế, cùng một trục
    ax = sf[0].subplots(1, 2)
    for a, k, nhan in ((ax[0], "the_tich", "thể tích mòn [mm³/1000 h]"), (ax[1], "mep_dan_pct", "phần mòn ở mép dẫn x/c < 0,1 [%]")):
        lo, hi = min(T[k].min(), P[k + "_lo"].min()), max(T[k].max(), P[k + "_hi"].max())
        pad = 0.06*(hi - lo)
        a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MO, lw=1, zorder=1)
        mau = np.where(vt == "kiem tra", CAM, XANH)
        a.errorbar(T[k], P[k], yerr=[P[k] - P[k + "_lo"], P[k + "_hi"] - P[k]], fmt="none", ecolor=LUOI, elinewidth=2, zorder=2)
        a.scatter(T[k], P[k], s=36, c=mau, edgecolors="white", linewidths=1.5, zorder=3)
        for i in range(len(tk)):
            if vt[i] == "kiem tra" or vt[i] == "da co" or i in (int(np.argmax(T[k])), int(np.argmin(T[k]))):
                a.annotate(tk[i].split(":")[-1], (T[k][i], P[k][i]), xytext=(5, -9), textcoords="offset points", fontsize=7,
                           color=MUC2)
        a.set_xlabel("CFD — " + nhan)
        a.set_ylabel("dự đoán (bỏ-một-thiết-kế)")
        a.grid(color=LUOI, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].scatter([], [], s=36, c=XANH, label="học (da co / hoc)")
    ax[0].scatter([], [], s=36, c=CAM, label="kiểm tra")
    ax[0].legend(frameon=False, loc="upper left")
    sf[0].suptitle("Kiểm định bỏ-một-thiết-kế — vạch xám: khoảng 95 % của mô hình", fontsize=9.5, color=MUC)
    # (2) bản đồ CFD | dự đoán cho vài thiết kế, CÙNG thang log
    vmax = float(np.nanpercentile(B[chon_ve], 99.5))
    chuan = LogNorm(vmin=vmax*1e-3, vmax=vmax)
    ax = sf[1].subplots(n, 4, sharex=True, sharey=True, squeeze=False)
    for h, i in enumerate(chon_ve):
        for c, (bang, mat, ten) in enumerate(((B[i], 0, "CFD · mặt hút"), (BP_loo[i], 0, "dự đoán · mặt hút"),
                                              (B[i], 1, "CFD · mặt đẩy"), (BP_loo[i], 1, "dự đoán · mặt đẩy"))):
            a = ax[h, c]
            pm = a.pcolormesh(x_mep, r_mep, np.maximum(bang[mat], vmax*1e-3), cmap=cmap, norm=chuan, shading="flat", rasterized=True)
            a.set_xscale("function", functions=(np.sqrt, np.square))     # thang căn: dải mép dẫn (nơi mòn nhiều nhất) đủ rộng
            a.set_xticks([0, 0.02, 0.1, 0.3, 0.6, 1.0])
            a.set_title("%s — %s" % (tk[i], ten), fontsize=8, color=MUC, loc="left")
            for s in a.spines.values():
                s.set_visible(False)
            if c == 0:
                a.set_ylabel("r/R")
            if h == n - 1:
                a.set_xlabel("x/c (0 = mép dẫn, thang căn)")
    cb = sf[1].colorbar(pm, ax=ax, shrink=0.8, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("tốc độ mòn [µm/1000 h] (SSC 200 mg/L, cát 0,15) — thang log")
    fig.savefig(duong, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Mo hinh ban do mai mon (PCA + GP) hoc tu cac lan tha hat CFD.")
    ap.add_argument("--dulieu", default=os.path.join(GOC_DU_LIEU, "thu_tong_v23_gfb", "da_loc", "dulieu_dai_dien.csv"))
    ap.add_argument("--hang_doi", default=os.path.join(GOC_DU_LIEU, "queue_results", "gfc"))
    ap.add_argument("--ra", default=os.path.join(GOC_DU_LIEU, "bando_mon"))
    ap.add_argument("--k", type=int, default=3, help="so thanh phan PCA (kiem dinh: k >= 2 la het giam sai so)")
    ap.add_argument("--eps", type=float, default=1.0, help="hang so trong log10(mon + eps) [um/1000 h]")
    ap.add_argument("--tham_chieu", default="TL-74", help="thiet ke de app lay ti so mon")
    ap.add_argument("--lam_lai", action="store_true", help="doc lai CFD du da co bando_mon.npz")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")                                # ConvergenceWarning của GP: ℓ chạm cận = biến không ảnh hưởng
    npz = os.path.join(a.ra, "bando_mon.npz")
    if a.lam_lai or not os.path.exists(npz):
        print("BUOC 1: doc ket qua mon CFD (%s)" % a.hang_doi)
        tao_bo_du_lieu(a.dulieu, a.hang_doi, a.ra)
    d = np.load(npz, allow_pickle=False)
    tk, vt, X, B, Sa, A_mat = d["tk"].astype(str), d["vai_tro"].astype(str), d["X"], d["mon"], d["Sa"], d["A_mat"]
    r_mep, x_mep = d["r_mep"], d["x_mep"]
    N = len(X)
    cs_cfd = {k: d["cs"][:, i] for i, k in enumerate(d["cot_cs"].astype(str))}
    dk = dict(ssc=float(d["ssc"]), cat=float(d["cat"]), J=float(d["J"]), p_run=1e9, dp=1e-4, rho_p=2650.0, n=10.0, D=0.3048, Z=4)
    out = os.path.join(a.ra, "ket_qua")
    os.makedirs(out, exist_ok=True)
    L = ["Du lieu: %d thiet ke (J = %g, hat %g um, SSC %g mg/L, ti le cat %g) | bang 2 mat x %d x %d o | eps %g um/1000h | k = %d"
         % (N, dk["J"], dk["dp"]*1e6, dk["ssc"], dk["cat"], B.shape[2], B.shape[3], a.eps, a.k)]
    t0 = time.time()
    # (a) bỏ-một-thiết-kế: chọn c_sd (σ từng ô) rồi đánh giá khoảng 95 % của các chỉ số gộp
    loo = kiem_dinh_nhom(X, B, Sa, A_mat, r_mep, x_mep, a.k, a.eps, [np.arange(N) == i for i in range(N)], dk)
    P1, T, Rd, Sd, _ = danh_gia(loo, X, B, Sa, r_mep, x_mep)
    sd_o = np.sqrt(np.maximum((Rd**2 - Sd**2).mean(0), 0.0))         # phần sai số từng ô mà σ của GP không giải thích
    S_tong = np.sqrt(Sd**2 + sd_o**2)
    c_sd = float(max(1.0, np.quantile(np.abs(Rd)/np.maximum(S_tong, 1e-12), 0.95)/2.0))   # để ±2σ từng ô ≈ 95 %
    san_gop = MH.san_sai_so(P1, T)                                   # sàn sai số của từng chỉ số gộp
    P, T, Rd2, Sd2, BP = danh_gia(loo, X, B, Sa, r_mep, x_mep, san_gop, sd_o, c_sd)
    phu_o = float(np.mean(np.abs(Rd2) <= 2*Sd2)*100)
    e_loo = sai_so(P, T)
    # mốc: dự đoán = trung bình log của các thiết kế còn lại
    Y = np.log10(B.reshape(N, -1) + a.eps)
    moc = np.array([Y[np.arange(N) != i].mean(0) for i in range(N)])
    dt_tb_all = (Sa/np.maximum(Sa.sum((2, 3), keepdims=True), 1e-300)).mean(0)
    he_so_all = np.array([np.linalg.lstsq(np.column_stack([np.ones(N), X[:, 1]]), A_mat[:, s], rcond=None)[0] for s in range(2)])
    A_o = dt_tb_all[None]*(he_so_all[:, 0][None] + X[:, [1]]*he_so_all[:, 1][None])[:, :, None, None]
    rc, xc = 0.5*(r_mep[1:] + r_mep[:-1]), 0.5*(x_mep[1:] + x_mep[:-1])
    Pm = MH.chi_so_bang(np.maximum(10**moc - a.eps, 0).reshape(B.shape), A_o, rc, xc)
    e_moc = sai_so({**Pm, **{k + h: np.full(N, np.nan) for k in MH.CHI_SO_GOP for h in ("_lo", "_hi")}}, T)
    # (b) theo vai trò: học "da co" + "hoc", thử "kiem tra"
    thu = np.isin(vt, ["kiem tra"])
    e_vt, Pv = None, None
    if thu.any() and (~thu).sum() >= 6:
        nhom = kiem_dinh_nhom(X, B, Sa, A_mat, r_mep, x_mep, a.k, a.eps, [thu], dk)
        Pv, _, _, _, _ = danh_gia(nhom, X, B, Sa, r_mep, x_mep, san_gop, sd_o, c_sd)
        e_vt = sai_so(Pv, T, thu)
    # (c) số thành phần
    e_k = []
    for kk in (1, 2, 3, 4, 6):
        if kk == a.k:
            e_k.append((kk, e_loo["the_tich"], e_loo["mep_dan_pct"]))
            continue
        Pk, Tk, _, _, _ = danh_gia(kiem_dinh_nhom(X, B, Sa, A_mat, r_mep, x_mep, kk, a.eps, [np.arange(N) == i for i in range(N)], dk, 1),
                                   X, B, Sa, r_mep, x_mep)
        ek = sai_so(Pk, Tk)
        e_k.append((kk, ek["the_tich"], ek["mep_dan_pct"]))
    print("  kiem dinh: %.0f s" % (time.time() - t0))
    # mô hình cuối: học trên tất cả
    M = hoc(X, B, Sa, A_mat, r_mep, x_mep, a.k, a.eps, n_restarts=5)
    M.update(dieu_kien=dk, c_sd=c_sd, sd_o=sd_o, san_gop=san_gop, thiet_ke=[str(s) for s in tk], vai_tro=[str(s) for s in vt])
    i_tc = [i for i, s in enumerate(tk) if s == a.tham_chieu]
    if i_tc:
        i = i_tc[0]
        M["tham_chieu"] = {"ten": a.tham_chieu, "x": X[i].copy(),
                           "cfd": {k: float(v[i]) for k, v in T.items()},
                           "cfd_so_sanh": {k: float(v[i]) for k, v in cs_cfd.items()}}
    M["kiem_dinh"] = {"loo": e_loo, "theo_vai_tro": e_vt, "moc": e_moc, "so_thiet_ke": N, "k_quet": e_k}
    with open(os.path.join(out, "mo_hinh_mon.pkl"), "wb") as f:
        pickle.dump(M, f)
    # báo cáo
    def dong_sai(ten, e):
        return ("  %-34s TB %5.1f %% | the tich %5.1f %% | diem nong %5.1f %% | mat day %4.1f | mep dan %4.1f | mui %4.1f (diem %%)"
                % (ten, e["tb"], e["the_tich"], e["nong"], e["day_pct"], e["mep_dan_pct"], e["mui_pct"]))
    R = ["\n=== PCA ===\n  phuong sai giu lai: " + ", ".join("%.1f %%" % (v*100) for v in np.cumsum(M["phuong_sai"])),
         "  dien tich mat (ca %d canh) = a + b*Ae/A0: hut %.4f + %.4f*ear | day %.4f + %.4f*ear [m2]"
         % (dk["Z"], *M["dien_tich"]["he_so"][0], *M["dien_tich"]["he_so"][1]),
         "\n=== Sai so chi so gop (TB = the tich / dien tich; %% = trung binh nhan; phan = RMSE diem %%) ===",
         dong_sai("moc: TB log cac thiet ke khac", e_moc),
         dong_sai("PCA + GP, bo-mot-thiet-ke", e_loo)]
    if e_vt:
        R.append(dong_sai("PCA + GP, hoc 'da co'+'hoc' -> 'kiem tra'", e_vt))
    R.append("  khoang 95 %% chi so gop (Monte Carlo tren he so PCA + san sai so %s) chua gia tri CFD: "
             % ", ".join("%s %.3g" % kv for kv in san_gop.items()) + ", ".join(
                 "%s %.0f %%" % (k, e_loo[k + "_phu"]) for k in MH.CHI_SO_GOP if k + "_phu" in e_loo))
    if e_vt:
        R.append("  ... tren 3 thiet ke 'kiem tra': " + ", ".join("%s %.0f %%" % (k, e_vt[k + "_phu"]) for k in MH.CHI_SO_GOP
                                                                if k + "_phu" in e_vt))
    R.append("  dai +-2 sigma tung o cua ban do: sqrt(sigma GP^2 + san^2) x%.2f (san TB %.3f log10) -> %.0f %% o chua CFD"
             % (c_sd, float(sd_o.mean()), phu_o))
    R.append("  theo so thanh phan (bo-mot-thiet-ke): " + ", ".join("k=%d: the tich %.1f %%, mep dan %.1f" % x for x in e_k))
    R.append("  (diem nong = o lon nhat, CHUA HOI TU theo so hat — chi bao, khong dung de chon mo hinh)")
    R.append("\n=== Tung thiet ke (bo-mot-thiet-ke) ===")
    R.append("  %-16s %-9s %9s %9s %7s | %9s %9s | %6s %6s | %6s %6s" % ("thiet ke", "vai tro", "V CFD", "V GP", "+-", "TB CFD", "TB GP",
                                                                           "LE CFD", "LE GP", "day CFD", "day GP"))
    for i in range(N):
        R.append("  %-16s %-9s %9.0f %9.0f %7.0f | %9.2f %9.2f | %6.1f %6.1f | %6.1f %6.1f"
                 % (tk[i], vt[i], T["the_tich"][i], P["the_tich"][i], 0.5*(P["the_tich_hi"][i] - P["the_tich_lo"][i]),
                    T["tb"][i], P["tb"][i], T["mep_dan_pct"][i], P["mep_dan_pct"][i], T["day_pct"][i], P["day_pct"][i]))
    if i_tc:
        R.append("\nTham chieu cho ti so trong app: %s (x = %s)" % (a.tham_chieu, ", ".join("%g" % v for v in X[i_tc[0]])))
    print("\n".join(L + R))
    with open(os.path.join(out, "bao_cao_mon.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L + R) + "\n")
    with open(os.path.join(out, "kiem_dinh_mon.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cot = list(MH.CHI_SO_GOP)
        w.writerow(["thiet_ke", "vai_tro"] + [b[0] for b in BIEN] + [c + "_cfd" for c in cot] + [c + "_gp" for c in cot]
                   + [c + "_gp_lo" for c in cot] + [c + "_gp_hi" for c in cot])
        for i in range(N):
            w.writerow([tk[i], vt[i]] + ["%g" % v for v in X[i]] + ["%.4g" % T[c][i] for c in cot] + ["%.4g" % P[c][i] for c in cot]
                       + ["%.4g" % P[c + "_lo"][i] for c in cot] + ["%.4g" % P[c + "_hi"][i] for c in cot])
    chon = [i for i in range(N) if vt[i] == "kiem tra"] or list(range(min(3, N)))
    if i_tc:
        chon = [i_tc[0]] + [i for i in chon if i != i_tc[0]]
    ve_kiem_dinh(os.path.join(out, "kiem_dinh_mon.png"), tk, vt, B, BP, T, P, r_mep, x_mep, chon)
    print("\nDa luu: %s\\{mo_hinh_mon.pkl, bao_cao_mon.txt, kiem_dinh_mon.csv, kiem_dinh_mon.png}" % out)


if __name__ == "__main__":
    main()
