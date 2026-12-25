# -*- coding: utf-8 -*-
"""
mon_cfd_v1.py — ĐỌC KẾT QUẢ CFD MÀI MÒN (OpenFOAM, mô hình ParticleErosion) cho app: quy đổi ra tốc độ mòn thật
[µm/1000 h] và tính các chỉ số so sánh, GIỐNG HỆT so_sanh_mon_v2.py (đã kiểm tra khớp bang_mon.csv của 14 thiết kế gfc).

Một lần thả hạt = thư mục <việc>/erosion/<mã lần thả>/ chứa
    run_info_*.json                          (cỡ hạt, số hạt, thời gian thả, lưu lượng nước qua đĩa thả q_w, ...)
    postProcessing/surfBlade*/<t>/patch.vtk  (mỗi cánh một file; CELL_DATA: <cloud>:Q = thể tích mòn cộng dồn [m³], p)
    postProcessing/lagrangian/*/impacts/*/Blade*.post   (mỗi dòng một va chạm — chỉ để đếm)
Quy đổi (như so_sanh_mon_v2):
    C_sim = N·m_hạt / (Q_nước · t_thả)                      nồng độ cát tương đương của lần chạy
    tốc độ mòn = (Q / diện tích) / t_thả × (SSC·tỉ lệ cát / C_sim) [× p_chạy / p_vật liệu]
Mặt hút = nhóm pháp tuyến (n_z > 0 hay không) có áp suất trung bình thấp hơn. Mép dẫn = phía có áp suất dừng (bỏ phiếu theo
60 dải bán kính, chỉ dải 0,3–0,9), ép tay được bằng omega_sign. s = vị trí theo góc trong dải bán kính (0 = mép dẫn).
Tốc độ mòn hiển thị = trung bình theo ô (s, r/R) 20 × 32 của từng mặt (ổn định, ít nhiễu; ô quá nhỏ bỏ qua).

Dùng:
    from mon_cfd_v1 import doc_lan_chay, phan_tich
    kq = phan_tich(doc_lan_chay(thu_muc), ssc=200, cat=0.15)     # kq["chi_so"], kq["rate"], kq["k"], kq["cach"]
    luoi = luoi_3d(kq["G"], kq["rate"])                             # pyvista PolyData, cell data "mon" [µm/1000 h]
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import glob
import json
import math
import os

import numpy as np

D_MO_HINH = 0.3048                  # đường kính chân vịt của case CFD mô hình [m]
SSC_MD, CAT_MD = 200.0, 0.15        # phù sa [mg/L], tỉ lệ cát — mặc định của so_sanh_mon_v2
O_MD = (20, 32)                     # số ô (s, r/R) khi gộp
R99_CANH_BAO = 0.85


# ------------------------------------------------------------------ đọc VTK legacy ASCII (POLYDATA) của OpenFOAM
def doc_vtk(duong_dan):
    """-> (điểm (n,3), danh sách đa giác (mảng chỉ số), {tên: (khu, mảng)}) — cùng kết quả với read_vtk của so_sanh_mon_v2,
    nhưng đọc nguyên file một lần rồi chuyển số bằng numpy (nhanh hơn nhiều, nhất là qua \\\\wsl.localhost)."""
    with open(duong_dan, "rb") as f:
        b = f.read()
    if b"BINARY" in b[:b.find(b"DATASET") + 8]:
        raise ValueError(tr("%s là VTK nhị phân — cần file ASCII (foamToVTK / surfaces mặc định)") % os.path.basename(duong_dan))
    tok = b.split()
    i, pts, polys, data, khu, so_o = 0, None, [], {}, None, 0
    while i < len(tok):
        t = tok[i]
        if t == b"POINTS":
            n = int(tok[i + 1])
            pts = np.array(tok[i + 3:i + 3 + 3*n], dtype=float).reshape(n, 3)
            i += 3 + 3*n
        elif t == b"POLYGONS":
            n, size = int(tok[i + 1]), int(tok[i + 2])
            a = np.array(tok[i + 3:i + 3 + size], dtype=np.int64)
            j = 0
            for _ in range(n):
                m = int(a[j])
                polys.append(a[j + 1:j + 1 + m])
                j += 1 + m
            i += 3 + size
        elif t in (b"CELL_DATA", b"POINT_DATA"):
            khu, so_o = t.decode(), int(tok[i + 1])
            i += 2
        elif t == b"FIELD":
            nf = int(tok[i + 2])
            i += 3
            for _ in range(nf):
                ten, nc, nt = tok[i].decode(), int(tok[i + 1]), int(tok[i + 2])
                i += 4
                data[ten] = (khu, np.array(tok[i:i + nc*nt], dtype=float).reshape(nt, nc).squeeze())
                i += nc*nt
        elif t == b"SCALARS":
            ten = tok[i + 1].decode()
            i += 3
            if tok[i] == b"LOOKUP_TABLE":
                i += 2
            data[ten] = (khu, np.array(tok[i:i + so_o], dtype=float))
            i += so_o
        else:
            i += 1
    if pts is None or not polys:
        raise ValueError(tr("%s không có lưới bề mặt (POINTS / POLYGONS)") % os.path.basename(duong_dan))
    return pts, polys, data


def _tam_giac_quat(polys, lech=0):
    """đa giác -> tam giác quạt (p0, pk, pk+1) đúng thứ tự của so_sanh_mon_v2; trả (T, chỉ số đa giác của từng tam giác)."""
    so = np.fromiter((len(p) for p in polys), dtype=np.int64, count=len(polys))
    T = np.empty((int((so - 2).sum()), 3), dtype=np.int64)
    fidx = np.repeat(np.arange(len(polys)), so - 2)
    dau = np.r_[0, np.cumsum(so - 2)[:-1]]
    for m in np.unique(so):                         # gom đa giác cùng số đỉnh -> làm một lượt
        chon = np.flatnonzero(so == m)
        V = np.array([polys[c] for c in chon]) + lech
        for k in range(1, m - 1):
            T[dau[chon] + k - 1] = np.column_stack([V[:, 0], V[:, k], V[:, k + 1]])
    return T, fidx


def thu_muc_lan_chay(duong_dan):
    """Chấp nhận: thư mục lần thả (có run_info_*.json), thư mục erosion/ của một việc, hoặc thư mục việc. -> thư mục lần thả."""
    d = os.path.normpath(duong_dan)
    if glob.glob(os.path.join(d, "run_info_*.json")):
        return d
    for goc in (d, os.path.join(d, "erosion")):
        ds = sorted(x for x in glob.glob(os.path.join(goc, "*")) if glob.glob(os.path.join(x, "run_info_*.json")))
        if ds:
            return ds[-1]
    raise ValueError(tr("không thấy run_info_*.json trong %s (hay trong erosion/<mã lần thả>/ của nó)") % d)


def doc_lan_chay(duong_dan, D=D_MO_HINH, omega_sign=None, dem_va_cham=True):
    """Port của doc_lan_chay (so_sanh_mon_v2). Trả dict G: Q, p, A, nz, r (r/R), th, c, P, T, fidx, poly_dau (đỉnh đầu
    từng đa giác trong P), hut, u, s, le_info, nimp, info, nblade, R, thu_muc, ten."""
    d = thu_muc_lan_chay(duong_dan)
    info = sorted(glob.glob(os.path.join(d, "run_info_*.json")))
    with open(info[0], "rb") as f:
        inf = json.loads(f.read().decode("utf-8"))
    files = sorted(glob.glob(os.path.join(d, "postProcessing", "surfBlade*", "*", "patch.vtk")))
    if not files:
        raise ValueError(tr("thiếu postProcessing/surfBlade*/<t>/patch.vtk trong %s") % d)
    R = D/2.0
    P, T, FI, POLY, F = [], [], [], [], {k: [] for k in ("Q", "p", "A", "nz", "r", "th", "c")}
    lech = so_o = 0
    for f in files:
        pts, polys, data = doc_vtk(f)
        qk = [k for k in data if k.endswith("Q")]
        if not qk or "p" not in data:
            raise ValueError(tr("%s: thiếu trường Q hoặc p") % f)
        Tb, fidx = _tam_giac_quat(polys)
        v = pts[Tb]
        nA = 0.5*np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        nA = np.column_stack([np.bincount(fidx, nA[:, j], len(polys)) for j in range(3)])
        A = np.linalg.norm(nA, axis=1)
        nz = nA[:, 2]/np.maximum(A, 1e-30)
        c = np.array([pts[p].mean(0) for p in polys])
        def tf(key):
            khu, gt = data[key]
            return gt if khu == "CELL_DATA" else np.array([gt[p].mean() for p in polys])
        th = np.arctan2(c[:, 1], c[:, 0])
        mid = math.atan2((np.sin(th)*A).sum(), (np.cos(th)*A).sum())
        t2 = th - mid
        F["Q"].append(tf(qk[0])); F["p"].append(tf("p")); F["A"].append(A); F["nz"].append(nz)
        F["r"].append(np.hypot(c[:, 0], c[:, 1])/R); F["th"].append(np.arctan2(np.sin(t2), np.cos(t2))); F["c"].append(c)
        P.append(pts); T.append(Tb + lech); FI.append(fidx + so_o); POLY.extend(p + lech for p in polys)
        lech += len(pts); so_o += len(polys)
    G = {k: np.concatenate(v) for k, v in F.items()}
    G.update(P=np.vstack(P), T=np.vstack(T), fidx=np.concatenate(FI), polys=POLY, info=inf, nblade=len(files), R=R,
             thu_muc=d, ten=_ten_viec(d), truong_Q=qk[0],
             so_diem=[len(x) for x in P], so_da_giac=[len(x) for x in F["A"]])          # để tách lại từng cánh
    # mặt hút = nhóm pháp tuyến có áp suất trung bình thấp hơn
    g1 = G["nz"] > 0
    m1 = (G["p"][g1]*G["A"][g1]).sum()/G["A"][g1].sum()
    m2 = (G["p"][~g1]*G["A"][~g1]).sum()/G["A"][~g1].sum()
    G["hut"] = g1 if m1 < m2 else ~g1
    # toạ độ dây cung theo góc trong từng dải bán kính + bỏ phiếu mép dẫn theo áp suất dừng
    G["u"] = np.zeros_like(G["r"])
    mep = np.linspace(G["r"].min(), G["r"].max() + 1e-9, 61)
    phieu = [0, 0]
    for lo, hi in zip(mep[:-1], mep[1:]):
        m = (G["r"] >= lo) & (G["r"] < hi)
        if m.sum() < 4:
            continue
        t = G["th"][m]
        tmin, tmax = t.min(), t.max()
        u = (t - tmin)/(tmax - tmin) if tmax > tmin else np.zeros_like(t)
        G["u"][m] = u
        if 0.3 <= 0.5*(lo + hi) <= 0.9:
            pa, pb = G["p"][m][u < 0.06], G["p"][m][u > 0.94]
            if len(pa) >= 3 and len(pb) >= 3:
                phieu[0 if np.percentile(pa, 90) > np.percentile(pb, 90) else 1] += 1
    G["phieu"] = phieu
    dat_chieu(G, omega_sign)
    G["nimp"] = dem_so_va_cham(d) if dem_va_cham else 0
    G["R_do"] = float(np.hypot(G["P"][:, 0], G["P"][:, 1]).max())
    return G


def dat_chieu(G, omega_sign=None):
    """Chọn mép dẫn: theo phiếu áp suất dừng (omega_sign None) hoặc ép tay (−1: mép dẫn ở phía góc θ nhỏ, +1: phía θ lớn).
    Đặt lại G["s"] và câu giải thích G["le_info"] — đổi chiều không cần đọc lại file."""
    phieu = G["phieu"]
    tu_dong = phieu[0] >= phieu[1]
    le_min = tu_dong if omega_sign is None else (omega_sign < 0)
    G["s"] = G["u"] if le_min else 1.0 - G["u"]
    G["le_min"], G["omega_ep"] = le_min, omega_sign
    G["le_info"] = tr("mép dẫn = phía góc θ %s (chân vịt quay %s khi nhìn từ phía sau); áp suất dừng xác nhận ở %d/%d dải bán kính%s") % (
        tr("nhỏ") if le_min else tr("lớn"), tr("theo chiều kim đồng hồ") if le_min else tr("ngược chiều kim đồng hồ"),
        phieu[0] if le_min else phieu[1], sum(phieu), "" if omega_sign is None else tr(" (ép tay)"))
    G["nguoc_ap_suat"] = omega_sign is not None and le_min != tu_dong
    if G["nguoc_ap_suat"]:
        G["le_info"] += tr(" — CẢNH BÁO: NGƯỢC với áp suất dừng")
    return G


def dem_so_va_cham(d):
    n = 0
    for f in glob.glob(os.path.join(d, "postProcessing", "lagrangian", "*", "impacts", "*", "Blade*.post")):
        with open(f, "rb") as h:
            n += sum(1 for l in h.read().splitlines() if l.strip() and not l.startswith(b"#"))
    return n


def _ten_viec(d):
    """…/<hàng đợi>/<việc>/erosion/<mã> -> '<việc>'"""
    p = os.path.normpath(d).split(os.sep)
    return p[-3] if len(p) >= 3 and p[-2] == "erosion" else os.path.basename(os.path.normpath(d))


# ------------------------------------------------------------------ quy đổi + chỉ số (port nguyên văn so_sanh_mon_v2)
def he_so_quy_doi(inf, R, ssc=SSC_MD, cat=CAT_MD, p_mat=None):
    """-> (C_sim [kg/m³], k: độ sâu [m] -> µm/1000 h, câu mô tả cách quy đổi)"""
    m_p = inf["rho_p"]*math.pi*inf["dp"]**3/6
    if inf.get("q_w") and str(inf.get("cach_tha", "")).startswith("theo_vz"):
        Q_w = float(inf["q_w"])
        cach = tr("theo lưu lượng nước đo được qua đĩa thả (%.3g L/s)") % (Q_w*1e3)
    else:
        A_inj = math.pi*((inf.get("rmax", 1.0)*R)**2 - (inf["rmin"]*R)**2)
        Q_w = A_inj*inf["uz"]
        cach = tr("giả định nước qua đĩa thả với vận tốc Va — ở J nhỏ nước bị hút nhanh hơn nên tốc độ mòn bị ước lượng THẤP")
    C_sim = inf["n_particles"]*m_p/(Q_w*inf["t_inj"])
    pfac = (inf.get("p_run", 1e9)/p_mat) if p_mat else 1.0
    return C_sim, (ssc*cat*1e-3/C_sim)*pfac/inf["t_inj"]*1e6*1000*3600, cach


def ban_do_o(G, k, bins=O_MD):
    """gộp theo ô (s, r/R) có trọng số diện tích cho từng mặt -> tốc độ mòn mỗi mặt lưới."""
    sb = np.linspace(0, 1, bins[0] + 1)
    rb = np.linspace(max(0.2, G["r"].min()), 1.0, bins[1] + 1)
    rate, grid = np.zeros(len(G["A"])), {}
    for ten, m in (("hut", G["hut"]), ("day", ~G["hut"])):
        Qb, _, _ = np.histogram2d(G["s"][m], G["r"][m], [sb, rb], weights=G["Q"][m])
        Ab, _, _ = np.histogram2d(G["s"][m], G["r"][m], [sb, rb], weights=G["A"][m])
        ok = Ab > 0.3*np.median(Ab[Ab > 0])
        dep = np.where(ok, Qb/np.maximum(Ab, 1e-30), 0.0)
        i = np.clip(np.digitize(G["s"][m], sb) - 1, 0, bins[0] - 1)
        j = np.clip(np.digitize(G["r"][m], rb) - 1, 0, bins[1] - 1)
        rate[m] = dep[i, j]*k
        grid[ten] = (dep*k, ok, sb, rb)
    return rate, grid


def chi_so(G, rate, grid, k):
    tot = G["Q"].sum() or 1e-30
    A, hut = G["A"], G["hut"]
    out = dict(tb=float((rate*A).sum()/A.sum()))
    best = (-1, None)
    for ten, (Z, ok, sb, rb) in grid.items():
        if ok.any() and Z[ok].max() > best[0]:
            i, j = np.unravel_index(np.argmax(np.where(ok, Z, -1)), Z.shape)
            best = (float(Z[i, j]), (ten, 0.5*(sb[i] + sb[i + 1]), 0.5*(rb[j] + rb[j + 1])))
    out["nong"] = best[0]
    out["nong_mat"], out["nong_s"], out["nong_r"] = best[1] if best[1] else ("-", float("nan"), float("nan"))
    out["the_tich"] = float(G["Q"].sum()*k*1e3)                       # mm³ / 1000 h (cỡ mô hình)
    o = np.argsort(G["r"])
    cq = np.cumsum(G["Q"][o])/tot
    out["r99"] = float(G["r"][o][min(int(np.searchsorted(cq, 0.99)), len(o) - 1)])
    out["mep_thoat_pct"] = float(100*G["Q"][G["s"] > 0.9].sum()/tot)
    out["mat_hut_pct"] = float(100*G["Q"][hut].sum()/tot)
    out["mat_day_pct"] = 100 - out["mat_hut_pct"]
    out["mep_dan_pct"] = float(100*G["Q"][G["s"] < 0.1].sum()/tot)
    out["mui_pct"] = float(100*G["Q"][G["r"] > 0.9].sum()/tot)
    out["dien_tich_mon_pct"] = float(100*A[G["Q"] > 0].sum()/A.sum())
    out["va_cham_pct"] = float(100*G["nimp"]/G["info"]["n_particles"]) if G["nimp"] else float("nan")
    return out


def phan_tich(G, ssc=SSC_MD, cat=CAT_MD, p_mat=None, bins=O_MD):
    """Quy đổi + bản đồ ô + chỉ số cho một lần chạy đã đọc. p_mat [Pa] (None = như lúc chạy)."""
    C_sim, k, cach = he_so_quy_doi(G["info"], G["R"], ssc, cat, p_mat)
    rate, grid = ban_do_o(G, k, bins)
    cs = chi_so(G, rate, grid, k)
    canh_bao = []
    if cs["r99"] < R99_CANH_BAO:
        canh_bao.append(tr("99 %% thể tích mòn nằm trong r/R ≤ %.2f: hạt CHƯA TỚI phần ngoài của cánh — nên chạy lại với đĩa thả rộng hơn.")
                        % cs["r99"])
    if abs(G["R_do"]/G["R"] - 1) > 0.02:
        canh_bao.append(tr("bán kính cánh trong file %.4g m khác D/2 = %.4g m: r/R có thể lệch.") % (G["R_do"], G["R"]))
    return dict(G=G, rate=rate, grid=grid, chi_so=cs, k=k, C_sim=C_sim, cach=cach, canh_bao=canh_bao,
                ssc=ssc, cat=cat, p_mat=p_mat)


def luoi_3d(G, rate, ten="mon"):
    """Bề mặt các cánh CFD (đa giác gốc, đơn vị m) + cell data <ten> = tốc độ mòn [µm/1000 h] của từng mặt lưới."""
    import pyvista as pv
    faces = np.concatenate([np.r_[len(p), p] for p in G["polys"]]).astype(np.int64)
    luoi = pv.PolyData(G["P"], faces)
    luoi.cell_data[ten] = np.asarray(rate, float)
    return luoi


# bảng chỉ số: (khoá, nhãn, định dạng) — khoá None = dòng mặt hút / mặt đẩy
HANG_CHI_SO = (("tb", tr("Tốc độ mòn trung bình trên cánh [µm/1000 h]"), "%.3g"),
               ("nong", tr("Điểm nóng (ô lớn nhất) [µm/1000 h]"), "%.3g"),
               ("the_tich", tr("Tổng thể tích mòn [mm³/1000 h]"), "%.3g"),
               ("nong_mat", tr("Vị trí điểm nóng: mặt"), "%s"),
               ("nong_r", "   r/R", "%.2f"),
               ("nong_s", tr("   s (0 = mép dẫn)"), "%.2f"),
               (None, tr("Phần mòn ở mặt hút / mặt đẩy [%]"), None),
               ("mep_dan_pct", tr("Phần mòn ở mép dẫn (s < 0,1) [%]"), "%.1f"),
               ("mep_thoat_pct", tr("Phần mòn ở mép thoát (s > 0,9) [%]"), "%.1f"),
               ("mui_pct", tr("Phần mòn ở vùng mũi (r/R > 0,9) [%]"), "%.1f"),
               ("r99", tr("99% thể tích mòn nằm trong r/R ≤"), "%.2f"),
               ("dien_tich_mon_pct", tr("Diện tích cánh bị hạt va (Q > 0) [%]"), "%.1f"),
               ("va_cham_pct", tr("Số va chạm / số hạt thả [%]"), "%.1f"))
TI_SO_CHO = ("tb", "nong", "the_tich")


def dong_bang(cs, khoa, dinh_dang):
    """giá trị một dòng của bảng chỉ số dưới dạng chữ (như bang_mon.csv)."""
    if khoa is None:
        return "%.0f / %.0f" % (cs["mat_hut_pct"], cs["mat_day_pct"])
    if khoa == "nong_mat":
        return {"hut": tr("hút"), "day": tr("đẩy")}.get(cs[khoa], cs[khoa])
    return dinh_dang % cs[khoa]
