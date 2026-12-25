# -*- coding: utf-8 -*-
"""
do_thong_so_v2.py — ĐO THÔNG SỐ CHÂN VỊT TỪ STL MÀ KHÔNG CẦN BIẾT NÓ ĐƯỢC DỰNG THẾ NÀO.

v1 vẫn giữ nguyên. v1 chỉ đúng với STL 1 cánh, trục quay là z đi qua gốc, mặt cắt kiểu NACA (do macro của ta dựng).
v2 thêm:
  1. Nhận 1 file hoặc nhiều file; cả chân vịt liền khối (cánh + hub trong cùng 1 file) cũng được.
  2. Tự tìm TRỤC QUAY và SỐ CÁNH nhờ đối xứng quay -> file nằm theo hướng nào, lệch gốc bao nhiêu cũng đo được.
  3. Tự tìm BÁN KÍNH HUB (hub là mặt tròn xoay, cánh thì không).
  4. Đo trên MỌI cánh rồi lấy trung bình; báo độ lệch giữa các cánh (lech_canh).
  5. Đo theo HAI hệ quy chiếu, vì mỗi nơi vẽ một kiểu:
       hệ mũi–đuôi : tính từ đường nối mép dẫn – mép thoát (NACA, DTMB 4119)   -> PD_07, cD_07, tD_07, skew_deg, rake_deg
       hệ mặt đẩy  : tính từ đường thẳng nằm trên mặt đẩy (bản vẽ B-series)    -> các khoá có đuôi _m
     Các khoá _m chỉ có nghĩa khi mặt đẩy thật sự có đoạn phẳng (xem he_goi_y và cột do_phang).
  6. Báo chiều quay, độ vồng f/c; độ xiên = lớn nhất − nhỏ nhất của góc giữa dây cung;
     độ nghiêng tổng (rake_deg) và độ nghiêng đường sinh (rake_sinh_deg: đã bỏ phần do độ xiên gây ra —
     chỉ đúng khi mặt cắt được dời dọc theo đường xoắn như cách của B-series).
  7. Đơn vị: nên truyền don_vi="m"/"mm"/"cm"/"inch". Để None thì đoán như v1 và ghi rõ là đoán.

QUAN TRỌNG: mô hình thay thế phải được huấn luyện và dùng với CÙNG một phiên bản đo, cùng một hệ quy chiếu.

Dùng:
    from do_thong_so_v2 import do_chan_vit
    tong_hop, bang, ghi_chu = do_chan_vit(["Blade1.stl", "Blade2.stl", "Blade3.stl", "Hub.stl"], don_vi="m")
    tong_hop, bang, ghi_chu = do_chan_vit("ca_chan_vit.stl", don_vi="mm")
    tong_hop, bang, ghi_chu = do_chan_vit("Blade1.stl", Z=3, don_vi="m")    # chỉ có 1 cánh: phải cho Z, trục = z qua gốc
Chạy thử:  python do_thong_so_v2.py ca_chan_vit.stl
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from shapely.geometry import LineString, Polygon

_hinh_thang = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 đổi tên hàm
TRAM = np.r_[np.arange(0.25, 0.951, 0.05), 0.975]      # các trạm r/R
DON_VI = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "inch": 0.0254}
NGUONG_DOI_XUNG = 0.004                                 # điểm đối xứng dưới mức này = có đối xứng quay
NGUONG_PHANG = 1e-3                                     # đoạn mặt đẩy lệch khỏi đường thẳng dưới mức này (so với dây cung): còn đo được hệ mặt đẩy
NGUONG_PHANG_HAN = 2e-5                                 # dưới mức này: mặt đẩy PHẲNG HẲN (kiểu B-series) -> bản vẽ nhiều khả năng dùng hệ mặt đẩy


# ------------------------------------------------------------------ 1. đọc và đưa về tư thế chuẩn
def doc_luoi(ds_file):
    """1 đường dẫn hoặc list đường dẫn -> (điểm (N,3), tam giác (M,3)) đã gộp.
    Phần tử của list cũng có thể là lưới pyvista đã có sẵn trong bộ nhớ (ví dụ cánh vừa dựng từ bảng)."""
    if isinstance(ds_file, (str, pv.DataSet)):
        ds_file = [ds_file]
    V, F, lech = [], [], 0
    for p in ds_file:
        m = (p if isinstance(p, pv.DataSet) else pv.read(p)).triangulate().clean()
        V.append(np.asarray(m.points, float))
        F.append(m.faces.reshape(-1, 4)[:, 1:] + lech)
        lech += m.n_points
    return np.vstack(V), np.vstack(F)


def _mau_be_mat(V, F, n, rng):
    """Rải n điểm ngẫu nhiên đều theo diện tích trên bề mặt."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    dt = 0.5*np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(F), n, p=dt/dt.sum())
    u, v = rng.random(n), rng.random(n)
    lat = u + v > 1
    u[lat], v[lat] = 1 - u[lat], 1 - v[lat]
    return a[i] + u[:, None]*(b[i] - a[i]) + v[:, None]*(c[i] - a[i])


def _ma_tran_quay(u, goc):
    """Ma trận quay quanh vectơ đơn vị u một góc goc (công thức Rodrigues)."""
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(goc)*K + (1 - np.cos(goc))*(K @ K)


def tim_truc(V, F, Z_max=8, seed=0):
    """
    Tìm trục quay và số cánh nhờ ĐỐI XỨNG QUAY: quay chân vịt 360/Z độ quanh đúng trục thì nó trùng lại chính nó.
    Ứng viên trục = 3 trục quán tính chính đi qua trọng tâm bề mặt. Trả về dict (tam, huong, Z, diem, co_doi_xung).
    """
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    dt = 0.5*np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tam = (dt[:, None]*(a + b + c)/3).sum(0)/dt.sum()                # trọng tâm bề mặt (chính xác)
    a, b, c = a - tam, b - tam, c - tam
    S = a + b + c                                                    # mô-men bậc 2 chính xác của từng tam giác
    C = sum(np.einsum("i,ij,ik->jk", dt/12, q, q) for q in (a, b, c, S))/dt.sum()
    w, E = np.linalg.eigh(C)
    co = np.sqrt(w.sum())
    P = _mau_be_mat(V, F, 60000, rng) - tam
    cay = cKDTree(P)
    mau = _mau_be_mat(V, F, 3000, rng) - tam
    nen = cay.query(mau)[0].mean()                                   # sai số do rải điểm (không quay gì)
    tot = None
    for a in range(3):
        for Z in range(2, Z_max + 1):
            d = cay.query(mau @ _ma_tran_quay(E[:, a], 2*np.pi/Z).T)[0].mean()
            diem = (d - nen)/co
            if diem < NGUONG_DOI_XUNG and (tot is None or Z > tot[2] or (Z == tot[2] and diem < tot[0])):
                tot = (diem, a, Z)                                   # lấy Z LỚN NHẤT còn đối xứng (4 cánh cũng đối xứng bậc 2)
    if tot is None:
        return {"co_doi_xung": False, "tam": np.zeros(3), "huong": np.array([0, 0, 1.0]), "Z": None, "diem": None}
    return {"co_doi_xung": True, "tam": tam, "huong": E[:, tot[1]], "Z": tot[2], "diem": tot[0]}


def dua_ve_chuan(V, tam, huong):
    """Dời và xoay để trục quay trùng trục z, đi qua gốc."""
    u = huong/np.linalg.norm(huong)
    z = np.array([0, 0, 1.0])
    v = np.cross(u, z)
    s = np.linalg.norm(v)
    if s < 1e-12:
        Rm = np.eye(3) if u[2] > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        Rm = _ma_tran_quay(v/s, np.arctan2(s, u @ z))
    return (V - tam) @ Rm.T


# ------------------------------------------------------------------ 2. cắt bằng mặt trụ, tách từng vòng
def cat_tru(luoi, r0):
    """Cắt lưới bằng mặt trụ r = r0. Trả về (ds vòng cánh, có vòng tròn kín của hub hay không)."""
    duong = luoi.contour(isosurfaces=[r0], scalars="r").clean()
    if duong.n_points < 8 or duong.n_lines == 0:
        return [], False
    P = np.asarray(duong.points)
    doan = duong.lines.reshape(-1, 3)[:, 1:]
    ke = {}
    for a, b in doan:
        ke.setdefault(a, []).append(b)
        ke.setdefault(b, []).append(a)
    chua, ds_vong = set(ke), []
    while chua:                                             # lần theo từng vòng
        dau = chua.pop()
        vong, truoc, nay = [dau], None, dau
        while True:
            tiep = [k for k in ke[nay] if k != truoc and (k in chua or k == dau)]
            if not tiep or tiep[0] == dau:
                break
            truoc, nay = nay, tiep[0]
            chua.discard(nay)
            vong.append(nay)
        if len(vong) >= 12:
            ds_vong.append(P[vong])
    canh, co_tron = [], False
    for Q in ds_vong:
        th = np.sort(np.arctan2(Q[:, 1], Q[:, 0]))
        ho = np.max(np.diff(np.r_[th, th[0] + 2*np.pi]))    # khe hở góc lớn nhất
        if ho < np.radians(60):
            co_tron = True                                  # vòng phủ gần hết 360 độ -> thuộc hub
        else:
            canh.append(Q)
    return canh, co_tron


def tim_hub(V, F, R):
    """
    Bán kính hub. Hub là mặt TRÒN XOAY: pháp tuyến của nó không có thành phần tiếp tuyến (quanh trục),
    còn mặt cánh thì luôn có (vì cánh nghiêng theo góc bước). Trả về None nếu file không có hub.
    """
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    dt = 0.5*np.linalg.norm(n, axis=1)
    g = (a + b + c)/3
    rc = np.hypot(g[:, 0], g[:, 1])
    ok = (dt > 0) & (rc > 0.02*R)
    tt = np.zeros(len(F))
    tt[ok] = np.abs(n[ok, 1]*g[ok, 0] - n[ok, 0]*g[ok, 1])/(2*dt[ok]*rc[ok])      # |n . e_theta|
    r_max = np.sqrt(np.max(np.stack([q[:, 0]**2 + q[:, 1]**2 for q in (a, b, c)]), axis=0))
    tron = ok & (tt < 0.03) & (r_max < 0.6*R)
    if not tron.any():
        return None
    th = np.arctan2(g[:, 1], g[:, 0])
    for x in np.arange(0.6, 0.04, -0.01):                   # dò từ ngoài vào: dải bán kính đầu tiên phủ gần kín vòng
        dai = tron & (r_max <= x*R) & (r_max > (x - 0.01)*R)
        if dt[dai].sum() < 2*np.pi*x*R*0.005*R:             # quá ít diện tích: chỉ là tam giác vụn, bỏ qua
            continue
        phu = len(np.unique(np.floor((th[dai] + np.pi)/(2*np.pi)*24).astype(int)))/24
        if phu >= 0.75:
            thu_tu = np.argsort(r_max[dai])                 # bán kính tại 90 % diện tích: không bị vài tam giác vụn kéo lệch
            tich = np.cumsum(dt[dai][thu_tu])
            return float(r_max[dai][thu_tu][np.searchsorted(tich, 0.9*tich[-1])])
    return None


# ------------------------------------------------------------------ 3. đo một mặt cắt
def do_tiet_dien(Q, r0):
    """
    Q: (N,3) một vòng cánh trên mặt trụ r0. Trải phẳng rồi đo theo HAI hệ quy chiếu:
      - hệ mũi–đuôi : mọi thứ tính từ đường nối mép dẫn với mép thoát (kiểu NACA, DTMB 4119);
      - hệ mặt đẩy  : mọi thứ tính từ đường thẳng nằm trên mặt đẩy (đường bước của bản vẽ B-series). Khoá có đuôi _m.
    """
    th = np.arctan2(Q[:, 1], Q[:, 0])
    th_tam = np.angle(np.exp(1j*th).sum())                  # hướng giữa của vòng -> không bị xé ở ±180 độ
    th_rel = np.angle(np.exp(1j*(th - th_tam)))
    pts = np.column_stack([r0*th_rel, Q[:, 2]])             # (s, z)

    # ---- hệ mũi–đuôi
    D = squareform(pdist(pts))
    i, j = np.unravel_index(D.argmax(), D.shape)
    A, B, c = pts[i], pts[j], D[i, j]
    if A[0] > B[0]:
        A, B = B, A
    u = (B - A)/c
    n = np.array([-u[1], u[0]])
    da_giac = Polygon(pts).buffer(0)
    xs = np.linspace(0.02, 0.98, 97)
    y1, y2 = np.full(97, np.nan), np.full(97, np.nan)
    for k, xc in enumerate(xs):
        M = A + xc*c*u
        g = da_giac.intersection(LineString([M - n*c, M + n*c]))
        if g.is_empty:
            continue
        b = g.bounds
        hai = np.array(g.coords) if g.geom_type == "LineString" else np.array([[b[0], b[1]], [b[2], b[3]]])
        y = np.sort((hai - M) @ n)
        y1[k], y2[k] = y[0], y[-1]
    ok = ~np.isnan(y1)
    day, vong = y2 - y1, 0.5*(y1 + y2)                      # bề dày và đường vồng, đo vuông góc dây cung
    f = vong[np.nanargmax(np.abs(vong))]
    lung = 1.0 if f > 0 else -1.0                           # mặt hút (lưng) nằm về phía +n hay -n
    giua = 0.5*(A + B)
    kq = {"c": c, "phi": np.arctan2(abs(u[1]), abs(u[0])), "t": np.nanmax(day), "f": abs(f),
          "th_giua": th_tam + giua[0]/r0, "z_giua": giua[1],
          "chieu": 1 if u[0]*u[1] > 0 else -1,              # z tăng cùng chiều θ = xoắn phải
          "n_z_lung": n[1]*lung}

    # ---- hệ mặt đẩy: tìm đoạn THẲNG NHẤT dài 40 % dây cung trên mặt đẩy
    mat_day = y1 if f > 0 else y2
    rong, tot = 40, (np.inf, 0.0, 0.0)
    for k in range(0, 97 - rong):
        if not ok[k:k + rong].all():
            continue
        x = xs[k:k + rong]*c
        he = np.polyfit(x, mat_day[k:k + rong], 1)
        lech = np.sqrt(np.mean((np.polyval(he, x) - mat_day[k:k + rong])**2))/c
        if lech < tot[0]:
            tot = (lech, he[0], he[1])
    kq.update({"do_phang": tot[0], "c_m": np.nan, "phi_m": np.nan, "t_m": np.nan, "th_giua_m": np.nan, "z_giua_m": np.nan})
    if tot[0] < NGUONG_PHANG:
        d = u + tot[1]*n
        d = d/np.linalg.norm(d)                             # hướng đường bước (nằm trên mặt đẩy)
        m = lung*np.array([-d[1], d[0]])*np.sign(np.array([-d[1], d[0]]) @ n)   # vuông góc, chỉ về phía lưng
        A0 = A + tot[2]*n                                   # một điểm trên đường bước
        q, h = (pts - A0) @ d, (pts - A0) @ m
        G = A0 + 0.5*(q.max() + q.min())*d                  # giữa dây cung, nằm TRÊN đường bước
        kq.update({"c_m": q.max() - q.min(), "phi_m": np.arctan2(abs(d[1]), abs(d[0])), "t_m": h.max(),
                   "th_giua_m": th_tam + G[0]/r0, "z_giua_m": G[1]})
    return kq


# ------------------------------------------------------------------ 4. đo cả chân vịt
def _do_xien(ds_goc):
    """ds_goc: mỗi trạm một mảng góc giữa dây cung của các cánh. Lần theo từng cánh qua các trạm, trả về độ (trung bình các cánh)."""
    truoc = np.array(ds_goc[0])
    tich, xien = np.zeros(len(truoc)), []
    for g in ds_goc:
        g = np.array(g)
        lech = np.angle(np.exp(1j*(g[:, None] - truoc[None, :])))        # (vòng ở trạm này, cánh)
        chon = np.abs(lech).argmin(0)                                    # vòng gần góc cũ nhất = cùng một cánh
        tich = tich + lech[chon, np.arange(len(truoc))]
        truoc = g[chon]
        xien.append(np.degrees(tich.mean()))
    return np.array(xien)


def do_chan_vit(ds_file, Z=None, xh=None, don_vi=None, tu_tim_truc=True, tram=TRAM):
    """
    Trả về (tong_hop: dict, bang: DataFrame theo trạm, ghi_chu: list câu chữ nói rõ đã tự suy ra những gì).
    Z, xh, don_vi: truyền vào thì dùng đúng giá trị đó; để None thì tự tìm.
    """
    ghi_chu = []
    V, F = doc_luoi(ds_file)

    truc = tim_truc(V, F) if tu_tim_truc else {"co_doi_xung": False}
    if truc["co_doi_xung"]:
        V = dua_ve_chuan(V, truc["tam"], truc["huong"])
        ghi_chu.append(tr("Trục quay tự tìm theo đối xứng quay: hướng (%.3f, %.3f, %.3f), số cánh %d.")
                       % (*truc["huong"], truc["Z"]))
        if Z is None:
            Z = truc["Z"]
        elif Z != truc["Z"]:
            ghi_chu.append(tr("CHÚ Ý: bạn cho Z = %d nhưng hình đối xứng bậc %d.") % (Z, truc["Z"]))
    else:
        ghi_chu.append(tr("Không thấy đối xứng quay (file chỉ có 1 cánh?): coi trục quay là trục z đi qua gốc."))
        if Z is None:
            raise ValueError(tr("File không đủ để tự đếm số cánh — hãy truyền Z."))

    R_file = float(np.hypot(V[:, 0], V[:, 1]).max())
    if don_vi is None:
        don_vi = "mm" if R_file > 5 else "m"
        ghi_chu.append(tr("Đơn vị ĐOÁN là %s (bán kính trong file = %.4g). Nên truyền don_vi cho chắc.") % (don_vi, R_file))
    V = V*DON_VI[don_vi]
    R = R_file*DON_VI[don_vi]
    D = 2*R

    luoi = pv.PolyData(V, np.column_stack([np.full(len(F), 3), F]).ravel())
    luoi["r"] = np.hypot(V[:, 0], V[:, 1])

    if xh is None:
        rh = tim_hub(V, F, R)
        if rh is None:
            xh = 0.2
            ghi_chu.append(tr("File không có hub: dùng tỉ số hub mặc định 0,2."))
        else:
            xh = rh/R
            ghi_chu.append(tr("Tỉ số hub tự tìm: %.3f.") % xh)

    dong, goc, goc_m, n_lung, chieu = [], [], [], [], []
    for x in tram:
        if x <= xh + 0.01:
            continue
        vong, _ = cat_tru(luoi, x*R)
        if not vong:
            continue
        do = [do_tiet_dien(Q, x*R) for Q in vong]
        tb = lambda k: float(np.mean([d[k] for d in do]))
        buoc = lambda phi: 2*np.pi*x*R*np.tan(phi)/D
        c_all = np.array([d["c"] for d in do])
        dong.append({"rR": x, "c_D": tb("c")/D, "P_D": buoc(tb("phi")), "t_D": tb("t")/D, "t_c": tb("t")/tb("c"),
                     "f_c": tb("f")/tb("c"), "z_giua_D": tb("z_giua")/D,
                     "c_D_m": tb("c_m")/D, "P_D_m": buoc(tb("phi_m")), "t_D_m": tb("t_m")/D, "z_giua_D_m": tb("z_giua_m")/D,
                     "do_phang": tb("do_phang"), "so_canh_do": len(do),
                     "lech_canh": float((c_all.max() - c_all.min())/c_all.mean())})
        goc.append([d["th_giua"] for d in do])
        goc_m.append([d["th_giua_m"] for d in do])
        n_lung += [d["n_z_lung"] for d in do]
        chieu += [d["chieu"] for d in do]
    if len(dong) < 4:
        raise ValueError(tr("Cắt được quá ít trạm — kiểm tra trục quay và đơn vị."))
    bang = pd.DataFrame(dong)
    bang.insert(6, "skew_deg", _do_xien(goc))
    co_m = bang["P_D_m"].notna().to_numpy()                 # trạm nào đo được theo hệ mặt đẩy
    bang["skew_deg_m"] = np.nan
    if co_m.sum() >= 4:
        bang.loc[co_m, "skew_deg_m"] = _do_xien([g for g, k in zip(goc_m, co_m) if k])

    # Độ nghiêng. Dương = nghiêng về phía sau (phía mặt đẩy nhìn ra).
    #   tổng      : theo điểm giữa dây cung
    #   đường sinh: bỏ phần do độ xiên gây ra (đi dọc đường xoắn một góc θ thì lên cao P·θ/2π)
    huong_truoc = 1.0 if np.sum(n_lung) >= 0 else -1.0
    xoan = 1.0 if np.sum(chieu) > 0 else -1.0

    def nghieng(z_D, xien, P_D, chon):
        r = bang["rR"][chon]*R
        z = z_D[chon]*D
        z_sinh = z - xoan*P_D[chon]*D*np.radians(xien[chon])/(2*np.pi)
        goc_ = lambda zz: float(np.degrees(np.arctan(-huong_truoc*np.polyfit(r, zz, 1)[0])))
        return goc_(z), goc_(z_sinh)

    tat_ca = np.ones(len(bang), bool)
    rake, rake_sinh = nghieng(bang["z_giua_D"], bang["skew_deg"], bang["P_D"], tat_ca)
    nt = lambda cot: float(np.interp(0.7, bang["rR"], bang[cot]))
    rr = np.r_[xh, bang["rR"], 1.0]
    cc = np.r_[bang["c_D"].iloc[0], bang["c_D"], 0.0]
    tong_hop = {"R_m": R, "Z": int(Z), "xh": float(xh), "chieu_quay": "phải" if xoan > 0 else "trái",
                "AeA0": float(Z*_hinh_thang(cc*D, rr*R)/(np.pi*R**2)),
                "PD_07": nt("P_D"), "cD_07": nt("c_D"), "tD_07": nt("t_D"), "tc_07": nt("t_c"), "fc_07": nt("f_c"),
                "skew_deg": float(bang["skew_deg"].max() - bang["skew_deg"].min()),
                "rake_deg": rake, "rake_sinh_deg": rake_sinh}
    if co_m.sum() >= 4 and co_m[np.abs(bang["rR"] - 0.7).argmin()]:
        rake_m, rake_sinh_m = nghieng(bang["z_giua_D_m"], bang["skew_deg_m"], bang["P_D_m"], co_m)
        sk = bang["skew_deg_m"][co_m]
        tong_hop.update({"PD_07_m": nt("P_D_m"), "cD_07_m": nt("c_D_m"), "tD_07_m": nt("t_D_m"),
                         "skew_deg_m": float(sk.max() - sk.min()), "rake_deg_m": rake_m, "rake_sinh_deg_m": rake_sinh_m})
    phang_han = float((bang["do_phang"] < NGUONG_PHANG_HAN).mean())
    tong_hop["he_goi_y"] = "mặt đẩy" if phang_han >= 0.5 else "mũi–đuôi"
    ghi_chu.append(tr("Mặt đẩy phẳng hẳn ở %.0f %% số trạm -> bản vẽ gốc nhiều khả năng dùng hệ %s.")
                   % (100*phang_han, tr(tong_hop["he_goi_y"])))
    tong_hop.update({"lech_canh": float(bang["lech_canh"].max()), "so_tram": len(bang)})
    return tong_hop, bang, ghi_chu


if __name__ == "__main__":
    import sys
    th, b, gc = do_chan_vit(sys.argv[1:] if len(sys.argv) > 2 else sys.argv[1])
    for k, v in th.items():
        print("%-16s %s" % (k, ("%.4f" % v) if isinstance(v, float) else v))
    print(b.round(4).to_string(index=False))
    print("\n".join("- " + s for s in gc))
