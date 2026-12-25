# -*- coding: utf-8 -*-
"""
ban_do_nhiet_v2.py — ÁP BẢN ĐỒ NHIỆT (mài mòn, áp suất, nguy cơ xâm thực) LÊN THẲNG MÔ HÌNH 3D CỦA CHÂN VỊT.
v2: thang màu mặc định đổi từ xanh sang ĐỎ (hồng nhạt = gần 0, đỏ sẫm = cao). Thang xanh cũ vẫn còn: cmap=MAU_XANH.

Có ba đường đưa số liệu lên lưới 3D, tuỳ số liệu đang nằm ở đâu:
  1. Số liệu ĐÃ nằm trên chính lưới (file patch.vtk của OpenFOAM)      -> doc_be_mat_cfd() rồi to_mau()
  2. Số liệu nằm trên một lưới KHÁC của cùng hình (lưới CFD -> STL)     -> chuyen_truong()
  3. Số liệu là BẢN ĐỒ 2D theo (r/R, x/c, mặt hút / mặt đẩy)            -> toa_do_canh() + ap_ban_do()
     (đầu ra của mô hình thay thế, hoặc bản đồ gộp ô của analyze_erosion). Đường này dùng được cho MỌI STL.

Ý chính của đường 3: gắn cho từng đỉnh của lưới một "địa chỉ trên cánh":
    rR  : bán kính / R
    xc  : vị trí dọc dây cung, 0 = mép dẫn (mép gặp nước trước), 1 = mép thoát
    mat : +1 = lưng (mặt hút, quay về thượng lưu), -1 = mặt đẩy
    canh: số thứ tự cánh (-1 = không thuộc cánh nào, ví dụ hub)
rồi tra bản đồ 2D theo địa chỉ đó.

Dùng trong app:
    from ban_do_nhiet_v2 import chuan_bi, toa_do_canh, ap_ban_do, to_mau
    luoi, V = chuan_bi(["Blade1.stl", "Blade2.stl", "Blade3.stl", "Hub.stl"])
    td = toa_do_canh(V, luoi)                       # địa chỉ trên cánh của từng đỉnh
    luoi["mon"] = ap_ban_do(td, ban_do)             # ban_do = {"rR": .., "xc": .., "hut": .., "day": ..}
    to_mau(self.khung3d, luoi, "mon", tieu_de="mòn (µm / 1000 h)")
"""
import os

import matplotlib
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import pdist, squareform

from do_thong_so_v2 import cat_tru, doc_luoi, dua_ve_chuan, tim_hub, tim_truc

# Thang màu. Tuần tự: MỘT màu, nhạt -> đậm (nhạt = gần 0). Phân kỳ: hai màu đối nhau, ở giữa là xám.
# Thang đỏ có đúng các bậc độ sáng của thang xanh (chỉ đổi sắc màu), nên hai thang đọc được như nhau.
MAU_DO = LinearSegmentedColormap.from_list(
    "do", ["#fed4d0", "#f8aaa3", "#ef7e76", "#e34948", "#bc2f32", "#921d21", "#681013"])
MAU_XANH = LinearSegmentedColormap.from_list(
    "xanh", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
MAU_TUAN_TU = MAU_DO                                    # thang mặc định của to_mau(kieu="tuan_tu")
MAU_PHAN_KY = LinearSegmentedColormap.from_list(
    "phan_ky", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f8aaa3", "#e34948", "#921d21"])
MAU_KHONG_SO = "#c9c8c2"                                # chỗ không có số liệu (hub)
_PHONG = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
_XG = np.linspace(0.01, 0.99, 41)                       # các vị trí dọc dây cung dùng để lưu đường trung bình


# ------------------------------------------------------------------ đọc và chuẩn bị lưới
def chuan_bi(ds_file, tu_tim_truc=True, chia_min=None):
    """
    Đọc 1 hoặc nhiều STL, gộp thành MỘT lưới để hiển thị (toạ độ gốc của file, không đổi) và trả thêm mảng đỉnh V
    đã đưa về tư thế chuẩn (trục quay = z) để tính địa chỉ trên cánh. Hai cái có cùng thứ tự đỉnh.
    Chiều dương của trục z chuẩn = chiều dương của trục toạ độ mà trục quay nằm dọc theo trong file.
    Trục tìm được ghi vào luoi.field_data: "truc_tam" (một điểm trên trục) và "truc_huong" (hướng của z chuẩn),
    cả hai theo toạ độ gốc của file.
    chia_min: ví dụ 0.01 = chia nhỏ mọi tam giác có cạnh dài hơn 1 % đường kính (cho STL thô; hình dạng không đổi).
    """
    V, F = doc_luoi(ds_file)
    luoi = pv.PolyData(V, np.column_stack([np.full(len(F), 3), F]).ravel())
    if chia_min:
        luoi = luoi.subdivide_adaptive(max_edge_len=chia_min*np.ptp(V, axis=0).max(), max_n_passes=20)
        V, F = np.asarray(luoi.points, float), luoi.faces.reshape(-1, 4)[:, 1:]
    tam, huong = np.zeros(3), np.array([0.0, 0.0, 1.0])
    if tu_tim_truc:
        truc = tim_truc(V, F)
        if truc["co_doi_xung"]:
            tam, huong = np.asarray(truc["tam"], float), np.asarray(truc["huong"], float)
            if huong[np.abs(huong).argmax()] < 0:        # vectơ riêng có dấu tuỳ ý: chọn dấu để không lật ngược chân vịt
                huong = -huong
            V = dua_ve_chuan(V, tam, huong)
    luoi.field_data["truc_tam"] = tam
    luoi.field_data["truc_huong"] = huong / np.linalg.norm(huong)
    return luoi, V


def doc_be_mat_cfd(ds_file):
    """Đường 1: đọc patch.vtk (bề mặt cánh do OpenFOAM xuất). Số liệu theo mặt được chép thêm về đỉnh để tô mượt."""
    if isinstance(ds_file, str):
        ds_file = [ds_file]
    ds = []
    for p in ds_file:
        m = pv.read(p)
        ds.append((m if isinstance(m, pv.PolyData) else m.extract_surface()).triangulate())
    luoi = ds[0] if len(ds) == 1 else pv.merge(ds, merge_points=False)
    return luoi.cell_data_to_point_data(pass_cell_data=True)


# ------------------------------------------------------------------ đường 3: địa chỉ trên cánh
def _do_tram(Q, r0):
    """Một vòng cánh trên mặt trụ r0 -> góc giữa, z giữa, hướng dây cung (us, uz), dây cung c, đường trung bình (giua)."""
    th = np.arctan2(Q[:, 1], Q[:, 0])
    th_tam = np.angle(np.exp(1j*th).sum())
    pts = np.column_stack([r0*np.angle(np.exp(1j*(th - th_tam))), Q[:, 2]])    # trải phẳng mặt trụ: (s, z)
    D = squareform(pdist(pts))
    i, j = np.unravel_index(D.argmax(), D.shape)        # hai điểm xa nhau nhất = hai đầu dây cung
    A, B, c = pts[i], pts[j], D[i, j]
    if A[0] > B[0]:
        A, B = B, A                                     # A: đầu có θ nhỏ, B: đầu có θ lớn
    u = (B - A)/c
    x = (pts - A) @ u/c                                 # vị trí dọc dây cung, 0 tại A, 1 tại B
    h = (pts - A) @ np.array([-u[1], u[0]])/c           # độ lệch khỏi dây cung, dương = về phía +z
    i, j = min(i, j), max(i, j)                         # hai đầu dây cung chia vòng thành hai nửa (hai mặt cánh)
    nua = [np.arange(i, j + 1), np.r_[np.arange(j, len(pts)), np.arange(0, i + 1)]]
    duong = [np.interp(_XG, x[q][np.argsort(x[q])], h[q][np.argsort(x[q])]) for q in nua]
    giua = 0.5*(A + B)
    return {"th": th_tam + giua[0]/r0, "z": giua[1], "us": u[0], "uz": u[1], "c": c, "giua": 0.5*(duong[0] + duong[1])}


def _noi(x, xs, ys):
    """Nội suy tuyến tính theo bán kính; ra ngoài trạm đầu / trạm cuối thì kéo dài theo hai trạm sát biên."""
    y = np.interp(x, xs, ys)
    duoi, tren = x < xs[0], x > xs[-1]
    y[duoi] = ys[0] + (x[duoi] - xs[0])*(ys[1] - ys[0])/(xs[1] - xs[0])
    y[tren] = ys[-1] + (x[tren] - xs[-1])*(ys[-1] - ys[-2])/(xs[-1] - xs[-2])
    return y


def toa_do_canh(V, luoi, huong_dong="tu_dong", so_tram=36, xh=None):
    """
    V   : đỉnh ở tư thế chuẩn (trục z), lấy từ chuan_bi(). luoi: lưới pyvista cùng thứ tự đỉnh (chỉ dùng danh sách tam giác).
    huong_dong: chiều nước chảy qua chân vịt, "+z" hoặc "-z" (theo trục chuẩn). Nó quyết định đầu nào của dây cung
                là mép dẫn và mặt nào là lưng. "tu_dong" = đoán theo độ cong: mặt phồng hơn là lưng, lưng quay về thượng lưu.
    Trả về dict các mảng theo đỉnh: rR, xc, mat, canh (xem đầu file) + Z, xh, chieu_quay, huong_dong, huong_dong_theo_do_cong.
    Đỉnh không thuộc cánh nào: canh = -1, xc = mat = NaN.
    """
    F = luoi.faces.reshape(-1, 4)[:, 1:]
    r = np.hypot(V[:, 0], V[:, 1])
    th = np.arctan2(V[:, 1], V[:, 0])
    R = float(r.max())
    lam = pv.PolyData(V, np.column_stack([np.full(len(F), 3), F]).ravel())
    lam["r"] = r
    if xh is None:
        rh = tim_hub(V, F, R)
        xh = rh/R if rh else 0.0

    # 1) đo khung dây cung của từng cánh tại nhiều bán kính (dày hơn ở gần mũi cánh, nơi dây cung đổi nhanh)
    x_tram = np.r_[np.linspace(max(xh + 0.01, 0.10), 0.96, so_tram), 0.975, 0.985, 0.992, 0.996, 0.999]
    tram, so = [], []
    for x in x_tram:
        vong = [_do_tram(Q, x*R) for Q in cat_tru(lam, x*R)[0]]
        if vong:
            tram.append((x, vong))
            so.append(len(vong))
    Z = int(np.bincount(so).argmax())                   # số cánh = số vòng hay gặp nhất
    tram = [(x, v) for x, v in tram if len(v) == Z]
    xs = np.array([x for x, _ in tram])
    ten = ("th", "z", "us", "uz", "c")
    bang = {k: np.zeros((Z, len(tram))) for k in ten}
    giua = np.zeros((Z, len(tram), len(_XG)))           # đường trung bình (giữa hai mặt) của từng cánh, từng trạm
    truoc = np.sort([v["th"] for v in tram[0][1]])      # lần theo từng cánh từ trạm này sang trạm kế
    tich = truoc.copy()
    for i, (x, vong) in enumerate(tram):
        g = np.array([v["th"] for v in vong])
        lech = np.angle(np.exp(1j*(g[:, None] - truoc[None, :])))
        chon = np.abs(lech).argmin(0)
        tich = tich + lech[chon, np.arange(Z)]
        truoc = g[chon]
        bang["th"][:, i] = tich
        for k in ten[1:]:
            bang[k][:, i] = [vong[q][k] for q in chon]
        giua[:, i] = [vong[q]["giua"] for q in chon]
    xoan = np.sign(np.sum(bang["us"]*bang["uz"]))       # +1: z tăng cùng chiều θ dọc dây cung (xoắn phải)
    cong = float(giua.mean())                           # > 0: cánh cong phồng về +z -> lưng quay về +z
    goi_y = None if abs(cong) < 1e-3 else ("-z" if cong > 0 else "+z")
    if huong_dong == "tu_dong":
        huong_dong = goi_y or "+z"
    f = 1.0 if huong_dong == "+z" else -1.0
    dan_o_A = xoan*f > 0                                # mép dẫn = đầu dây cung nằm phía thượng lưu

    # 2) với từng đỉnh: thử từng cánh, nhận cánh có dây cung gần đỉnh nhất (trên mặt trụ đã trải phẳng)
    rr = r/R
    rr_k = np.clip(rr, xs[0], xs[-1])
    tot = np.full(len(V), np.inf)
    xAB, phia = np.zeros(len(V)), np.zeros(len(V))
    canh = np.full(len(V), -1)
    for k in range(Z):
        us, uz = _noi(rr, xs, bang["us"][k]), _noi(rr, xs, bang["uz"][k])
        dai = np.hypot(us, uz)
        us, uz = us/dai, uz/dai
        c = np.sqrt(np.maximum(_noi(rr, xs, bang["c"][k]**2), (0.02*bang["c"][k].min())**2))   # c² gần như thẳng theo r ở mũi tròn
        ds = r*np.angle(np.exp(1j*(th - _noi(rr, xs, bang["th"][k]))))
        dz = V[:, 2] - _noi(rr, xs, bang["z"][k])
        x = 0.5 + (ds*us + dz*uz)/c                     # 0 tại đầu A, 1 tại đầu B
        h = (-ds*uz + dz*us)/c                          # độ lệch khỏi dây cung, dương = về phía +z
        kc = np.hypot(np.maximum(np.abs(x - 0.5) - 0.5, 0.0), h)*c/np.maximum(c, 0.1*bang["c"][k].max())
        h_giua = RegularGridInterpolator((xs, _XG), giua[k])(np.column_stack([rr_k, np.clip(x, _XG[0], _XG[-1])]))
        hon = kc < tot
        tot[hon], xAB[hon], phia[hon], canh[hon] = kc[hon], x[hon], (h - h_giua)[hon], k
    xc = xAB if dan_o_A else 1.0 - xAB

    # 3) lưng hay mặt đẩy: đỉnh nằm về phía thượng lưu của đường trung bình -> lưng (mặt hút)
    mat = np.where(phia*(-f) > 0, 1.0, -1.0)

    ngoai = (tot > 0.30) | (rr < xh*1.002)
    return {"rR": rr, "xc": np.where(ngoai, np.nan, np.clip(xc, 0.0, 1.0)), "mat": np.where(ngoai, np.nan, mat),
            "canh": np.where(ngoai, -1, canh), "Z": Z, "xh": float(xh), "chieu_quay": "phải" if xoan > 0 else "trái",
            "huong_dong": huong_dong, "huong_dong_theo_do_cong": goi_y}


def ap_ban_do(td, ban_do):
    """
    Tra bản đồ 2D cho từng đỉnh. ban_do = {"rR": (nr,), "xc": (nx,), "hut": (nr, nx), "day": (nr, nx)}.
    Trả về mảng theo đỉnh; NaN ở đỉnh không thuộc cánh. Ngoài phạm vi bản đồ thì lấy giá trị ở biên gần nhất.
    """
    out = np.full(len(td["rR"]), np.nan)
    for ten, dau in (("hut", 1.0), ("day", -1.0)):
        tra = RegularGridInterpolator((ban_do["rR"], ban_do["xc"]), ban_do[ten])
        chon = td["mat"] == dau
        diem = np.column_stack([np.clip(td["rR"][chon], ban_do["rR"][0], ban_do["rR"][-1]),
                                np.clip(td["xc"][chon], ban_do["xc"][0], ban_do["xc"][-1])])
        out[chon] = tra(diem)
    return out


def gop_ban_do(td, gia_tri, n_r=24, n_x=20, r_min=None):
    """
    Chiều ngược lại: từ số liệu trên đỉnh (ví dụ bề mặt CFD) gộp thành bản đồ 2D, lấy trung bình mọi cánh.
    Ô không có đỉnh nào được điền bằng nội suy theo hàng. Trả về dict dùng được cho ap_ban_do().
    """
    r_min = max(td["xh"], float(np.nanmin(td["rR"][td["canh"] >= 0]))) if r_min is None else r_min
    mep_r = np.linspace(r_min, 1.0, n_r + 1)
    mep_x = np.linspace(0.0, 1.0, n_x + 1)
    bd = {"rR": 0.5*(mep_r[1:] + mep_r[:-1]), "xc": 0.5*(mep_x[1:] + mep_x[:-1])}
    for ten, dau in (("hut", 1.0), ("day", -1.0)):
        chon = (td["mat"] == dau) & np.isfinite(gia_tri)
        tong, _, _ = np.histogram2d(td["rR"][chon], td["xc"][chon], [mep_r, mep_x], weights=gia_tri[chon])
        dem, _, _ = np.histogram2d(td["rR"][chon], td["xc"][chon], [mep_r, mep_x])
        tb = np.where(dem > 0, tong/np.maximum(dem, 1), np.nan)
        for i in range(n_r):                            # lấp ô trống theo hàng
            co = np.isfinite(tb[i])
            if co.any() and not co.all():
                tb[i, ~co] = np.interp(bd["xc"][~co], bd["xc"][co], tb[i, co])
        bd[ten] = np.nan_to_num(tb, nan=0.0)
    return bd


# ------------------------------------------------------------------ đường 2: chuyển giữa hai lưới của cùng một hình
def chuyen_truong(nguon, ten, dich, xa_nhat=None):
    """
    Lấy số liệu `ten` của lưới `nguon` đưa sang các đỉnh của lưới `dich` (cùng hình, cùng vị trí, khác cách chia tam giác).
    Với mỗi đỉnh của `dich`: tìm ĐIỂM GẦN NHẤT TRÊN BỀ MẶT của `nguon` (không phải đỉnh gần nhất), rồi
      - số liệu theo đỉnh: nội suy trong tam giác chứa điểm đó (toạ độ trọng tâm);
      - số liệu theo mặt : lấy giá trị của tam giác đó.
    Trả về (giá trị tại đỉnh của dich, khoảng cách tới bề mặt nguồn). Khoảng cách lớn = chỗ đó hai lưới không trùng hình.
    xa_nhat: đỉnh cách bề mặt nguồn xa hơn mức này (cùng đơn vị với lưới) nhận NaN, ví dụ hub khi nguồn chỉ có cánh.
    """
    nguon = nguon.triangulate()
    P = np.asarray(dich.points, float)
    o, gan = nguon.find_closest_cell(P, return_closest_point=True)
    kc = np.linalg.norm(gan - P, axis=1)
    bo = kc > (np.inf if xa_nhat is None else xa_nhat)
    if ten not in nguon.point_data:
        return np.where(bo, np.nan, np.asarray(nguon.cell_data[ten], float)[o]), kc
    tg = nguon.faces.reshape(-1, 4)[:, 1:][o]
    A, B, C = (np.asarray(nguon.points, float)[tg[:, q]] for q in range(3))
    v0, v1, v2 = B - A, C - A, gan - A                  # toạ độ trọng tâm của điểm gần nhất trong tam giác ABC
    d00, d01, d11 = (v0*v0).sum(1), (v0*v1).sum(1), (v1*v1).sum(1)
    d20, d21 = (v2*v0).sum(1), (v2*v1).sum(1)
    mau = np.maximum(d00*d11 - d01*d01, 1e-300)
    wB, wC = (d11*d20 - d01*d21)/mau, (d00*d21 - d01*d20)/mau
    gt = np.asarray(nguon.point_data[ten], float)[tg]
    return np.where(bo, np.nan, (1 - wB - wC)*gt[:, 0] + wB*gt[:, 1] + wC*gt[:, 2]), kc


# ------------------------------------------------------------------ tô lên khung 3D
def to_mau(khung, luoi, ten, kieu="tuan_tu", clim=None, log=False, tieu_de=None, mem=True, dinh_dang="%.3g", **them):
    """
    Tô lưới theo mảng luoi[ten] trong khung 3D (pyvista Plotter hoặc QtInteractor của app). Trả về actor.
    kieu : "tuan_tu" cho đại lượng chỉ có độ lớn (mòn), "phan_ky" cho đại lượng có dấu quanh 0 (Cp, biên an toàn).
    clim : (thấp, cao). Nên CỐ ĐỊNH khi so nhiều thiết kế, nếu không mỗi hình một thang.
    dinh_dang : định dạng số trên thanh màu (vd "%.0f" khi thang tới hàng nghìn, để nhãn không tràn ra ngoài khung).
    mem  : True = đổ bóng rất nhẹ để màu trên hình khớp với thang màu (bóng đậm làm màu tối đi = đọc nhầm giá trị).
           Cần màu khớp tuyệt đối thì truyền thêm lighting=False.
    them : mọi tuỳ chọn khác của add_mesh (lighting=False, show_edges=True, opacity=..., cmap=MAU_XANH để đổi thang).
    Gọi lại hàm này thì bản đồ mới thay bản đồ cũ (cùng name) và thanh màu được dựng lại.
    """
    gt = np.asarray(luoi[ten], float)
    if clim is None:
        cao = float(np.nanpercentile(np.abs(gt), 99.5))
        clim = (-cao, cao) if kieu == "phan_ky" else (cao*1e-3 if log else 0.0, cao)
    anh_sang = dict(ambient=0.9, diffuse=0.15, specular=0.0) if mem else dict(ambient=0.3, diffuse=0.7, specular=0.2)
    # thanh màu nhỏ ở góc dưới bên phải, chữ cỡ cố định (để VTK tự co giãn thì chữ phình theo cửa sổ, che mô hình)
    thanh = dict(title=(tieu_de or ten) + "\n", color="black", n_labels=5, fmt=dinh_dang, vertical=True,
                 position_x=0.88, position_y=0.04, width=0.06, height=0.28, title_font_size=14, label_font_size=12)
    tuy_chon = dict(scalars=ten, cmap=MAU_PHAN_KY if kieu == "phan_ky" else MAU_TUAN_TU, clim=clim, log_scale=log,
                    nan_color=MAU_KHONG_SO, smooth_shading=True, split_sharp_edges=True, scalar_bar_args=thanh,
                    name="ban_do_nhiet", **anh_sang)    # cùng name -> lần tô sau THAY lần tô trước, không chồng lên
    tuy_chon.update(them)
    for cu in list(khung.scalar_bars.keys()):           # bỏ thanh màu cũ, nếu không lần tô thứ hai sẽ mất thanh màu
        khung.remove_scalar_bar(cu)
    actor = khung.add_mesh(luoi, **tuy_chon)
    for thanh_mau in khung.scalar_bars.values():        # phông mặc định của VTK thiếu chữ có dấu (ệ, ớ...) -> dùng phông có sẵn của matplotlib
        for chu in (thanh_mau.GetTitleTextProperty(), thanh_mau.GetLabelTextProperty()):
            chu.SetFontFamily(4)                        # 4 = VTK_FONT_FILE
            chu.SetFontFile(_PHONG)
    return actor


# ------------------------------------------------------------------ bản đồ minh hoạ (SỐ GIẢ, chỉ để thử đường ống)
def ban_do_minh_hoa(n_r=40, n_x=60):
    """
    Bản đồ GIẢ (thang khoảng 0..80, đơn vị tuỳ ý) có dạng giống mài mòn: mạnh ở mép dẫn và phía mũi cánh,
    mặt đẩy mạnh hơn mặt hút và có thêm một vệt giữa cánh. KHÔNG phải kết quả mô phỏng.
    """
    rR = np.linspace(0.2, 1.0, n_r)
    xc = np.linspace(0.0, 1.0, n_x)
    Rg, Xg = np.meshgrid(rR, xc, indexing="ij")
    vet = np.exp(-((Xg - 0.6)/0.18)**2)*np.exp(-((Rg - 0.78)/0.12)**2)
    return {"rR": rR, "xc": xc, "day": 100.0*Rg**2*(0.8*np.exp(-Xg/0.10) + 0.7*vet), "hut": 100.0*Rg**2*0.5*np.exp(-Xg/0.08)}


if __name__ == "__main__":                              # thử nhanh:  python ban_do_nhiet_v2.py Blade1.stl Blade2.stl Blade3.stl Hub.stl
    import sys
    luoi, V = chuan_bi(sys.argv[1:])
    td = toa_do_canh(V, luoi)
    print("so canh %d | hub %.3f R | quay %s | nuoc chay theo %s (doan theo do cong: %s) | %d/%d dinh nam tren canh"
          % (td["Z"], td["xh"], td["chieu_quay"], td["huong_dong"], td["huong_dong_theo_do_cong"],
             int(np.isfinite(td["xc"]).sum()), luoi.n_points))
    luoi["mon"] = ap_ban_do(td, ban_do_minh_hoa())
    khung = pv.Plotter()
    khung.set_background("#e6e6e6")
    to_mau(khung, luoi, "mon", tieu_de="mòn (số minh hoạ)")
    khung.show()
