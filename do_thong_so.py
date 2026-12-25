# do_thong_so_v1.py — do thong so hinh hoc cua MOT canh chan vit tu file STL.
# Truc quay = truc z. Don vi met (tu doi neu STL la mm).
#   from do_thong_so_v1 import do_canh
#   tong_hop, bang_tram = do_canh(r"C:\CFD\stl_v11\Blade1.stl", Z=3)
# Chay truc tiep:  python do_thong_so_v1.py Blade1.stl 3
import sys
import numpy as np
import pandas as pd
import pyvista as pv
from shapely.geometry import Polygon, LineString
from scipy.spatial.distance import pdist, squareform

_tichphan = getattr(np, "trapezoid", None) or np.trapz      # numpy 2.x / 1.x

TRAM = np.round(np.r_[np.arange(0.25, 0.951, 0.05), 0.975], 3)   # cac tram r/R


def doc_canh(path):
    """Doc STL, gop dinh, doi mm->m neu can, xoay canh ve quanh goc theta = 0."""
    mesh = pv.read(path).triangulate().clean()
    p = np.array(mesh.points, float)
    if np.hypot(p[:, 0], p[:, 1]).max() > 5.0:              # R > 5 m: chac chan la mm
        p *= 0.001
    a = -np.arctan2(p[:, 1].mean(), p[:, 0].mean())         # dua trong tam ve truc +x
    ca, sa = np.cos(a), np.sin(a)
    p[:, 0], p[:, 1] = ca * p[:, 0] - sa * p[:, 1], sa * p[:, 0] + ca * p[:, 1]
    mesh.points = p
    mesh.point_data["r"] = np.hypot(p[:, 0], p[:, 1])
    return mesh


def cat_tiet_dien(mesh, r0):
    """Giao tuyen cua canh voi mat tru ban kinh r0 -> day diem co thu tu (N, 3)."""
    c = mesh.contour(isosurfaces=[r0], scalars="r")
    if c.n_points < 10:
        return None
    c = c.strip(join=True, max_length=100000)
    lines, i, tot = c.lines, 0, None
    while i < len(lines):                                   # lay duong lien dai nhat
        n = lines[i]
        if tot is None or n > len(tot):
            tot = lines[i + 1:i + 1 + n]
        i += n + 1
    return c.points[tot]


def do_tiet_dien(P, r0):
    """Trai phang mat tru (s = r0*theta, z) roi do chord, pitch, do day, vi tri giua chord."""
    s = r0 * np.arctan2(P[:, 1], P[:, 0])
    pts = np.column_stack([s, P[:, 2]])
    D = squareform(pdist(pts))
    i, j = np.unravel_index(D.argmax(), D.shape)            # mep vao / mep ra
    A, B, chord = pts[i], pts[j], D[i, j]
    phi = np.arctan2(abs(B[1] - A[1]), abs(B[0] - A[0]))    # goc pitch
    giua = 0.5 * (A + B)

    da_giac = Polygon(pts).buffer(0)
    u = (B - A) / chord
    n = np.array([-u[1], u[0]])
    t_max = 0.0
    for xc in np.linspace(0.02, 0.98, 97):                  # do day vuong goc chord
        M = A + xc * chord * u
        t_max = max(t_max, da_giac.intersection(LineString([M - n * chord, M + n * chord])).length)

    return {"c": chord, "P": 2 * np.pi * r0 * np.tan(phi), "t": t_max,
            "theta_giua": giua[0] / r0, "z_giua": giua[1]}


def do_canh(path, Z=4, xh=0.2, tram=TRAM):
    """Tra ve (tong_hop: dict, bang_tram: DataFrame).
    Z = so canh, xh = ti so hub d/D (dung khi tich phan Ae/A0)."""
    mesh = doc_canh(path)
    R = float(mesh["r"].max())
    D = 2 * R
    dong = []
    for x in tram:
        P = cat_tiet_dien(mesh, x * R)
        if P is None:
            continue
        m = do_tiet_dien(P, x * R)
        dong.append({"rR": x, "c_D": m["c"] / D, "P_D": m["P"] / D, "t_D": m["t"] / D,
                     "t_c": m["t"] / m["c"], "skew_deg": np.degrees(m["theta_giua"]),
                     "z_giua_D": m["z_giua"] / D})
    b = pd.DataFrame(dong)
    b["skew_deg"] -= b["skew_deg"].iloc[0]                  # skew tinh tu tram trong cung

    tai07 = lambda cot: float(np.interp(0.7, b["rR"], b[cot]))
    # Ae/A0 = Z * tich phan chord dr / (pi R^2); keo dai ve hub (chord tram dau) va ve mui (chord = 0)
    x_tp = np.r_[xh, b["rR"], 1.0]
    c_tp = np.r_[b["c_D"].iloc[0], b["c_D"], 0.0] * D
    AeA0 = Z * _tichphan(c_tp, x_tp * R) / (np.pi * R**2)
    rake = np.degrees(np.arctan(np.polyfit(b["rR"] * R, b["z_giua_D"] * D, 1)[0]))

    tong_hop = {"R_m": R, "Z": Z, "PD_07": tai07("P_D"), "AeA0": float(AeA0),
                "skew_deg": float(b["skew_deg"].abs().max()), "tD_07": tai07("t_D"),
                "tc_07": tai07("t_c"), "cD_07": tai07("c_D"), "rake_deg": float(rake),
                "so_tram": len(b)}
    return tong_hop, b


if __name__ == "__main__":
    duong_dan = sys.argv[1] if len(sys.argv) > 1 else "canh_thu.stl"
    so_canh = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    th, bang = do_canh(duong_dan, Z=so_canh)
    print(bang.round(4).to_string(index=False))
    print()
    for k, v in th.items():
        print("  %-9s %s" % (k, round(v, 4) if isinstance(v, float) else v))
