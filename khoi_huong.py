# -*- coding: utf-8 -*-
"""
khoi_huong.py — KHỐI ĐIỀU HƯỚNG HÌNH CHÂN VỊT ở góc trên bên phải khung 3D (cách dùng như NaviCube của FreeCAD).

Hình: hub trụ vát hai đầu + 4 cánh thon, xoay theo hệ trục của chân vịt đang hiện:
    Tip            mũi của cánh tham chiếu (cánh 1): nhìn dọc cánh từ ngoài vào
    Leading Edge   cánh nằm về phía MÉP DẪN của cánh Tip (theo chiều quay)
    Trailing Edge  cánh nằm về phía MÉP THOÁT
    Forward Hub    đầu hub phía mũi tàu (thượng lưu)      Aft Hub   đầu hub phía đuôi tàu (hạ lưu)
Nhìn từ Tip (lên trên = Aft Hub): trái = Leading Edge, phải = Trailing Edge, dưới = Forward Hub.
Nhìn từ Forward Hub (lên trên = Tip): trái = Leading Edge, phải = Trailing Edge.

Bấm vào một cánh hoặc một nhãn -> nhìn từ phía đó. Mặt đầu hub -> nhìn dọc trục. Vành vát và thân hub -> các góc
chéo 45° (đủ 26 hướng như NaviCube). Tam giác: xoay từng nấc. Mũi tên cong: lăn quanh hướng nhìn. Chấm tròn: lật
ra phía sau. Khối nhỏ: góc chéo và vừa khung. Rê chuột lên vùng nào thì vùng đó (và mọi chỗ cùng hướng) sáng lên.

Cách dùng (trong __init__ của cửa sổ, SAU khi tạo self.khung3d):
    self.khoi = KhoiHuong(self.khung3d)
    self.khoi.dat_khung(sau=(0, 0, 1), tip=(1, 0, 0), quay_phai=True)   # khi biết trục, cánh 1, chiều quay
    self.khoi.nhin("tip")                                              # hoặc nhin_theo(vectơ trong toạ độ thế giới)
"""
import numpy as np
import pyvista as pv
from scipy.spatial import HalfspaceIntersection
import vtkmodules.vtkRenderingFreeType  # noqa: F401  (cần cho chữ 2D)
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette
from vtkmodules.vtkRenderingCore import (vtkRenderer, vtkActor, vtkPolyDataMapper, vtkActor2D, vtkTextActor,
                                         vtkPolyDataMapper2D, vtkCellPicker, vtkCoordinate)

# ---- màu (0..255) ----
MAU_MAT  = (214, 214, 214)
MAU_VIEN = (38, 38, 38)
MAU_CHU  = (18, 18, 18)
MAU_SANG = (150, 205, 240)      # khi rê chuột
MAU_NUT  = (122, 122, 122)

# ---- kích thước hình (đơn vị của khung nhỏ: nửa chiều cao khung = 3) ----
R_TIP, R_HUB = 2.0, 0.80        # bán kính mũi cánh, bán kính hub
L_HUB, VAT_HUB = 0.80, 0.24     # nửa chiều dài phần trụ của hub, cỡ vát 45° ở hai đầu
CANH_GOC = (0.46, 0.50)         # (nửa rộng theo phương tiếp tuyến, nửa cao theo trục) của cánh tại r = R_HUB
CANH_MUI = (0.20, 0.18)         # ... tại mũi cánh
VAT_CANH, VAT_MUI = 0.07, 0.07  # vát 4 cạnh dọc cánh, vát mép mũi cánh
N_HUB = 48                      # số mặt quanh hub (bội của 16 để ranh giới 22.5° rơi đúng cạnh mặt)
R_NHAN = 1.55                   # nhãn cánh đặt ở giữa thân cánh, lệch ra mũi một chút

# hệ toạ độ RIÊNG của khối: X = mũi cánh tham chiếu (Tip), Z = trục quay hướng về phía đuôi (Aft), Y = Z × X
HUONG_TEN = ("tip", "doi_dien", "sau", "truoc", "dan", "thoat", "cheo")


def _da_dien(nua_kg, diem_trong):
    """Khối lồi giao của các nửa không gian A·x + b ≤ 0 (mỗi hàng [A, b]) -> (đỉnh, danh sách đa giác).
    Nửa không gian không chạm khối (thừa) thì bỏ."""
    nua_kg = np.asarray(nua_kg, float)
    dinh = HalfspaceIntersection(nua_kg, np.asarray(diem_trong, float)).intersections
    dinh = np.unique(np.round(dinh, 9), axis=0)
    mat = []
    for h in nua_kg:
        A, b = h[:3], h[3]
        k = np.linalg.norm(A)
        idx = np.where(np.abs(dinh @ A + b) / k < 1e-6)[0]
        if len(idx) < 3:
            continue
        n = A / k
        tam = dinh[idx].mean(0)
        a = np.cross(n, (1, 0, 0) if abs(n[0]) < 0.9 else (0, 1, 0)); a /= np.linalg.norm(a)
        c = np.cross(n, a)
        goc = np.arctan2((dinh[idx] - tam) @ c, (dinh[idx] - tam) @ a)
        mat.append(idx[np.argsort(goc)])
    return dinh, mat


def _canh_x():
    """Một cánh dọc trục +X: khối thon (hẹp dần ra mũi) vát 4 cạnh dọc và vát quanh mũi."""
    (w0, h0), (w1, h1) = CANH_GOC, CANH_MUI
    sw, sh = (w1 - w0) / (R_TIP - R_HUB), (h1 - h0) / (R_TIP - R_HUB)
    cw, ch = w0 - sw * R_HUB, h0 - sh * R_HUB              # nửa rộng / nửa cao ngoại suy về x = 0
    kg = [[1, 0, 0, -R_TIP], [-1, 0, 0, 0.25]]               # mặt mũi; gốc cánh chìm trong hub
    for s in (1, -1):
        kg += [[-sw, s, 0, -cw], [-sh, 0, s, -ch],             # 4 mặt bên thon
               [1, s, 0, -(R_TIP + w1 - VAT_MUI)], [1, 0, s, -(R_TIP + h1 - VAT_MUI)]]
        for t in (1, -1):
            kg += [[-(sw + sh), s, t, -(cw + ch - VAT_CANH)],
                   [1, s, t, -(R_TIP + w1 + h1 - 2.4 * VAT_MUI)]]
    return _da_dien(kg, (1.0, 0.0, 0.0))


def _huong_phuong_vi(phi):
    """Góc phương vị (rad) -> hướng nguyên gần nhất trong 8 hướng 45° trên mặt phẳng XY, ví dụ (1, 0) hay (1, -1)."""
    k = int(round(phi / (np.pi / 4))) % 8
    return int(round(np.cos(k * np.pi / 4))), int(round(np.sin(k * np.pi / 4)))


def tao_hinh():
    """Hub + 4 cánh trong hệ toạ độ riêng. Trả về (PolyData, mảng hướng nguyên (n_ô, 3) của từng ô).
    Hướng của ô = phía camera sẽ đặt khi bấm vào ô đó."""
    diem, da_giac, huong = [], [], []

    # hub: 4 vòng đỉnh (đầu trước, mép trụ trước, mép trụ sau, đầu sau)
    g = np.linspace(0, 2 * np.pi, N_HUB, endpoint=False)
    for z, r in ((-(L_HUB + VAT_HUB), R_HUB - VAT_HUB), (-L_HUB, R_HUB), (L_HUB, R_HUB), (L_HUB + VAT_HUB, R_HUB - VAT_HUB)):
        diem.append(np.column_stack([r * np.cos(g), r * np.sin(g), np.full(N_HUB, z)]))
    vong = [np.arange(N_HUB) + k * N_HUB for k in range(4)]
    da_giac.append(vong[0][::-1]); huong.append((0, 0, -1))                     # mặt đầu trước
    da_giac.append(vong[3]);       huong.append((0, 0, 1))                      # mặt đầu sau
    for i in range(N_HUB):
        j = (i + 1) % N_HUB
        hx, hy = _huong_phuong_vi((i + 0.5) * 2 * np.pi / N_HUB)
        for k, hz in ((0, -1), (1, 0), (2, 1)):                                 # vát trước, thân trụ, vát sau
            da_giac.append([vong[k][i], vong[k][j], vong[k + 1][j], vong[k + 1][i]])
            huong.append((hx, hy, hz))

    # 4 cánh: xoay cánh +X đi 0°, 90°, 180°, 270° quanh Z
    dinh_c, mat_c = _canh_x()
    for q, (bx, by) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
        lech = sum(len(p) for p in diem)
        quay = np.array([[bx, -by, 0], [by, bx, 0], [0, 0, 1]], float)
        diem.append(dinh_c @ quay.T)
        for m in mat_c:
            da_giac.append(m + lech); huong.append((bx, by, 0))                 # cả cánh = một hướng

    faces = np.concatenate([[len(m), *m] for m in da_giac])
    return pv.PolyData(np.vstack(diem), faces), np.array(huong, int)


def _actor(mesh, mau=None):
    m = vtkPolyDataMapper(); m.SetInputData(mesh)
    a = vtkActor(); a.SetMapper(m)
    if mau is not None:
        m.ScalarVisibilityOff()
        a.GetProperty().SetColor(*[c / 255 for c in mau])
    return a


def _actor2d(diem, da_giac):
    """Hình 2D trong toạ độ chuẩn hoá của khung (0..1), vẽ đè lên trên."""
    pts = np.column_stack([np.asarray(diem, float), np.zeros(len(diem))])
    pd = pv.PolyData(pts, np.concatenate([[len(g), *g] for g in da_giac]))
    c = vtkCoordinate(); c.SetCoordinateSystemToNormalizedViewport()
    m = vtkPolyDataMapper2D(); m.SetInputData(pd); m.SetTransformCoordinate(c)
    a = vtkActor2D(); a.SetMapper(m)
    a.GetProperty().SetColor(*[k / 255 for k in MAU_NUT])
    return a


def _tam_giac(cu, cv, goc_do, r=0.052):
    g = np.radians(goc_do + np.array([0, 125, 235]))
    return [(cu + r * np.cos(t), cv + r * np.sin(t)) for t in g], [[0, 1, 2]]


def _mui_ten_cong(g0, g1, r=0.405, day=0.034, dau=0.070, n=14):
    """Cung tròn tâm (0.5, 0.5) từ góc g0 đến g1 (độ), đầu mũi tên ở phía g1."""
    huong = 1 if g1 > g0 else -1
    g = np.radians(np.linspace(g0, g1, n))
    trong = [(0.5 + (r - day / 2) * np.cos(t), 0.5 + (r - day / 2) * np.sin(t)) for t in g]
    ngoai = [(0.5 + (r + day / 2) * np.cos(t), 0.5 + (r + day / 2) * np.sin(t)) for t in g]
    diem = trong + ngoai
    da_giac = [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)]
    t1 = np.radians(g1); t2 = t1 + huong * dau / r
    k = len(diem)
    diem += [(0.5 + (r - day * 1.25) * np.cos(t1), 0.5 + (r - day * 1.25) * np.sin(t1)),
             (0.5 + (r + day * 1.25) * np.cos(t1), 0.5 + (r + day * 1.25) * np.sin(t1)),
             (0.5 + r * np.cos(t2), 0.5 + r * np.sin(t2))]
    da_giac.append([k, k + 1, k + 2])
    return diem, da_giac


def _hinh_tron(cu, cv, r=0.036, n=28):
    g = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cu + r * np.cos(t), cv + r * np.sin(t)) for t in g], [list(range(n))]


def _khoi_nho(cu, cv, r=0.046, ho=0.10):
    """Biểu tượng khối lập phương nhìn chéo: 3 hình thoi."""
    dinh = [(cu + r * np.cos(np.radians(a)), cv + r * np.sin(np.radians(a))) for a in range(30, 390, 60)]
    diem, da_giac = [], []
    for i in (0, 2, 4):                                      # mỗi mặt: tâm + 3 đỉnh liên tiếp
        q = np.array([(cu, cv), dinh[i - 1], dinh[i], dinh[(i + 1) % 6]])
        q = q.mean(0) + (q - q.mean(0)) * (1 - ho)           # co lại để hở khe giữa 3 mặt
        k = len(diem); diem += [tuple(x) for x in q]; da_giac.append([k, k + 1, k + 2, k + 3])
    return diem, da_giac


class KhoiHuong:
    def __init__(self, plotter, buoc=45.0):
        """plotter: pv.Plotter hoặc QtInteractor. buoc: số độ mỗi lần bấm nút xoay."""
        self.pl, self.buoc = plotter, float(buoc)
        self._dang_sang = None
        self._co_chu = 11

        # renderer riêng ở lớp trên, góc trên bên phải
        self.ren = vtkRenderer(); self.ren.SetLayer(1); self.ren.InteractiveOff()
        rw = plotter.render_window
        rw.SetNumberOfLayers(max(2, rw.GetNumberOfLayers())); rw.AddRenderer(self.ren)
        cam = self.ren.GetActiveCamera(); cam.ParallelProjectionOn(); cam.SetParallelScale(3.0)

        # hình chân vịt: mặt (có tô sáng từng ô) + đường viền ngoài và cạnh gãy (theo camera)
        self.luoi, self.huong_o = tao_hinh()
        self.khoa_o = [tuple(h) for h in self.huong_o]
        self.luoi.cell_data["mau"] = np.tile(np.array(MAU_MAT, np.uint8), (self.luoi.n_cells, 1))
        self.luoi.cell_data.active_scalars_name = "mau"
        self.a_hinh = _actor(self.luoi)
        m = self.a_hinh.GetMapper(); m.SetScalarModeToUseCellData(); m.SetColorModeToDirectScalars()
        m.SetResolveCoincidentTopologyToPolygonOffset()
        pr = self.a_hinh.GetProperty(); pr.SetAmbient(0.78); pr.SetDiffuse(0.28); pr.SetSpecular(0.0)
        self.ren.AddActor(self.a_hinh)

        vien = vtkPolyDataSilhouette()
        vien.SetInputData(self.luoi); vien.SetCamera(cam); vien.SetProp3D(self.a_hinh)
        vien.SetEnableFeatureAngle(1); vien.SetFeatureAngle(25.0); vien.BorderEdgesOff()
        mv = vtkPolyDataMapper(); mv.SetInputConnection(vien.GetOutputPort())
        self.a_vien = vtkActor(); self.a_vien.SetMapper(mv)
        pv_ = self.a_vien.GetProperty(); pv_.SetColor(*[c / 255 for c in MAU_VIEN]); pv_.SetLineWidth(1.5); pv_.LightingOff()
        self.ren.AddActor(self.a_vien)

        # nhãn chữ 2D gắn vào điểm 3D (luôn quay về phía người xem, cỡ chữ theo khung)
        self.nhan = {}
        for ten in ("tip", "dan", "thoat", "sau", "truoc"):
            t = vtkTextActor()
            p = t.GetTextProperty()
            p.BoldOn(); p.SetColor(*[c / 255 for c in MAU_CHU]); p.SetLineSpacing(0.95)
            p.SetBackgroundColor(*[c / 255 for c in MAU_MAT]); p.SetBackgroundOpacity(0.55)  # nền mờ: chữ không lẫn vào nét viền
            p.SetJustificationToCentered(); p.SetVerticalJustificationToCentered()
            t.GetPositionCoordinate().SetCoordinateSystemToWorld()
            self.ren.AddViewProp(t)
            self.nhan[ten] = t
        self._chieu = vtkCoordinate(); self._chieu.SetCoordinateSystemToWorld()

        # nút 2D quanh hình: tên -> (tâm u, tâm v, bán kính bấm)
        hinh = {
            "len":       (_tam_giac(0.50, 0.915, 90),   (0.50, 0.915, 0.07)),
            "xuong":     (_tam_giac(0.50, 0.085, -90),  (0.50, 0.085, 0.07)),
            "trai":      (_tam_giac(0.085, 0.50, 180),  (0.085, 0.50, 0.07)),
            "phai":      (_tam_giac(0.915, 0.50, 0),    (0.915, 0.50, 0.07)),
            "lan_trai":  (_mui_ten_cong(113, 148),      (0.5 + 0.405 * np.cos(np.radians(135)), 0.5 + 0.405 * np.sin(np.radians(135)), 0.085)),
            "lan_phai":  (_mui_ten_cong(67, 32),        (0.5 + 0.405 * np.cos(np.radians(45)), 0.5 + 0.405 * np.sin(np.radians(45)), 0.085)),
            "mat_sau":   (_hinh_tron(0.915, 0.915),     (0.915, 0.915, 0.055)),
            "goc_cheo":  (_khoi_nho(0.875, 0.125),      (0.875, 0.125, 0.065)),
        }
        self.nut, self.a_nut = {}, {}
        for ten, ((diem, da_giac), vung) in hinh.items():
            self.nut[ten] = vung
            self.a_nut[ten] = _actor2d(diem, da_giac)
            self.ren.AddViewProp(self.a_nut[ten])

        self.picker = vtkCellPicker(); self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOn(); self.picker.AddPickList(self.a_hinh)

        self.dat_khung()                                     # mặc định: trục z, nước chảy về +z, cánh 1 ở +x, quay phải

        plotter.renderer.AddObserver("StartEvent", self._dong_bo)
        iren = getattr(plotter.iren, "interactor", None) if plotter.iren is not None else None
        if iren is not None:
            self._tag = iren.AddObserver("LeftButtonPressEvent", self._khi_bam, 10.0)
            iren.AddObserver("MouseMoveEvent", self._khi_di_chuot, 10.0)
        self._iren = iren
        self._dong_bo()

    # ---- hệ trục của chân vịt ----
    def dat_khung(self, sau=(0, 0, 1), tip=(1, 0, 0), quay_phai=True, ve_lai=False):
        """sau: hướng trục quay về phía đuôi tàu (chiều nước chảy qua chân vịt). tip: hướng từ trục ra cánh tham chiếu
        (chỉ lấy phần vuông góc với trục). quay_phai: chân vịt quay phải (nhìn từ đuôi tàu: cùng chiều kim đồng hồ)."""
        a = np.asarray(sau, float); a /= np.linalg.norm(a)
        r = np.asarray(tip, float); r = r - (r @ a) * a
        if np.linalg.norm(r) < 1e-9:                         # tip song song trục: lấy tạm một hướng vuông góc
            r = np.cross(a, (1, 0, 0) if abs(a[0]) < 0.9 else (0, 1, 0))
        r /= np.linalg.norm(r)
        self.M = np.column_stack([r, np.cross(a, r), a])     # cột = X, Y, Z của hệ riêng trong toạ độ thế giới
        self.quay_phai = bool(quay_phai)
        # quay phải: vectơ quay = −Z, cánh Tip đi về phía −Y -> mép dẫn nhìn về −Y
        self.s_dan = -1 if self.quay_phai else 1
        mt = vtkMatrix4x4()
        for i in range(3):
            for j in range(3):
                mt.SetElement(i, j, self.M[i, j])
        self.a_hinh.SetUserMatrix(mt)
        self.a_vien.SetUserMatrix(mt)
        neo ={"tip": ((1, 0, 0), "Tip"), "dan": ((0, self.s_dan, 0), "Leading\nEdge"),
               "thoat": ((0, -self.s_dan, 0), "Trailing\nEdge"), "sau": ((0, 0, 1), "Aft\nHub"),
               "truoc": ((0, 0, -1), "Forward\nHub")}
        self._neo = {}
        for ten, (h, chu) in neo.items():
            h = np.array(h, float)
            vi_tri = h * (R_NHAN if h[2] == 0 else L_HUB + 0.5 * VAT_HUB)
            self.nhan[ten].SetInput(chu)
            self.nhan[ten].GetPositionCoordinate().SetValue(*(self.M @ vi_tri))
            self._neo[ten] = (tuple(int(c) for c in h), chu)
        if ve_lai:
            self.pl.render()

    def huong(self, ten):
        """Hướng camera (toạ độ thế giới) của một hướng nhìn có tên: tip, doi_dien, sau, truoc, dan, thoat, cheo."""
        d = {"tip": (1, 0, 0), "doi_dien": (-1, 0, 0), "sau": (0, 0, 1), "truoc": (0, 0, -1),
             "dan": (0, self.s_dan, 0), "thoat": (0, -self.s_dan, 0), "cheo": (1, self.s_dan, 1)}[ten]
        return self.M @ np.asarray(d, float)

    # ---- đồng bộ với camera chính, gọi trước mỗi lần vẽ ----
    def _dong_bo(self, *_):
        w, h = self.pl.render_window.GetSize()
        if w < 2 or h < 2:
            return
        s = min(float(np.clip(0.30 * min(w, h), 150, 300)), w, h)     # khung vuông, cỡ theo cửa sổ
        self.ren.SetViewport(1 - s / w, 1 - s / h, 1, 1)
        c0 = self.pl.renderer.GetActiveCamera()
        d = np.array(c0.GetPosition()) - np.array(c0.GetFocalPoint())
        d /= np.linalg.norm(d)
        c = self.ren.GetActiveCamera()
        c.SetFocalPoint(0, 0, 0); c.SetPosition(*(10 * d)); c.SetViewUp(*c0.GetViewUp())
        c.SetClippingRange(1, 20)

        # nhãn: chỉ hiện khi phần mang nhãn không bị hub che; cỡ chữ theo cỡ khung
        self._co_chu = int(np.clip(round(s / 24), 9, 13))
        dr = self.M.T @ d                                    # hướng nhìn trong hệ riêng
        for ten, t in self.nhan.items():
            h = np.array(self._neo[ten][0], float)
            hien = (dr @ h > -0.25) if h[2] != 0 else (dr @ h > -0.55)
            t.SetVisibility(bool(hien))
            t.GetTextProperty().SetFontSize(self._co_chu)

    # ---- tìm xem điểm (x, y) trên màn hình trúng cái gì ----
    def tim(self, x, y):
        self._dong_bo()                                      # chắc chắn hình đang khớp với camera chính
        ox, oy = self.ren.GetOrigin(); w, h = self.ren.GetSize()
        if w < 2 or h < 2 or not (ox <= x < ox + w and oy <= y < oy + h):
            return None
        u, v = (x - ox) / w, (y - oy) / h
        for ten, (cu, cv, r) in self.nut.items():
            if np.hypot(u - cu, v - cv) < r:
                return ("nut", ten)
        for ten, t in self.nhan.items():                     # bấm thẳng vào chữ
            if not t.GetVisibility():
                continue
            self._chieu.SetValue(*t.GetPositionCoordinate().GetValue())
            cx, cy = self._chieu.GetComputedDoubleDisplayValue(self.ren)
            dong = self._neo[ten][1].split("\n")
            nua_r = 0.32 * self._co_chu * max(len(s) for s in dong) + 2
            nua_c = 0.62 * self._co_chu * len(dong) + 1
            if abs(x - cx) < nua_r and abs(y - cy) < nua_c:
                return ("vung", self._neo[ten][0])
        if self.picker.Pick(x, y, 0, self.ren) and self.picker.GetCellId() >= 0:
            return ("vung", self.khoa_o[self.picker.GetCellId()])
        return None

    # ---- hành động ----
    def bam(self, x, y):
        """Xử lý một lần bấm tại (x, y). Trả về thứ đã trúng, hoặc None."""
        trung = self.tim(x, y)
        if trung is None:
            return None
        loai, gia_tri = trung
        if loai == "vung":
            self.nhin_theo(self.M @ np.asarray(gia_tri, float))
        else:
            b = self.buoc
            {"len": lambda: self.xoay(doc=b), "xuong": lambda: self.xoay(doc=-b),
             "trai": lambda: self.xoay(ngang=-b), "phai": lambda: self.xoay(ngang=b),
             "lan_trai": lambda: self.xoay(lan=b), "lan_phai": lambda: self.xoay(lan=-b),
             "mat_sau": lambda: self.xoay(ngang=180),
             "goc_cheo": self.goc_cheo}[gia_tri]()
        return trung

    def nhin_theo(self, n):
        """Đặt camera ở phía n (toạ độ thế giới), nhìn về tâm; giữ nguyên độ zoom.
        Phía trên màn hình = Aft Hub; khi nhìn dọc trục thì phía trên = Tip."""
        n = np.asarray(n, float); n /= np.linalg.norm(n)
        cam = self.pl.renderer.GetActiveCamera()
        tieu_diem = np.array(cam.GetFocalPoint())
        cam.SetPosition(*(tieu_diem + n * cam.GetDistance()))
        len_ = self.M[:, 2] if abs(n @ self.M[:, 2]) < 0.99 else self.M[:, 0]
        cam.SetViewUp(*len_); cam.OrthogonalizeViewUp()
        self._ve_lai()

    def nhin(self, ten):
        """Nhìn theo một hướng có tên (xem huong())."""
        self.nhin_theo(self.huong(ten))

    def xoay(self, ngang=0.0, doc=0.0, lan=0.0):
        cam = self.pl.renderer.GetActiveCamera()
        cam.Azimuth(ngang); cam.Elevation(doc); cam.OrthogonalizeViewUp(); cam.Roll(lan)
        self._ve_lai()

    def goc_cheo(self):
        self.nhin("cheo")
        self.pl.reset_camera()
        self._ve_lai()

    def _ve_lai(self):
        self.pl.renderer.camera_set = True                   # báo pyvista: camera đã được đặt, đừng tự đặt lại
        self.pl.renderer.ResetCameraClippingRange()
        self.pl.render()

    # ---- đổi màu khi rê chuột ----
    def re_chuot(self, x, y):
        moi = self.tim(x, y)
        if moi == self._dang_sang:
            return
        self._dang_sang = moi
        mau = np.tile(np.array(MAU_MAT, np.uint8), (self.luoi.n_cells, 1))
        if moi is not None and moi[0] == "vung":
            mau[[k == moi[1] for k in self.khoa_o]] = MAU_SANG
        self.luoi.cell_data["mau"] = mau
        self.luoi.cell_data.active_scalars_name = "mau"
        for ten, a in self.a_nut.items():
            sang = moi is not None and moi == ("nut", ten)
            a.GetProperty().SetColor(*[k / 255 for k in (MAU_SANG if sang else MAU_NUT)])
        self.pl.render()

    # ---- sự kiện chuột ----
    def _khi_bam(self, obj, su_kien):
        if self.bam(*obj.GetEventPosition()) is not None:
            obj.GetCommand(self._tag).AbortFlagOn()          # không cho khung 3D bắt đầu xoay

    def _khi_di_chuot(self, obj, su_kien):
        self.re_chuot(*obj.GetEventPosition())


if __name__ == "__main__":                                   # chạy thử riêng: python khoi_huong.py
    pl = pv.Plotter(); pl.set_background("#e6e6e6")
    pl.add_mesh(pv.ParametricTorus(ringradius=1.0, crosssectionradius=0.35), color="lightsteelblue")
    khoi = KhoiHuong(pl)
    pl.enable_parallel_projection()
    khoi.goc_cheo()
    pl.show()
