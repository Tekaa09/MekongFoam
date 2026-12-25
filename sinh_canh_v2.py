# -*- coding: utf-8 -*-
"""
sinh_canh_v2.py — VẼ CHÂN VỊT TỪ BẢNG THAM SỐ, KHÔNG CẦN FreeCAD, ĐÚNG CHIỀU.

KHÁC v1 Ở ĐÂU
  v1 (và macro Propeller_Builder_v22) đặt mặt cắt NGƯỢC theo chiều dây cung: mép dẫn thiết kế (đầu tròn, x = 0)
  nằm về phía θ lớn và z lớn. Trong case CFD của dự án (nước chảy theo +z, omega âm quanh trục z) thì đó là
  phía SAU: nước gặp mép thoát trước. v2 đổi một dòng trong place_section để mép dẫn nằm đúng phía trước.
  Mọi thứ khác (bảng mặt cắt, chia lát, bước, dây cung, bề dày, thể tích) giữ nguyên như v1.

QUY ƯỚC CHIỀU CỦA v2 (mặc định khớp với case CFD: Uinlet = (0 0 VA), axis (0 0 1), omega âm)
  - Trục quay là trục z. Nước chảy theo +z, tức mũi tàu ở phía -z, đuôi tàu ở phía +z.
  - Chân vịt quay phải: đứng sau đuôi tàu (phía +z) nhìn tới thì thấy nó quay cùng chiều kim đồng hồ = omega ÂM quanh +z.
  - Mép dẫn (đầu tròn của mặt cắt) đi trước theo chiều quay và nằm về phía thượng lưu (-z).
  - Lưng (mặt hút, mặt vồng) quay về thượng lưu (-z); mặt đẩy quay về hạ lưu (+z).
  - Độ nghiêng dương = nghiêng về hạ lưu (+z). Cột độ xiên (sk) và cờ SKEW_INDUCED_RAKE giữ nguyên công thức của v1.
  Đổi quy ước bằng tham số: huong_dong="-z" (nước chảy theo -z), quay_phai=False (chân vịt quay trái).
  Hàm kiem_tra_chieu() tự kiểm lại các điều trên; kết quả nằm trong cv["chieu"].

Dùng nhanh:
    from sinh_canh_v2 import sinh_chan_vit, bang_4119, bang_mau, luu_stl
    cv = sinh_chan_vit(bang_4119(), kieu="table")          # DTMB 4119
    cv = sinh_chan_vit(bang_mau("H22"), kieu="bseries")    # B4-50 (tàu kéo H22)
    cv["canh"]      -> list pyvista.PolyData, mỗi cánh 1 lưới kín (đơn vị mét)
    cv["hub"]       -> pyvista.PolyData
    cv["chieu"]     -> dict: kết quả tự kiểm tra chiều, kèm dấu omega cần dùng trong CFD
    luu_stl(cv, "thu_muc")                                  # Blade1.stl ... Hub.stl

kieu = "table"   : NACA 66 (DTMB mod) + đường vồng a = 0.8   (cần cột tc, fc)
       "formula" : NACA 4 số + đường vồng parabol             (cần cột tc, fc)
       "bseries" : Wageningen B-series theo bản vẽ TL-74/H22  (cần cột tD; xg/mD, fLE, dTE)
"""
from ngon_ngu import tr                                            # chuỗi giao diện: tiếng Việt / tiếng Anh
import math
import os
import numpy as np
import pyvista as pv

# =====================================================================================
# 1. PHẦN TOÁN — chép từ Propeller_Builder_v22.FCMacro (đổi: App.Vector -> tuple,
#    biến toàn cục PROFILE_MODE -> tham số `kieu`, SCALE_D_MM -> tham số D_mm).
#    RIÊNG place_section ĐÃ SỬA so với macro (xem ghi chú trong hàm) — đây là chỗ duy nhất khác v1.
# =====================================================================================
N_CHORD      = 60          # điểm mỗi mặt profile
N_SPAN       = 40          # v12: 40 lát (v7-v11: 22)
C_TIP_MIN    = 0.030       # v12: [c/D] loft dừng khi chord PCHIP giảm tới mức này
TIP_CLUSTER  = 0.8         # v12: 0 = lát đều; 1 = dồn về mũi (sin). 0.8: không vọt lố, khâu kín ổn định
TIP_ROUND    = True        # v22: bo tròn mũi (chỉ áp dụng kieu = "bseries")
TIP_RA       = 0.95        # v22: từ đây ra mũi dùng lưới lát riêng (dày dần về mũi)
TIP_K        = 10          # v22: số lát trong vùng mũi
C_TIP_ROUND  = 0.004       # v22: [c/D] dây cung ở lát cuối (≈1.2 mm cỡ mô hình)
TOC_TIP_MAX  = 0.25        # v22: bề dày/dây cung tối đa gần mũi (giới hạn mềm)
DROP_TIP_RR  = 1.01        # v9: > 1.0 = GIỮ TẤT CẢ các trạm, kể cả r/R = 1.0.
SKEW_INDUCED_RAKE = True
CLOSE_TE     = False        # True = khép mép thoát (ổn định)
_N66_XOC  = [0.0000, 0.0050, 0.0075, 0.0125, 0.0250, 0.0500, 0.0750, 0.1000,
             0.1500, 0.2000, 0.2500, 0.3000, 0.3500, 0.4000, 0.4500, 0.5000,
             0.5500, 0.6000, 0.6500, 0.7000, 0.7500, 0.8000, 0.8500, 0.9000,
             0.9500, 0.9750, 1.0000]
_N66_TOT0 = [0.0000, 0.1330, 0.1624, 0.2088, 0.2932, 0.4132, 0.5050, 0.5814,
             0.7042, 0.8000, 0.8726, 0.9274, 0.9664, 0.9904, 1.0000, 0.9924,
             0.9692, 0.9306, 0.8766, 0.8070, 0.7224, 0.6220, 0.5064, 0.3754,
             0.2286, 0.1496, 0.0666]
_A08_YCF  = [0.0000, 0.0423, 0.0595, 0.0907, 0.1586, 0.2712, 0.3657, 0.4482,
             0.5869, 0.6993, 0.7905, 0.8635, 0.9202, 0.9615, 0.9881, 1.0000,
             0.9971, 0.9786, 0.9434, 0.8892, 0.8121, 0.7027, 0.5425, 0.3586,
             0.1713, 0.0823, 0.0000]
_A08_DYCF = [7.6300, 7.1490, 6.6170, 5.9440, 5.0230, 4.0830, 3.5150, 3.1000,
             2.4880, 2.0230, 1.6350, 1.2920, 0.9330, 0.6780, 0.3850, 0.0910,
            -0.2110,-0.5320,-0.8850,-1.2950,-1.8130,-2.7120,-3.5230,-3.7680,
            -3.6680,-3.4410,-3.0030]   # giá trị tại x=0 thực ra vô hạn
_A08_A    = 0.8
_A08_MAXF = 0.067943423879
MEANLINE_SRC = "table"    # "table" = bảng Brockett | "formula" = giải tích
def _pchip(xs, ys, xq):
    n = len(xs)
    h  = [xs[k+1]-xs[k] for k in range(n-1)]
    dl = [(ys[k+1]-ys[k])/h[k] for k in range(n-1)]
    d  = [0.0]*n
    for k in range(1, n-1):
        if dl[k-1]*dl[k] > 0:
            w1 = 2*h[k]+h[k-1]; w2 = h[k]+2*h[k-1]
            d[k] = (w1+w2)/(w1/dl[k-1]+w2/dl[k])
    def _end(h0, h1, d0, d1):
        dd = ((2*h0+h1)*d0 - h0*d1)/(h0+h1)
        if dd*d0 <= 0: return 0.0
        if d0*d1 < 0 and abs(dd) > abs(3*d0): return 3*d0
        return dd
    d[0]   = _end(h[0], h[1], dl[0], dl[1])
    d[n-1] = _end(h[n-2], h[n-3], dl[n-2], dl[n-3])
    out = []
    for x in xq:
        k = min(max(0, sum(1 for v in xs[1:-1] if v <= x)), n-2)
        t = (x-xs[k])/h[k]
        out.append((2*t**3-3*t**2+1)*ys[k] + (t**3-2*t**2+t)*h[k]*d[k]
                   + (-2*t**3+3*t**2)*ys[k+1] + (t**3-t**2)*h[k]*d[k+1])
    return out

def _interp1(xs, ys, xq):
    if xq <= xs[0]:  return ys[0]
    if xq >= xs[-1]: return ys[-1]
    for k in range(len(xs)-1):
        if xs[k] <= xq <= xs[k+1]:
            t = (xq-xs[k])/(xs[k+1]-xs[k])
            return ys[k] + t*(ys[k+1]-ys[k])
    return ys[-1]

def _cosine_spacing(n):
    return [0.5*(1.0-math.cos(math.pi*k/(n-1))) for k in range(n)]

def _meanline_a08(xs):
    a = _A08_A
    g = -1.0/(1-a) * (a**2*(math.log(a)/2 - 0.25) + 0.25)
    h =  1.0/(1-a) * ((1-a)**2*math.log(1-a)/2 - (1-a)**2/4) + g
    fof0, dfdx = [], []
    for x in xs:
        if x <= 0.0:
            fof0.append(0.0); dfdx.append(None); continue
        C1 = max(1-x, 1e-6); CA = a - x
        if abs(CA) < 1e-6: CA += 1e-5
        P = 0.5*CA**2*math.log(abs(CA)) - 0.5*C1**2*math.log(C1) + 0.25*(C1**2-CA**2)
        F = (P/(1-a) - x*math.log(x) + g - h*x)/(2*math.pi*(a+1))
        B = ((-CA*math.log(abs(CA)) + C1*math.log(C1))/(1-a) - math.log(x) - 1 - h)/(2*math.pi*(a+1))
        fof0.append(F/_A08_MAXF); dfdx.append(B/_A08_MAXF)
    if dfdx[0] is None:
        dfdx[0] = dfdx[1] + (dfdx[1]-dfdx[2])*(xs[1]-xs[0])/(xs[2]-xs[1])
    return fof0, dfdx

def _meanline_a08_table(xs):
    """Đường vồng a=0.8 tra từ bảng Brockett (giống hệt ANIL 2015)."""
    return _pchip(_N66_XOC, _A08_YCF, xs), _pchip(_N66_XOC, _A08_DYCF, xs)

def _thickness_naca66(xs, close_te=True):
    """
    t/t0 tra bảng Brockett.
    close_te=True: trừ dốc tuyến tính để mép thoát khép kín -> spline tuần
    hoàn dựng được wire 1 cạnh (ổn định nhất khi loft).
    close_te=False: giữ mép thoát TÙ đúng bản gốc (t/t0 = 0.0666); spline
    tuần hoàn sẽ bo tròn nhẹ chỗ đó — sai lệch dưới 1 mm, chấp nhận được.
    """
    tot0 = _pchip(_N66_XOC, _N66_TOT0, xs)
    if close_te:
        te = _N66_TOT0[-1]
        tot0 = [t - te*x for t, x in zip(tot0, xs)]
    return tot0

BS_R = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
_P_TE = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
_P_LE = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0]
_EM_H = [101, 88, 76, 65, 52, 40, 28, 19]           # H22 e_max [mm]
_EM_T = [85, 75, 65, 55, 45, 35, 25, 15]            # TL-74 e_max [mm]
_BTE_H = [[97, 88, 73, 54], [85, 76, 63, 45], [74, 66, 53, 36], [63, 56, 44, 28],
          [50, 44, 35, 21], [39, 34, 27, 16], [27, 24, 19, 11], [18, 17, 13, 9]]
_BTE_T = [[82, 74, 62, 45], [73, 65, 54, 38], [63, 56, 46, 31], [53, 47, 38, 24],
          [44, 38, 30, 18], [34, 30, 23, 14], [24, 21, 17, 10], [15, 13, 11, 7]]
_BLE_H = [[100, 95, 88, 75, 65, 58], [87, 83, 76, 64, 55, 48], [75, 71, 64, 54, 46, 40],
          [64, 60, 53, 44, 37, 32], [51, 47, 41, 33, 27, 23], [39, 36, 30, 23, 18, 14],
          [27, 24, 19, 14, 10, 7], [18, 17, 13, 9, 6, 4]]
_BLE_T = [[84, 80, 74, 63, 55, None], [74, 71, 64, 54, 47, None], [64, 61, 55, 46, 39, None],
          [54, 51, 45, 37, 31, None], [44, 41, 36, 29, 23, None], [34, 31, 26, 20, 15, None],
          [24, 21, 17, 12, 9, None], [15, 13, 11, 7, 5, None]]
_FTE_H = [[2, 6, 11, 18, 30], [0, 1, 5, 11, 22], [0, 0, 1, 5, 14], [0, 0, 0, 1, 6],
          [0, 0, 0, 0, 3], [0]*5, [0]*5, [0]*5]
_FTE_T = [[1, 5, 9, 15, 26], [0, 1, 4, 9, 19], [0, 0, 1, 4, 12], [0, 0, 0, 1, 5],
          [0, 0, 0, 0, 2], [0]*5, [0]*5, [0]*5]
_FLE_H = [[0, 2, 6, 14, 21, 26, 40], [0, 1, 4, 10, 15, 20, 33], [0, 0, 2, 6, 10, 14, 26],
          [0, 0, 0, 3, 5, 9, 20], [0, 0, 0, 0, 2, 4, 13], [0, 0, 0, 0, 0, 1, 6],
          [0, 0, 0, 0, 0, 0, 2], [0]*7]
_FLE_T = [[0, 2, 5, 11, 17, None, 34], [0, 1, 3, 8, 12, None, 28], [0, 0, 2, 5, 8, None, 22],
          [0, 0, 0, 2, 5, None, 17], [0, 0, 0, 0, 2, None, 11], [0, 0, 0, 0, 0, None, 6],
          [0, 0, 0, 0, 0, None, 2], [0]*7]
def _avg(a, b, ea, eb):
    out = []
    for i in range(len(a)):
        row = []
        for j in range(len(a[i])):
            va = a[i][j] / ea[i]
            vb = b[i][j] / eb[i] if b[i][j] is not None else None
            row.append(va if vb is None else 0.5*(va + vb))
        out.append(row)
    return out

BS_BTE = [[1.0] + r[:] + [None] for r in _avg(_BTE_H, _BTE_T, _EM_H, _EM_T)]      # p 0..1 (1 = mép, chưa định)
BS_BLE = [[1.0] + r[:] + [None] for r in _avg(_BLE_H, _BLE_T, _EM_H, _EM_T)]
BS_FTE = [[0.0] + r[:] for r in _avg(_FTE_H, _FTE_T, _EM_H, _EM_T)]
BS_FLE = [[0.0] + r[:] for r in _avg(_FLE_H, _FLE_T, _EM_H, _EM_T)]
BS_XT  = [0.35, 0.35, 0.35, 0.35, 0.389, 0.443, 0.479, 0.50]
def _pchip_bs(xs, ys, xq):
    n = len(xs); h = [xs[i+1]-xs[i] for i in range(n-1)]; dl = [(ys[i+1]-ys[i])/h[i] for i in range(n-1)]
    d = [0.0]*n
    for k in range(1, n-1):
        if dl[k-1]*dl[k] > 0:
            w1, w2 = 2*h[k]+h[k-1], h[k]+2*h[k-1]; d[k] = (w1+w2)/(w1/dl[k-1]+w2/dl[k])
    d[0] = dl[0]; d[-1] = dl[-1]
    out = []
    for x in xq:
        x = min(max(x, xs[0]), xs[-1])
        i = min(max(0, sum(1 for v in xs if v <= x) - 1), n-2); t = (x-xs[i])/h[i]
        h00, h10, h01, h11 = 2*t**3-3*t**2+1, t**3-2*t**2+t, -2*t**3+3*t**2, t**3-t**2
        out.append(h00*ys[i]+h10*h[i]*d[i]+h01*ys[i+1]+h11*h[i]*d[i+1])
    return out

def _row_at(table, r):
    """noi suy theo ban kinh (giu nguyen ngoai [0.2, 0.9])"""
    r = min(max(r, BS_R[0]), BS_R[-1])
    return [None if table[0][j] is None else _pchip_bs(BS_R, [table[i][j] for i in range(len(BS_R))], [r])[0]
            for j in range(len(table[0]))]

def section_bseries(rR, toc, fLE=0.10, dTE=0.06, n_te=24, n_le=34):
    """
    Tiet dien B-series 2D (x: 0 = mep dan, 1 = mep thoat; y/c, duong = mat hut).
    toc: e_max/c ; fLE: ban kinh mui / e_max ; dTE: be day mep thoat / e_max.
    Mui tron: be day gan mep dan = tron muot (mu 4) giua be day bang tra va hinh tron
    ban kinh rho dat tren duong trung binh -> tiep tuyen tron, khong co khac.
    Thu tu: mep thoat (hut) -> e_max -> MUI (1 diem) -> e_max -> mep thoat (day). SO DIEM CO DINH.
    """
    xt = _pchip_bs(BS_R, BS_XT, [min(max(rR, 0.2), 0.9)])[0]
    bte, ble = _row_at(BS_BTE, rR), _row_at(BS_BLE, rR)
    fte, fle = _row_at(BS_FTE, rR), _row_at(BS_FLE, rR)
    bte[-1] = fte[-1] + dTE
    ble[-1] = fle[-1]
    Bt = lambda p: _pchip_bs(_P_TE, bte, [p])[0]; Ft = lambda p: _pchip_bs(_P_TE, fte, [p])[0]
    Bl = lambda p: _pchip_bs(_P_LE, ble, [p])[0]; Fl = lambda p: _pchip_bs(_P_LE, fle, [p])[0]
    rho = fLE*toc
    # gan mep dan be day ~ sqrt(khoang cach) (mui elip): noi suy g = t/sqrt(1-p), roi t = g*sqrt(1-p)
    tj = [ble[j] - fle[j] for j in range(len(_P_LE) - 1)]
    gj = [tj[j]/math.sqrt(1 - _P_LE[j]) for j in range(len(tj))]
    g_edge = max(gj[-1] + (gj[-1] - gj[-2])*(1.0 - _P_LE[-2])/(_P_LE[-2] - _P_LE[-3]), 0.5*gj[-1])
    G = lambda p: _pchip_bs(_P_LE, gj + [g_edge], [p])[0]
    mj = [0.5*(ble[j] + fle[j]) for j in range(len(_P_LE) - 1)] + [fle[-1]]
    M = lambda p: _pchip_bs(_P_LE, mj, [p])[0]
    def le_pt(p):
        x = xt - p*xt
        m, t = M(p)*toc, max(G(p)*math.sqrt(max(1 - p, 0.0)), 0.0)*toc
        tc = 2.0*math.sqrt(max(0.0, 2*rho*x - x*x)) if x < 2*rho else 0.0
        t2 = (t**4 + tc**4)**0.25
        return x, m + 0.5*t2, m - 0.5*t2
    back, face = [], []
    for k in range(n_te):                                 # hut: mep thoat -> e_max
        p = math.sin(0.5*math.pi*(1 - k/(n_te-1)))
        back.append((xt + p*(1-xt), Bt(p)*toc))
    les = [1 - (1 - k/(n_le-1))**2 for k in range(1, n_le)]   # p: e_max -> mui (day dan ve mui)
    L = [le_pt(p) for p in les]
    # be day KHONG giam tu mui ve e_max (tranh "co that" sau mui tron)
    tmax_run = 0.0
    for j in range(len(L) - 1, -1, -1):
        x, yb, yf = L[j]; m, t = 0.5*(yb + yf), yb - yf
        tmax_run = max(tmax_run, t)
        L[j] = (x, m + 0.5*tmax_run, m - 0.5*tmax_run)
    for x, yb, yf in L:
        back.append((x, yb))
    nose = back.pop()                                     # p = 1: mui (be day 0)
    for x, yb, yf in reversed(L[:-1]):                    # day: mui -> e_max
        face.append((x, yf))
    for k in range(n_te):                                 # day: e_max -> mep thoat
        p = math.sin(0.5*math.pi*k/(n_te-1))
        face.append((xt + p*(1-xt), Ft(p)*toc))
    pts = back + [(nose[0], nose[1])] + face
    return pts, dict(xt=xt)

BS_XG  = [0.616, 0.611, 0.599, 0.583, 0.558, 0.526, 0.481, 0.400]
BS_NOSE = [0.119, 0.125, 0.118, 0.108, 0.096, 0.075, 0.060, 0.050]   # fLE
BS_TETH = [0.119, 0.114, 0.079, 0.062, 0.038, 0.050, 0.071, 0.105]   # dTE
def _preset(name, D_mm=304.8):
    """Số liệu đọc từ bản vẽ (mm, cỡ thật). Trạm đầu nằm TRONG hub (chép trạm 0.2R)."""
    if name == "H22":
        D, hub_d, hub_l, tip_sk_mm = 2200.0, 360.0, 440.0, 90.0
        c  = [448, 506, 554, 588, 605, 601, 562, 459, 0.0]
        e  = [101, 88, 76, 65, 52, 40, 28, 19, 11]
        P  = [1452]*9
        xg = [0.616, 0.611, 0.599, 0.583, 0.557, 0.527, 0.480, 0.401, 0.401]
        fl = [0.119, 0.125, 0.118, 0.108, 0.096, 0.075, 0.060, 0.050, 0.050]
        dt = [0.119, 0.114, 0.079, 0.062, 0.038, 0.050, 0.071, 0.105, 0.105]
    elif name == "TL74":
        D, hub_d, hub_l, tip_sk_mm = 1800.0, 360.0, 380.0, 131.0
        c  = [495, 559, 609, 639, 650, 638, 585, 470, 0.0]
        e  = [85, 75, 65, 55, 45, 35, 25, 15, 5]
        P  = [947, 1022, 1094, 1143, 1152, 1152, 1152, 1152, 1152]
        xg = [0.616, 0.612, 0.601, 0.585, 0.562, 0.524, 0.463, 0.351, 0.351]
        fl = [0.071, 0.067, 0.062, 0.055, 0.056, 0.057, 0.060, 0.060, 0.060]
        dt = [0.059, 0.053, 0.046, 0.036, 0.033, 0.043, 0.060, 0.100, 0.100]
    else:
        raise RuntimeError(tr("PRESET không có: %s") % name)
    rR = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    R = D/2.0
    r0 = hub_d/2.0/R - 0.015                       # trạm gốc nằm trong hub
    rake = math.tan(math.radians(10.0))            # rake 10° về phía SAU (+z), cả 2 bản vẽ
    # trạm gốc: NGOẠI SUY tuyến tính theo xu hướng 0.2R–0.3R (chép nguyên 0.2R làm PCHIP
    # gãy độ dốc ở 0.2R -> mặt loft lệch ~0.1 mm sát hub)
    ex = lambda v: v[0] - (v[1] - v[0])*(0.2 - r0)/0.1
    p = {"D": D, "Z": 4, "hub_d": hub_d, "hub_l": hub_l,
         "rR": [r0] + rR, "cD": [ex(c)/D] + [v/D for v in c],
         "tD": [ex(e)/D] + [v/D for v in e], "PD": [ex(P)/D] + [v/D for v in P],
         "xg": [ex(xg)] + xg, "fLE": [fl[0]] + fl, "dTE": [dt[0]] + dt,
         "rk": [(max(r, 0.2) - 0.2)*0.5*rake for r in [r0] + rR],
         # v21: độ lệch giữa dây cung m = c/2 − xg·c (mm), mũi = vị trí mũi trên bản vẽ; sk = 0
         "mD": [ex([cc*(0.5 - g) for cc, g in zip(c[:8], xg[:8])])/D]
               + [cc*(0.5 - g)/D for cc, g in zip(c[:8], xg[:8])] + [tip_sk_mm/D],
         "sk": [0.0]*10,
         "tc": [0.0]*10, "fc": [0.0]*10}
    if D_mm:
        s = D_mm/D
        p["D"], p["hub_d"], p["hub_l"] = D*s, hub_d*s, hub_l*s
    return p

def section_2d(tc, fc, kieu, n=N_CHORD):
    xs = _cosine_spacing(n)
    if kieu == "table":
        if MEANLINE_SRC == "table":
            fof0, dfof0 = _meanline_a08_table(xs)
        else:
            fof0, dfof0 = _meanline_a08(xs)
        tot0  = _thickness_naca66(xs, close_te=CLOSE_TE)
        yc_l  = [fc*v for v in fof0]
        dyc_l = [fc*v for v in dfof0]
        toc_l = [tc*v for v in tot0]
    else:
        yc_l  = [4.0*fc*x*(1-x) for x in xs]
        dyc_l = [4.0*fc*(1-2*x) for x in xs]
        toc_l = [2.0*5.0*tc*(0.2969*math.sqrt(x) - 0.1260*x - 0.3516*x**2
                 + 0.2843*x**3 - 0.1036*x**4) for x in xs]
    up, lo = [], []
    for x, yc, dyc, toc in zip(xs, yc_l, dyc_l, toc_l):
        psi = math.atan(dyc)
        up.append((x - (toc/2)*math.sin(psi), yc + (toc/2)*math.cos(psi)))
        lo.append((x + (toc/2)*math.sin(psi), yc - (toc/2)*math.cos(psi)))
    return up[::-1] + lo[1:]

def place_section(pts2d, r, chord, PD, D, skew_deg, rake_mm, xg=0.5):
    P     = PD*D
    theta = math.atan2(P, 2.0*math.pi*r)
    phi_s = math.radians(skew_deg)
    out = []
    for (x, y) in pts2d:
        # Hình dựng ở đây là chân vịt QUAY PHẢI, nước chảy theo +z (đổi chiều ở hàm _doi_chieu).
        # v2: mép dẫn (x = 0) nằm về phía θ NHỎ và z NHỎ = đi trước khi omega âm, và ở thượng lưu.
        #     v1/macro viết  xi = -(x-xg)*chord  -> mép dẫn nằm phía sau.
        xi  = (x-xg)*chord              # đường sinh tại x = xg (mặc định giữa dây cung)
        eta = -y*chord                  # lưng (y > 0) quay về -z = thượng lưu (giống v1)
        s = xi*math.cos(theta) - eta*math.sin(theta)
        z = xi*math.sin(theta) + eta*math.cos(theta)
        phi = s/r + phi_s
        zz  = z + rake_mm - (r*phi_s*math.tan(theta) if SKEW_INDUCED_RAKE else 0.0)
        out.append((r*math.cos(phi), r*math.sin(phi), zz))
    return out

def resample(p, kieu, so_lat=None):
    """
    Resample phân bố theo bán kính lên lưới mịn hơn.
    v7: dùng PCHIP thay nội suy TUYẾN TÍNH. Tuyến tính làm đường bao cánh
    thành đa giác gãy khúc (thấy rõ các "khấc" trên viền cánh).
    PCHIP cho viền trơn mà vẫn không vọt lố (không sinh chord âm).
    """
    keep = [i for i in range(len(p["rR"])) if p["rR"][i] < DROP_TIP_RR]
    rR   = [p["rR"][i] for i in keep]
    cols = {k: [p[k][i] for i in keep] for k in ("cD", "PD", "sk", "rk", "tc", "fc", "tD", "xg", "mD", "fLE", "dTE") if k in p}

    # v12: mũi khép -> tìm r_end nơi chord PCHIP = C_TIP_MIN (chia đôi trên đoạn cuối)
    r_end = rR[-1]
    if cols["cD"][-1] < C_TIP_MIN and len(rR) >= 4:
        def chord_at(r):
            return _pchip(rR, cols["cD"], [r])[0]
        a, b = rR[-2], rR[-1]
        if chord_at(a) > C_TIP_MIN:
            for _ in range(60):
                m = 0.5*(a + b)
                if chord_at(m) > C_TIP_MIN:
                    a = m
                else:
                    b = m
            r_end = 0.5*(a + b)

    # v12: lưới lát trộn đều + dồn về mũi (sin) -> chord đổi ít giữa 2 lát gần mũi
    n = so_lat or N_SPAN
    grid = []
    for k in range(n):
        u = k/(n - 1)
        g = (1 - TIP_CLUSTER)*u + TIP_CLUSTER*math.sin(0.5*math.pi*u)
        grid.append(rR[0] + (r_end - rR[0])*g)
    tipround = (TIP_ROUND and kieu == "bseries" and cols["cD"][-1] < 1e-9
                and len(rR) >= 4 and rR[-2] < TIP_RA < rR[-1])
    if tipround:
        # v22: dây cung ~ g(r)·sqrt(rt − r) từ trạm áp chót ra mũi -> mũi tròn
        rt = rR[-1]
        g = [cols["cD"][i]/math.sqrt(rt - rR[i]) for i in range(len(rR) - 1)]
        g_tip = g[-1] + (g[-1] - g[-2])*(rt - rR[-2])/(rR[-2] - rR[-3])
        g_tip = max(g_tip, 0.3*g[-1])
        gfun = lambda r: _pchip(rR[:-1] + [rt], g + [g_tip], [r])[0]
        cfun = lambda r: gfun(r)*math.sqrt(max(rt - r, 0.0))
        # lát cuối: dây cung = C_TIP_ROUND (chia đôi theo s = sqrt(rt − r))
        a, b = 0.0, math.sqrt(rt - TIP_RA)
        for _ in range(60):
            m = 0.5*(a + b)
            if cfun(rt - m*m) < C_TIP_ROUND: a = m
            else: b = m
        s_end, s_a = 0.5*(a + b), math.sqrt(rt - TIP_RA)
        n_main = n - TIP_K
        grid = []
        for k in range(n_main):
            u = k/(n_main - 1)
            gm = (1 - TIP_CLUSTER)*u + TIP_CLUSTER*math.sin(0.5*math.pi*u)
            grid.append(rR[0] + (TIP_RA - rR[0])*gm)
        grid += [rt - (s_a + (s_end - s_a)*k/TIP_K)**2 for k in range(1, TIP_K + 1)]
        r_end = grid[-1]
    out  = {"rR": grid, "r_end": r_end, "tip_closed": r_end < rR[-1] - 1e-9}
    for k in cols:
        if len(rR) >= 4:
            out[k] = _pchip(rR, cols[k], grid)
        else:
            out[k] = [_interp1(rR, cols[k], rq) for rq in grid]
    if tipround:
        r9 = rR[-2]
        out["cD"] = [cfun(r) if r > r9 else c for r, c in zip(grid, out["cD"])]
        if "tD" in out:      # giới hạn MỀM bề dày ở vùng mũi: t = (t^-4 + (k·c)^-4)^(-1/4)
            out["tD"] = [((t**-4 + (TOC_TIP_MAX*c)**-4)**-0.25 if (r > r9 and t > 0 and c > 0) else t)
                         for r, t, c in zip(grid, out["tD"], out["cD"])]
    # chặn giá trị âm do sai số (chord/thickness không được âm)
    for k in ("cD", "tc"):
        out[k] = [max(v, 1e-4) for v in out[k]]
    for k in ("tD", "fLE", "dTE"):                 # (mD có thể âm: không chặn)
        if k in out:
            out[k] = [max(v, 1e-5) for v in out[k]]
    return out

def section_at(v, rR, kieu):
    """v15: tiết diện 2D + vị trí đường sinh cho bộ giá trị v (1 trạm)."""
    if kieu == "bseries":
        toc = v["tD"]/max(v["cD"], 1e-6)
        pts, _ = section_bseries(rR, toc, fLE=v["fLE"], dTE=max(v["dTE"], 0.01))
        if "mD" in v:                              # v21: đường sinh suy từ độ lệch giữa dây cung
            return pts, 0.5 - v["mD"]/max(v["cD"], 1e-6)
        return pts, v["xg"]
    return section_2d(v["tc"], v["fc"], kieu), 0.5

def section_area(pts):
    a = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        a += x1*y2 - x2*y1
    return abs(a)/2.0


# =====================================================================================
# 2. PHẦN DỰNG MẶT — thay cho loft/nắp/khâu của FreeCAD
# =====================================================================================
COT = ("cD", "PD", "sk", "rk", "tc", "fc", "tD", "xg", "mD", "fLE", "dTE")


def bang_4119():
    """Bảng DTMB 4119 đúng như Sheet_Builder_v5 (mũi khép, lát gốc 0.18 chìm trong hub)."""
    b = [(0.18, 0.3200, 1.105, 0.2055, 0.01429),
         (0.20, 0.3200, 1.105, 0.2055, 0.01429), (0.30, 0.3625, 1.102, 0.1553, 0.02318),
         (0.40, 0.4048, 1.098, 0.1180, 0.02303), (0.50, 0.4392, 1.093, 0.09016, 0.02182),
         (0.60, 0.4610, 1.088, 0.06960, 0.02072), (0.70, 0.4622, 1.084, 0.05418, 0.02003),
         (0.80, 0.4347, 1.081, 0.04206, 0.01967), (0.90, 0.3613, 1.079, 0.03321, 0.01817),
         (0.95, 0.2775, 1.077, 0.03228, 0.01631), (1.00, 0.0000, 1.075, 0.03160, 0.01175)]
    rR, cD, PD, tc, fc = (list(c) for c in zip(*b))
    return {"D": 304.8, "Z": 3, "hub_d": 60.96, "hub_l": 198.12, "rR": rR, "cD": cD, "PD": PD,
            "sk": [0.0]*len(b), "rk": [0.0]*len(b), "tc": tc, "fc": fc}


def bang_mau(ten, D_mm=304.8):
    """Số liệu bản vẽ "H22" (B4-50) hoặc "TL74" (B4-70), thu về đường kính D_mm (None = cỡ thật)."""
    return _preset(ten, D_mm)


def _doi_chieu(P, huong_dong="+z", quay_phai=True):
    """place_section dựng chân vịt quay phải, nước chảy +z. Hàm này đổi sang quy ước khác khi cần."""
    if huong_dong not in ("+z", "-z"):
        raise ValueError(tr('huong_dong phải là "+z" hoặc "-z"'))
    P = P.copy()
    if not quay_phai:
        P[..., 1] *= -1.0                              # soi gương qua mặt phẳng xz -> quay trái, dòng vẫn +z
    if huong_dong == "-z":
        P[..., 1] *= -1.0                              # quay cả hình 180 độ quanh trục x: dòng thành -z,
        P[..., 2] *= -1.0                              # chiều xoắn (phải/trái) không đổi
    return P


def luoi_diem(bang, kieu, so_lat=None, huong_dong="+z", quay_phai=True):
    """Bảng tham số -> mảng điểm (số lát, số điểm mỗi lát, 3) [mm] + bảng đã chia lát (có thêm p["k_le"])."""
    D, R = bang["D"], bang["D"]/2.0
    p = resample(bang, kieu, so_lat)
    keys = [k for k in COT if k in p]
    lat = []
    for i, rR in enumerate(p["rR"]):
        v = {k: p[k][i] for k in keys}
        pts2, xg = section_at(v, rR, kieu)
        lat.append(place_section(pts2, rR*R, v["cD"]*D, v["PD"], D, v["sk"], v["rk"]*D, xg))
        if i == len(p["rR"])//2:
            p["k_le"] = int(np.argmin([q[0] for q in pts2]))     # điểm có x nhỏ nhất = mép dẫn thiết kế
    return _doi_chieu(np.array(lat), huong_dong, quay_phai), p


def kiem_tra_chieu(P, k_le, huong_dong="+z"):
    """
    Tự kiểm tra chiều của một cánh từ mảng điểm P (ns, m, 3). k_le: chỉ số của mép dẫn trong mỗi lát.
    Một chân vịt đúng chiều phải thoả cả ba điều (khi quay theo chiều cho lực đẩy dương):
      1. mép dẫn nằm về phía thượng lưu so với mép thoát;
      2. mép dẫn đi trước theo chiều quay;
      3. lưng (mặt phồng hơn) quay về thượng lưu.
    Trả về dict; khoá "dat" = True nếu cả ba đều đúng ở mọi lát được thử.
    """
    f = 1.0 if huong_dong == "+z" else -1.0            # dấu của chiều dòng chảy trên trục z
    ns, m = P.shape[:2]
    kq = {"mep_dan_o_thuong_luu": True, "mep_dan_di_truoc": True, "lung_quay_ve_thuong_luu": True}
    xoan = []
    for i in (ns//3, ns//2, (2*ns)//3):
        S = P[i]
        r = float(np.hypot(S[:, 0], S[:, 1]).mean())
        s = r*np.unwrap(np.arctan2(S[:, 1], S[:, 0]))
        Q = np.column_stack([s, S[:, 2]])              # mặt cắt trải phẳng (s, z)
        LE, TE = Q[k_le], 0.5*(Q[0] + Q[-1])
        u = (LE - TE)/np.linalg.norm(LE - TE)
        n = np.array([-u[1], u[0]])
        xoan.append(np.sign(u[0]*u[1]))                # z tăng cùng chiều θ dọc dây cung = xoắn phải
        omega = -f*xoan[-1]                            # dấu omega (quanh +z) cho lực đẩy dương
        h = (Q - TE) @ n                               # độ lệch khỏi dây cung của từng điểm
        phong = h[np.abs(h).argmax()]*n                # hướng mà mặt phồng nhất (lưng) nhô ra
        kq["mep_dan_o_thuong_luu"] &= bool((LE[1] - TE[1])*f < 0)
        kq["mep_dan_di_truoc"] &= bool((LE[0] - TE[0])*omega > 0)
        kq["lung_quay_ve_thuong_luu"] &= bool(phong[1]*f < 0)
    kq["chieu_quay"] = "phải" if np.sum(xoan) > 0 else "trái"
    kq["huong_dong"] = huong_dong
    kq["omega_dau"] = int(-f*np.sign(np.sum(xoan)))    # -1: omega âm quanh +z; +1: omega dương
    kq["dat"] = kq["mep_dan_o_thuong_luu"] and kq["mep_dan_di_truoc"] and kq["lung_quay_ve_thuong_luu"]
    return kq


def _nap(m, lech, dao):
    """Tam giác đóng nắp 1 lát m điểm: ghép điểm j (mặt hút) với m-1-j (mặt đẩy) — như mặt kẻ của macro."""
    tg = []
    for j in range((m - 1)//2):
        a, b, c, d = j, j + 1, m - 2 - j, m - 1 - j
        tg.append((a, b, d))
        if b != c:
            tg.append((b, c, d))
    tg = np.array(tg) + lech
    return tg[:, ::-1] if dao else tg


def luoi_canh(P):
    """Mảng điểm (ns, m, 3) -> lưới tam giác KÍN của 1 cánh (mặt hút + mặt đẩy + mép thoát + 2 nắp)."""
    ns, m = P.shape[:2]
    i, j = np.meshgrid(np.arange(ns - 1), np.arange(m), indexing="ij")
    j2 = (j + 1) % m                                   # j = m-1 nối về 0: mặt mép thoát tù
    a, b, c, d = i*m + j, i*m + j2, (i + 1)*m + j2, (i + 1)*m + j
    ben = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    tg = np.concatenate([ben, _nap(m, 0, True), _nap(m, (ns - 1)*m, False)])
    diem = P.reshape(-1, 3)
    v = diem[tg]                                       # thể tích có dấu: âm = pháp tuyến đang quay vào trong
    if np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() < 0:
        tg = tg[:, ::-1]
    luoi = pv.PolyData(diem, np.column_stack([np.full(len(tg), 3), tg]).ravel())
    return luoi.clean(tolerance=1e-9, absolute=True)   # gộp điểm trùng (mép thoát khép), bỏ tam giác suy biến


def sinh_chan_vit(bang, kieu="table", so_lat=None, don_vi="m", huong_dong="+z", quay_phai=True):
    """
    Dựng cả chân vịt. Trả về dict: canh (list lưới), hub (lưới), bang_lat (bảng đã chia lát), R_mm,
    diem_mm (mảng điểm của cánh 1) và chieu (kết quả kiem_tra_chieu, kèm dấu omega cho CFD).
    so_lat    : số lát theo bán kính (None = 40 như macro; tăng lên 80-120 để mặt mịn hơn).
    huong_dong: "+z" (mặc định, như case CFD của dự án) hoặc "-z" — chiều nước chảy qua chân vịt.
    quay_phai : True = chân vịt quay phải (mặc định); False = quay trái.
    """
    P, p = luoi_diem(bang, kieu, so_lat, huong_dong, quay_phai)
    chieu = kiem_tra_chieu(P, p["k_le"], huong_dong)
    if not chieu["dat"] or (chieu["chieu_quay"] == "phải") != bool(quay_phai):
        raise RuntimeError(tr("Cánh dựng ra sai chiều: %s") % chieu)
    canh0 = luoi_canh(P)
    ti_le = 0.001 if don_vi == "m" else 1.0
    canh = []
    for k in range(int(bang["Z"])):
        c = canh0.rotate_z(360.0*k/bang["Z"], inplace=False)
        canh.append(c.scale(ti_le, inplace=False))
    hub = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=bang["hub_d"]/2.0,
                      height=bang["hub_l"], resolution=120).triangulate().clean()
    return {"canh": canh, "hub": hub.scale(ti_le, inplace=False), "bang_lat": p, "R_mm": bang["D"]/2.0,
            "diem_mm": P, "chieu": chieu}


def luu_stl(cv, thu_muc):
    os.makedirs(thu_muc, exist_ok=True)
    ds = []
    for k, c in enumerate(cv["canh"]):
        ds.append(os.path.join(thu_muc, "Blade%d.stl" % (k + 1)))
        c.save(ds[-1])
    ds.append(os.path.join(thu_muc, "Hub.stl"))
    cv["hub"].save(ds[-1])
    return ds


if __name__ == "__main__":
    import sys
    ten = sys.argv[1] if len(sys.argv) > 1 else "4119"
    if ten == "4119":
        cv = sinh_chan_vit(bang_4119(), kieu="table")
    else:
        cv = sinh_chan_vit(bang_mau(ten), kieu="bseries")
    c = cv["canh"][0]
    print("%s: %d canh | 1 canh = %d tam giac | kin: %s | the tich %.2f cm3 | Rmax %.2f mm"
          % (ten, len(cv["canh"]), c.n_cells, c.n_open_edges == 0, c.volume*1e6,
             np.hypot(c.points[:, 0], c.points[:, 1]).max()*1e3))
    ch = cv["chieu"]
    print("chieu: quay %s | nuoc chay theo %s | omega trong CFD phai %s | tu kiem tra: %s"
          % (ch["chieu_quay"], ch["huong_dong"], "AM" if ch["omega_dau"] < 0 else "DUONG", "DAT" if ch["dat"] else "SAI"))
    pl = pv.Plotter()
    for c in cv["canh"]:
        pl.add_mesh(c, color="#B0C4DE", smooth_shading=True, split_sharp_edges=True)
    pl.add_mesh(cv["hub"], color="#D3D3D3")
    pl.show()
