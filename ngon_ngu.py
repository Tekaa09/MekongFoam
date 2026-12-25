"""
ngon_ngu.py — NGÔN NGỮ GIAO DIỆN CỦA APP: tiếng Việt (gốc) hoặc tiếng Anh.

Chuỗi trong code viết bằng tiếng Việt và bọc bằng tr("..."). Tiếng Anh: tra bảng EN trong ngon_ngu_en.py
(khoá = đúng chuỗi tiếng Việt); chuỗi nào chưa có bản dịch thì giữ tiếng Việt.

Ngôn ngữ chọn MỘT LẦN khi import module này và giữ nguyên tới lúc tắt app (đổi ngôn ngữ = khởi động lại),
nên các chuỗi đã dịch so sánh với nhau trong cùng một phiên vẫn khớp. Thứ tự ưu tiên:
    1. tham số dòng lệnh   --lang en   (hoặc --lang=en)
    2. biến môi trường     PROPAPP_LANG=en
    3. cài đặt đã lưu      QSettings("MekongFoam", "PropApp"), khoá "ngon_ngu"
    4. mặc định            tiếng Việt
"""
import os
import sys

CAC_NGON_NGU = (("vi", "Tiếng Việt"), ("en", "English"))     # (mã, tên hiện trong menu — không dịch)
KHOA_CAI_DAT = "ngon_ngu"


def _tu_dong_lenh(argv):
    for i, a in enumerate(argv):
        if a == "--lang" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--lang="):
            return a.split("=", 1)[1]
    return None


def bo_tham_so_ngon_ngu(argv):
    """argv bỏ --lang xx (dùng khi khởi động lại app sau khi đổi ngôn ngữ trong menu)."""
    ra, bo_qua = [], False
    for a in argv:
        if bo_qua:
            bo_qua = False
        elif a == "--lang":
            bo_qua = True
        elif not a.startswith("--lang="):
            ra.append(a)
    return ra


def _cai_dat():
    from PySide6.QtCore import QSettings
    return QSettings("MekongFoam", "PropApp")


def ngon_ngu_da_luu():
    try:
        return str(_cai_dat().value(KHOA_CAI_DAT, "vi") or "vi")
    except Exception:                                   # noqa: BLE001 — không đọc được cài đặt thì dùng mặc định
        return "vi"


def luu_ngon_ngu(ma):
    """Lưu lựa chọn cho lần mở app sau (phiên đang chạy không đổi)."""
    _cai_dat().setValue(KHOA_CAI_DAT, ma)


def _chon():
    ma = _tu_dong_lenh(sys.argv) or os.environ.get("PROPAPP_LANG") or ngon_ngu_da_luu()
    ma = str(ma).strip().lower()[:2]
    return ma if ma in dict(CAC_NGON_NGU) else "vi"


NGON_NGU = _chon()
if NGON_NGU == "en":
    from ngon_ngu_en import EN as _BANG
else:
    _BANG = {}


def tr(chu):
    """Chuỗi tiếng Việt -> chuỗi theo ngôn ngữ đang dùng (chưa có bản dịch thì giữ nguyên)."""
    try:
        return _BANG.get(chu, chu)
    except TypeError:                                   # giá trị không băm được (không phải chuỗi): trả nguyên
        return chu
