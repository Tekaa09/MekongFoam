# PropApp — MekongFoam

[English](README.en.md) · **Tiếng Việt**

Ứng dụng máy tính (PySide6 + PyVista) để **dựng, xem và đo chân vịt tàu thuỷ**, rồi **dự đoán hiệu suất, xâm thực và mài mòn do phù sa** bằng các mô hình thay thế (GP, PCA + GP) học từ mô phỏng CFD OpenFOAM của dãy chân vịt B4 (B-series, 4 cánh).

![Bản đồ Cpn dự đoán tô lên mặt hút của chân vịt; viền đen bao vùng có nguy cơ xâm thực](docs/hinh/tong_quan_cpn_xam_thuc.png)
*Bản đồ Cpn dự đoán tô lên mặt hút của chân vịt thử. Viền đen bao vùng −Cpn > σn, nơi bọt khí bắt đầu hình thành ở điều kiện vận hành đang nhập. Bên phải là bảng Bản đồ Cpn (F7) với chỉ số và bản đồ trải phẳng của hai mặt cánh.*

## Tính năng

| Phần | Làm gì | Phím |
|---|---|---|
| Mô hình 3D | Mở STL (một hay nhiều file, cánh + hub, tự đoán đơn vị), khối điều hướng hình chân vịt (Tip, Leading / Trailing Edge, Forward / Aft Hub) | Ctrl+O, phím 0–6 |
| Bảng nhập thông số | Dựng chân vịt từ bảng thông số theo bán kính (giống bảng *PropParams* của FreeCAD), lưu ra STL | F3, Ctrl+S |
| Đo thông số | Đo P/D, Ae/A0, độ dày, xiên… theo trạm bán kính từ STL bất kỳ | F5, F4 |
| Dự đoán KT, KQ, η | Mô hình GP, có dải ±2σ; J tự tính từ V_A, n, D | F6 |
| Bản đồ Cpn và xâm thực | Bản đồ áp suất hai mặt cánh, vùng −Cpn > σn; tô lên mô hình 3D | F7, Ctrl+B |
| Đề xuất tối ưu | Đề xuất thiết kế B4 có η cao nhất (hoặc ca CFD nên chạy tiếp); ràng buộc KT, Ae/A0 (Keller), xâm thực, mài mòn | F8 |
| Bản đồ mài mòn | Dự đoán tốc độ mòn do cát trên hai mặt cánh (khoảng 95 %, tỉ số so với TL-74); đọc và so sánh trực tiếp kết quả CFD thả hạt; tô lên 3D | F9, Ctrl+M |
| Bản đồ nhiệt CFD | Tô bề mặt `patch.vtk` của OpenFOAM theo một trường bất kỳ | — |

### Quy trình

```mermaid
%%{init: {"flowchart": {"curve": "step"}}}%%
flowchart LR
    A["<b>Mô hình 3D</b><br/>Mở STL (Ctrl+O)<br/>hoặc dựng từ bảng (F3)"] --> B["<b>Đo thông số</b><br/>P/D, Ae/A0… (F5)"]
    B --> C["<b>Điều kiện vận hành</b><br/>V_A, n, D, h → J, σn"]
    C --> D["<b>Dự đoán KT, KQ, η</b><br/>(F6)"]
    D --> E["<b>Bản đồ Cpn, xâm thực</b><br/>F7 · tô 3D: Ctrl+B"]
    D --> F["<b>Đề xuất tối ưu</b><br/>F8"]
    D --> G["<b>Bản đồ mài mòn</b><br/>F9 · tô 3D: Ctrl+M"]
```

Các mô hình dự đoán (F6–F9) học từ kết quả CFD OpenFOAM; bảng Bản đồ mài mòn còn đọc thẳng kết quả CFD thả hạt để so sánh (xem phần **Mô hình và dữ liệu** bên dưới).

## Cài đặt

Cần Windows 10/11 64-bit và Python 3.11 hoặc 3.12 (đã thử cài từ đầu với 3.11.9 và 3.12.13; Python 3.10 trở xuống không cài được). Chưa có Python thì tải ở [python.org](https://www.python.org/downloads/windows/), khi cài nhớ đánh dấu **Add python.exe to PATH**.

```powershell
git clone https://github.com/<tai-khoan>/<ten-repo>.git
cd <ten-repo>
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe UI.py
```

- Không dùng git: bấm **Code → Download ZIP** trên GitHub, giải nén, mở PowerShell trong thư mục vừa giải nén rồi chạy từ lệnh `python -m venv .venv`.
- Các gói chiếm khoảng 1,3 GB, lần cài đầu có thể mất vài phút. Những lần sau chỉ cần chạy lệnh cuối.

## Hướng dẫn nhanh

### 1. Có mô hình 3D của chân vịt

Hai cách:
- Menu **Tệp → Mở STL…** (Ctrl+O) rồi chọn các file trong `Testing propeller/`. Chọn cùng lúc các file cánh; file `Hub.stl` cùng thư mục được thêm tự động. Đơn vị (m, mm, inch…) tự đoán, hoặc chọn ở ô *Đơn vị STL*.
- Mở **Bảng nhập thông số** (F3), bấm **Ví dụ 4119** (hoặc tự điền D, số cánh, hub và thông số từng trạm bán kính), rồi bấm **Dựng cánh**. Có thể lưu chân vịt vừa dựng ra STL (Ctrl+S).

![Bảng nhập thông số và chân vịt dựng từ bảng](docs/hinh/bang_nhap.png)

**Xoay và chọn hướng nhìn** bằng khối điều hướng hình chân vịt ở góc trên bên phải khung 3D. Khối tự xoay theo trục quay, chiều quay và cánh 1 của mô hình:
- Bấm một cánh hoặc một nhãn để nhìn từ phía đó: **Tip** (mũi cánh 1), **Leading Edge** / **Trailing Edge** (phía mép dẫn / mép thoát của cánh Tip), **Forward Hub** / **Aft Hub** (nhìn dọc trục từ phía mũi tàu / đuôi tàu).
- Bấm vành vát hoặc thân hub để nhìn chéo 45°. Tam giác xoay từng nấc 45°, mũi tên cong lăn quanh hướng nhìn, chấm tròn lật ra phía sau.
- Khi khung 3D đang được chọn: phím 0 = góc chéo, 1 = Tip, 2 = Aft Hub, 3 = Trailing Edge, 4 = phía đối diện mũi cánh, 5 = Forward Hub, 6 = Leading Edge (menu **Xem**).

### 2. Đo thông số hình học

Menu **Phân tích → Đo thông số chân vịt** (F5). App tìm trục, hub và chiều quay, rồi đo theo từng trạm bán kính. Kết quả nằm trong bảng **Kết quả đo thông số** (F4): bán kính, số cánh, Ae/A0, P/D, độ dày, độ xiên… tại 0,7R và tại mọi trạm.

![Kết quả đo thông số của chân vịt thử](docs/hinh/do_thong_so.png)

### 3. Nhập điều kiện vận hành

Trong bảng **Điều khiển** bên trái, nhập vận tốc tiến V_A, số vòng quay n, đường kính D và độ ngập trục h. App tự tính:
- hệ số tiến **J = V_A / (n·D)**;
- số xâm thực **σn** (khi tick *tính từ h, n, D*).

Hai giá trị này được chuyển ngay sang các bảng dự đoán.

### 4. Dự đoán hiệu suất, xâm thực và đề xuất thiết kế

<table>
<tr>
<td width="50%" valign="top">

**Dự đoán KT, KQ, η** (F6). Nhập 5 tham số hình học của dãy B4, hoặc bấm *Lấy P/D, Ae/A0 từ kết quả đo*. Đường cong của mô hình GP (kèm dải ±2σ) được vẽ cạnh hồi quy B-series.

<img src="docs/hinh/du_doan_gp.png" alt="Bảng dự đoán KT, KQ, η" width="100%">

</td>
<td width="50%" valign="top">

**Đề xuất tối ưu** (F8). Tìm thiết kế có η cao nhất ở J vận hành, thoả KT tối thiểu, Ae/A0 (Keller), giới hạn xâm thực và mài mòn. Bấm một dòng rồi *Áp dụng vào bảng dự đoán* để xem chi tiết.

<img src="docs/hinh/de_xuat_toi_uu.png" alt="Bảng đề xuất thiết kế tối ưu" width="100%">

</td>
</tr>
</table>

**Bản đồ Cpn và xâm thực** (F7, hình đầu trang). Bấm *Tô bản đồ Cpn lên mô hình 3D* (Ctrl+B). Bản đồ được tra theo vị trí (r/R, x/c, mặt) của từng điểm trên cánh nên dùng được cho mọi STL, kể cả chân vịt không thuộc dãy B4 (khi đó chỉ để tham khảo).

### 5. Bản đồ mài mòn do phù sa

Mở bảng **Bản đồ mài mòn** (F9), nhập nồng độ phù sa SSC, tỉ lệ cát và độ bền vật liệu, rồi bấm *Tô bản đồ mòn dự đoán lên mô hình 3D* (Ctrl+M). Thang log cho thấy cả vùng mòn nhẹ; thang tuyến tính làm nổi điểm nóng. Thẻ *Kết quả CFD* đọc thẳng một hoặc hai lần thả hạt OpenFOAM để so sánh với dự đoán.

![Bản đồ mài mòn dự đoán: mòn tập trung ở mép dẫn và vùng mũi cánh](docs/hinh/ban_do_mon.png)

Bản đồ tự tô lại khi đổi tham số hay điều kiện. Muốn về mô hình trơn: **Phân tích → Tắt bản đồ nhiệt**.

## Mô hình và dữ liệu (không có trong repo)

Phần 3D, bảng nhập và đo thông số chạy được ngay. Các bảng dự đoán (F6–F9) cần file mô hình `.pkl`, được huấn luyện từ dữ liệu CFD riêng nên **không đưa lên repo**. App tìm chúng trong thư mục dữ liệu:

| Mô hình | Đường dẫn trong thư mục dữ liệu | Script huấn luyện |
|---|---|---|
| GP KT, KQ, η — **mặc định** (104 thiết kế, có nhiễu theo thiết kế) | `thu_tong_v23_gfb/da_loc/ket_qua_gp_v9/mo_hinh_gp.pkl` | `gp_v9.py` (ngoài repo) |
| GP KT, KQ, η bản trước (104 thiết kế) | `thu_tong_v23_gfb/da_loc/ket_qua_gp/mo_hinh_gp.pkl` | `gp_v8.py` (ngoài repo) |
| GP KT, KQ, η (96 thiết kế) | `thu_tong_v23/da_loc/ket_qua_gp/mo_hinh_gp.pkl` | `gp_v8.py` (ngoài repo) |
| Bản đồ Cpn | `bando_cpn/ket_qua_bando/mo_hinh_bando.pkl` | `gp_bando_v2.py` (ngoài repo) |
| Bản đồ mài mòn | `bando_mon/ket_qua/mo_hinh_mon.pkl` | `hoc_ban_do_mon_v1.py` |
| Kết quả CFD thả hạt | `queue_results/` (thư mục mở mặc định) | — |

Thư mục dữ liệu mặc định là `du_lieu/` cạnh `UI.py` (bạn tự tạo thư mục này; nó đã nằm trong `.gitignore`). Muốn dùng thư mục khác, đặt biến môi trường `PROPAPP_DU_LIEU` trước khi mở app:

```powershell
$env:PROPAPP_DU_LIEU = "D:\du_lieu_propapp"
.venv\Scripts\python.exe UI.py
```

Lệnh trên chỉ có tác dụng trong cửa sổ PowerShell đang mở. Để đặt một lần dùng mãi, chạy lệnh dưới rồi mở lại PowerShell:

```powershell
[Environment]::SetEnvironmentVariable("PROPAPP_DU_LIEU", "D:\du_lieu_propapp", "User")
```

Mỗi bảng cũng có nút **Mở…** để chọn file `.pkl` bất kỳ; app nhớ lựa chọn cho lần sau.

> Khi nạp `.pkl`, app chỉ cho phép các lớp của numpy, scipy và scikit-learn. Dù vậy vẫn chỉ nên mở file mô hình từ nguồn tin cậy.

### Huấn luyện lại bản đồ mài mòn

```powershell
.venv\Scripts\python.exe hoc_ban_do_mon_v1.py --lam_lai
```

Script đọc các lần thả hạt trong `queue_results/gfc`, bảng tham số `thu_tong_v23_gfb/da_loc/dulieu_dai_dien.csv` và hàm địa chỉ trên cánh `tao_bando_cpn_v1.py` — tất cả nằm trong thư mục dữ liệu. Kết quả (mô hình, báo cáo kiểm định, hình) ghi vào `bando_mon/ket_qua/`. Xem `.venv\Scripts\python.exe hoc_ban_do_mon_v1.py --help` để đổi đường dẫn và số thành phần PCA.

## Ngôn ngữ giao diện

Chọn trong menu **Ngôn ngữ / Language** (app khởi động lại). Có thể ép bằng tham số `--lang en` hoặc biến môi trường `PROPAPP_LANG=en`. Chuỗi giao diện viết bằng tiếng Việt và bọc `tr("...")`; bản dịch tiếng Anh nằm trong `ngon_ngu_en.py`.

![Giao diện tiếng Anh: bản đồ mài mòn dự đoán](docs/hinh/en/ban_do_mon.png)

## Cấu trúc mã

| File | Nội dung |
|---|---|
| `UI.py` | Cửa sổ chính: khung 3D, menu, các bảng (dock) — **chạy file này** |
| `sinh_canh_v2.py` | Dựng hình học chân vịt (cánh + hub) từ bảng thông số |
| `bang_nhap_v1.py` | Bảng nhập thông số |
| `do_thong_so_v2.py` | Đo thông số hình học từ STL (`do_thong_so.py` là bản cũ, một cánh) |
| `khoi_huong.py` | Khối điều hướng hình chân vịt ở góc khung 3D |
| `ban_do_nhiet_v2.py` | Địa chỉ (r/R, x/c, mặt) trên cánh và tô bản đồ màu lên lưới 3D |
| `du_doan_gp_v1.py` | Bảng dự đoán KT, KQ, η (mô hình GP) |
| `ban_do_cpn_v1.py` | Bảng bản đồ Cpn và vùng xâm thực |
| `de_xuat_toi_uu_v1.py` | Bảng đề xuất thiết kế tối ưu |
| `ban_do_mon_v1.py` | Bảng bản đồ mài mòn (dự đoán + kết quả CFD) |
| `mo_hinh_mon_v1.py` | Phần tính của mô hình mài mòn (dùng chung cho app và script học) |
| `mon_cfd_v1.py` | Đọc kết quả CFD thả hạt (OpenFOAM, ParticleErosion), quy đổi ra µm/1000 h |
| `hoc_ban_do_mon_v1.py` | Huấn luyện mô hình bản đồ mài mòn |
| `ngon_ngu.py`, `ngon_ngu_en.py` | Chọn ngôn ngữ và bảng dịch tiếng Anh |
| `Testing propeller/` | STL chân vịt thử |
| `docs/hinh/` | Ảnh chụp màn hình dùng trong README (`docs/hinh/en/`: giao diện tiếng Anh) |

## Giới hạn

- Các mô hình chỉ đáng tin trong khoảng thiết kế đã học của dãy B4: P/D 0,55–1,0, Ae/A0 0,40–0,90, giảm bước gốc 0–1, hệ số xiên 0,5–1,8, hệ số dày 0,85–1,30. Ngoài khoảng này app hiện cảnh báo ngoại suy.
- Bản đồ mài mòn chỉ học ở **J = 0,1** và ở **cỡ mô hình** (D = 0,3048 m, n = 10 v/s): nên dùng **tỉ số giữa các thiết kế**, không dùng trực tiếp giá trị µm/1000 h.
- Mọi đề xuất là dự đoán của mô hình; cần chạy CFD để xác nhận trước khi dùng.

## Giấy phép

[MIT](LICENSE).
