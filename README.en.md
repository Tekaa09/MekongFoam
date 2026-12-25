# PropApp — MekongFoam

**English** · [Tiếng Việt](README.md)

A desktop application (PySide6 + PyVista) to **build, view and measure marine propellers**, then **predict performance, cavitation and silt erosion** with surrogate models (GP, PCA + GP) trained on OpenFOAM CFD of the 4-bladed B-series (B4) family.

![Predicted Cpn map painted on the suction side of a propeller; the black outline encloses the region at risk of cavitation](docs/hinh/en/tong_quan_cpn_xam_thuc.png)
*Predicted Cpn map painted on the suction side of the test propeller. The black outline encloses −Cpn > σn, where vapour bubbles start to form at the operating conditions entered. On the right is the Cpn map panel (F7), with key figures and the unrolled maps of both blade faces.*

## Features

| Part | What it does | Keys |
|---|---|---|
| 3D model | Open STL (one or more files, blades + hub, units detected automatically); propeller-shaped navigator (Tip, Leading / Trailing Edge, Forward / Aft Hub) | Ctrl+O, keys 0–6 |
| Parameter input table | Build a propeller from a table of radial-section parameters (like FreeCAD's *PropParams* sheet), save it as STL | F3, Ctrl+S |
| Measurement | Measure P/D, Ae/A0, thickness, skew… at each radial section of any STL | F5, F4 |
| KT, KQ, η prediction | GP model with a ±2σ band; J computed from V_A, n, D | F6 |
| Cpn map and cavitation | Pressure map on both blade faces, region −Cpn > σn; painted on the 3D model | F7, Ctrl+B |
| Optimal design proposals | Suggest the B4 design with the highest η (or the next CFD case worth running), subject to KT, Ae/A0 (Keller), cavitation and erosion limits | F8 |
| Wear map | Predict the sand erosion rate on both blade faces (95 % range, ratio to TL-74); read and compare CFD particle-tracking results directly; paint on the 3D model | F9, Ctrl+M |
| CFD heat map | Paint an OpenFOAM `patch.vtk` surface by any field | — |

### Workflow

```mermaid
%%{init: {"flowchart": {"curve": "step"}}}%%
flowchart LR
    A["<b>3D model</b><br/>Open STL (Ctrl+O)<br/>or build from table (F3)"] --> B["<b>Measure parameters</b><br/>P/D, Ae/A0… (F5)"]
    B --> C["<b>Operating conditions</b><br/>V_A, n, D, h → J, σn"]
    C --> D["<b>Predict KT, KQ, η</b><br/>(F6)"]
    D --> E["<b>Cpn map, cavitation</b><br/>F7 · paint 3D: Ctrl+B"]
    D --> F["<b>Optimal design proposals</b><br/>F8"]
    D --> G["<b>Wear map</b><br/>F9 · paint 3D: Ctrl+M"]
```

The prediction models (F6–F9) are trained on OpenFOAM CFD results; the Wear map panel can also read CFD particle-tracking results directly for comparison (see **Models and data** below).

## Installation

Requires 64-bit Windows 10/11 and Python 3.11 or 3.12 (clean installs tested with 3.11.9 and 3.12.13; Python 3.10 and older will not work). If you do not have Python, get it from [python.org](https://www.python.org/downloads/windows/) and tick **Add python.exe to PATH** during setup.

```powershell
git clone https://github.com/<account>/<repo>.git
cd <repo>
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe UI.py --lang en
```

- Without git: click **Code → Download ZIP** on GitHub, extract it, open PowerShell in the extracted folder and start from the `python -m venv .venv` command.
- The packages take about 1.3 GB, and the first install can take several minutes. After that, only the last command is needed.

The interface starts in Vietnamese by default. `--lang en` starts it in English; to keep English, choose **Ngôn ngữ / Language → English** in the menu (the app restarts and remembers the choice).

## Quick start

### 1. Get a 3D model of the propeller

Two ways:
- **File → Open STL…** (Ctrl+O), then pick the files in `Testing propeller/`. Select the blade files together; a `Hub.stl` in the same folder is added automatically. Units (m, mm, inch…) are detected, or can be set in the *STL unit* box.
- Open the **Parameter input table** (F3), click **Example 4119** (or enter D, the number of blades, the hub and the parameters of each radial section yourself), then click **Build blades**. The propeller can be saved as STL (Ctrl+S).

![Parameter input table and the propeller built from it](docs/hinh/en/bang_nhap.png)

**Rotate and pick a view** with the propeller-shaped navigator in the top-right corner of the 3D view. It turns to follow the shaft axis, the rotation direction and blade 1 of the model:
- Click a blade or a label to look from that side: **Tip** (tip of blade 1), **Leading Edge** / **Trailing Edge** (the leading / trailing edge side of the Tip blade), **Forward Hub** / **Aft Hub** (along the shaft, from the bow / stern side).
- Click the chamfer ring or the side of the hub for a 45° view. Triangles rotate in 45° steps, curved arrows roll around the viewing direction, and the dot flips to the opposite side.
- With the 3D view focused: key 0 = isometric, 1 = Tip, 2 = Aft Hub, 3 = Trailing Edge, 4 = opposite the tip, 5 = Forward Hub, 6 = Leading Edge (**View** menu).

### 2. Measure the geometry

**Analysis → Measure propeller parameters** (F5). The app finds the shaft axis, the hub and the rotation direction, then measures each radial section. Results go to the **Measured parameters** panel (F4): radius, number of blades, Ae/A0, P/D, thickness, skew… at 0.7R and at every section.

![Measured parameters of the test propeller](docs/hinh/en/do_thong_so.png)

### 3. Enter the operating conditions

In the **Controls** panel on the left, enter the advance speed V_A, shaft speed n, diameter D and shaft immersion h. The app computes:
- the advance ratio **J = V_A / (n·D)**;
- the cavitation number **σn** (when *compute from h, n, D* is ticked).

Both values are passed straight to the prediction panels.

### 4. Predict performance and cavitation, and get design proposals

<table>
<tr>
<td width="50%" valign="top">

**KT, KQ, η prediction** (F6). Enter the 5 geometric parameters of the B4 family, or click *Use P/D, Ae/A0 from measurement*. The GP curves (with a ±2σ band) are drawn next to the B-series regression.

<img src="docs/hinh/en/du_doan_gp.png" alt="KT, KQ, η prediction panel" width="100%">

</td>
<td width="50%" valign="top">

**Optimal design proposals** (F8). Finds the designs with the highest η at the operating J that meet the minimum KT, Ae/A0 (Keller), and the cavitation and erosion limits. Select a row and click *Apply to prediction panel* for details.

<img src="docs/hinh/en/de_xuat_toi_uu.png" alt="Optimal design proposals panel" width="100%">

</td>
</tr>
</table>

**Cpn map and cavitation** (F7, image at the top). Click *Paint Cpn map on the 3D model* (Ctrl+B). The map is looked up by the position (r/R, x/c, face) of each point on the blade, so it works for any STL, including propellers outside the B4 family (for reference only in that case).

### 5. Silt erosion map

Open the **Wear map** panel (F9), enter the sediment concentration SSC, the sand fraction and the material strength, then click *Paint predicted wear map on the 3D model* (Ctrl+M). The log colour scale shows lightly worn areas too; the linear scale brings out the hot spots. The *CFD results* tab reads one or two OpenFOAM particle-tracking runs directly to compare with the prediction.

![Predicted wear map: wear concentrates at the leading edge and near the blade tip](docs/hinh/en/ban_do_mon.png)

Maps repaint automatically when parameters or conditions change. To go back to the plain model: **Analysis → Turn off heat map**.

## Models and data (not in the repository)

The 3D view, the input table and the measurement work out of the box. The prediction panels (F6–F9) need `.pkl` model files trained on private CFD data, so they are **not in the repository**. The app looks for them in the data folder:

| Model | Path in the data folder | Training script |
|---|---|---|
| GP KT, KQ, η — **default** (104 designs, with per-design noise) | `thu_tong_v23_gfb/da_loc/ket_qua_gp_v9/mo_hinh_gp.pkl` | `gp_v9.py` (not in the repository) |
| GP KT, KQ, η, previous version (104 designs) | `thu_tong_v23_gfb/da_loc/ket_qua_gp/mo_hinh_gp.pkl` | `gp_v8.py` (not in the repository) |
| GP KT, KQ, η (96 designs) | `thu_tong_v23/da_loc/ket_qua_gp/mo_hinh_gp.pkl` | `gp_v8.py` (not in the repository) |
| Cpn map | `bando_cpn/ket_qua_bando/mo_hinh_bando.pkl` | `gp_bando_v2.py` (not in the repository) |
| Wear map | `bando_mon/ket_qua/mo_hinh_mon.pkl` | `hoc_ban_do_mon_v1.py` |
| CFD particle-tracking results | `queue_results/` (default folder to open) | — |

The default data folder is `du_lieu/` next to `UI.py` (create it yourself; it is already in `.gitignore`). To use another folder, set the environment variable `PROPAPP_DU_LIEU` before starting the app:

```powershell
$env:PROPAPP_DU_LIEU = "D:\propapp_data"
.venv\Scripts\python.exe UI.py
```

This only applies to the current PowerShell window. To set it permanently, run the command below and reopen PowerShell:

```powershell
[Environment]::SetEnvironmentVariable("PROPAPP_DU_LIEU", "D:\propapp_data", "User")
```

Each panel also has an **Open…** button to pick any `.pkl` file; the app remembers the choice.

> When loading a `.pkl`, the app only allows classes from numpy, scipy and scikit-learn. Even so, only open model files from sources you trust.

### Retraining the wear map

```powershell
.venv\Scripts\python.exe hoc_ban_do_mon_v1.py --lam_lai
```

The script reads the particle-tracking runs in `queue_results/gfc`, the parameter table `thu_tong_v23_gfb/da_loc/dulieu_dai_dien.csv` and the blade-address function in `tao_bando_cpn_v1.py`, all in the data folder. Results (model, validation report, figures) are written to `bando_mon/ket_qua/`. See `.venv\Scripts\python.exe hoc_ban_do_mon_v1.py --help` to change paths and the number of PCA components.

## Interface language

Choose it in the **Ngôn ngữ / Language** menu (the app restarts). It can be forced with the `--lang en` argument or the environment variable `PROPAPP_LANG=en`. Interface strings are written in Vietnamese and wrapped in `tr("...")`; the English translations are in `ngon_ngu_en.py`.

![Vietnamese interface: predicted wear map](docs/hinh/ban_do_mon.png)

## Code structure

File names, identifiers and comments are in Vietnamese.

| File | Contents |
|---|---|
| `UI.py` | Main window: 3D view, menus, panels (docks) — **run this file** |
| `sinh_canh_v2.py` | Builds the propeller geometry (blades + hub) from the parameter table |
| `bang_nhap_v1.py` | Parameter input table |
| `do_thong_so_v2.py` | Measures geometric parameters from STL (`do_thong_so.py` is the old single-blade version) |
| `khoi_huong.py` | Propeller-shaped navigator in the corner of the 3D view |
| `ban_do_nhiet_v2.py` | Blade addresses (r/R, x/c, face) and painting colour maps on the 3D mesh |
| `du_doan_gp_v1.py` | KT, KQ, η prediction panel (GP model) |
| `ban_do_cpn_v1.py` | Cpn map and cavitation panel |
| `de_xuat_toi_uu_v1.py` | Optimal design proposals panel |
| `ban_do_mon_v1.py` | Wear map panel (prediction + CFD results) |
| `mo_hinh_mon_v1.py` | Wear model computations (shared by the app and the training script) |
| `mon_cfd_v1.py` | Reads CFD particle-tracking results (OpenFOAM, ParticleErosion), converted to µm/1000 h |
| `hoc_ban_do_mon_v1.py` | Trains the wear map model |
| `ngon_ngu.py`, `ngon_ngu_en.py` | Language selection and the English translation table |
| `Testing propeller/` | Test propeller STL files |
| `docs/hinh/` | Screenshots used in the READMEs (`docs/hinh/en/`: English interface) |

## Limitations

- The models are only reliable inside the design range they were trained on (B4 family): P/D 0.55–1.0, Ae/A0 0.40–0.90, root pitch reduction 0–1, skew factor 0.5–1.8, thickness factor 0.85–1.30. Outside this range the app shows an extrapolation warning.
- The wear map was trained only at **J = 0.1** and at **model scale** (D = 0.3048 m, n = 10 rps): use **ratios between designs**, not the µm/1000 h values directly.
- All proposals are model predictions; confirm them with CFD before use.

## Licence

[MIT](LICENSE).
