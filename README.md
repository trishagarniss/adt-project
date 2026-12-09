# PM2.5 Surakarta Forecasting

Analisis dan peramalan deret waktu univariat PM2.5 mingguan Kota Surakarta menggunakan data
reanalisis/model CAMS global melalui Open-Meteo Air Quality API. Proyek ini mencakup:
1. **Tugas Pertemuan 1–7 (`notebooks/01`, `src/`):** eksplorasi klasik, ETS/ARIMA/SARIMA, dan baseline.
2. **Proyek Akhir (`notebooks/03_proyek_akhir_klasik_vs_ml.ipynb`):** komparasi terstruktur model
   **Klasik** (`SES`, `ARIMA`, `SARIMA`) vs **Machine Learning** (`Ridge`, `Random Forest`, `XGBoost`)
   dan baseline (`Naif lag-1`, `Naif Musiman m=52`) dengan protokol validasi temporal ketat
   (`92 latih | 12 validasi | 12 uji`), evaluasi *rolling-origin 1-step-ahead*, serta uji statistik
   Diebold-Mariano.

## Tim Penyusun

- Trisha Garnis Wahningyun (`L0224012`)
- Raihan Ade Alfattah (`L0224009`)
- Kunto Rossindu Hidayattullah (`L0224020`)
- Michael Christian Shan Geraldo (`L0224035`)
- Maulana Naufal Habibie (`L0224051`)
- **Nomor Kelompok:** Kelompok 3
- **Pembagian Peran:**
  - Trisha Garnis Wahningyun (`L0224012`): Akuisisi dan validasi data Open-Meteo, pemeriksaan homogenitas rasio PM10/PM2,5, serta koordinasi tim
  - Raihan Ade Alfattah (`L0224009`): Integrasi pipeline model Ridge dan XGBoost, pelaksanaan uji Diebold–Mariano, serta finalisasi laporan
  - Kunto Rossindu Hidayattullah (`L0224020`): Eksplorasi blok latih, dekomposisi harmonik dan STL, serta uji ADF dan KPSS
  - Michael Christian Shan Geraldo (`L0224035`): Rekayasa fitur kausal, audit kebocoran data, serta evaluasi peramalan multi-step 12 minggu
  - Maulana Naufal Habibie (`L0224051`): Pemodelan klasik ETS, ARIMA, dan SARIMA, analisis ablasi, serta diagnostik residual

## Data

- **Sumber:** [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
  (keluaran [CAMS global](https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4)).
- **Lokasi:** Surakarta, `-7,5545; 110,8060`, zona waktu `Asia/Jakarta`.
- **Satuan:** µg/m³.
- **Periode model:** 8 Agustus 2022 – 21 Oktober 2024.
- **Jumlah data:** 116 minggu, tanpa nilai hilang; 104 minggu latih dan 12 minggu uji.
- **Tanggal akses:** 29 Oktober 2026; data mentah dipatok sampai 28 Oktober 2026
  agar hasil laporan dapat direproduksi.
- **Catatan:** periode setelah Oktober 2024 dikeluarkan karena patahan rasio PM10/PM2.5
  pada model CAMS (sekitar 1,46 menjadi 1,04).

Data CAMS adalah **grid model**, bukan stasiun pengukuran darat Surakarta.

## Hasil Utama

### A. Proyek Akhir — Klasik vs Machine Learning (Terkunci `92 | 12 | 12`, Uji 12 Minggu)

Seleksi model dikunci hanya pada blok validasi (`2024-05-13` s.d. `2024-07-29`, $n=12$) sebelum
blok uji (`2024-08-05` s.d. `2024-10-21`, $n=12$) dibuka. Evaluasi menggunakan *rolling-origin*
1 langkah ke depan pada blok uji yang identik untuk seluruh model:

| Peran / Model | Spesifikasi | RMSE Val | RMSE Uji | MAE Uji | MASE (lag-1) | MAPE Uji |
|---|---|---:|---:|---:|---:|---:|
| Terbaik Klasik (`K*`) | `K3: SARIMA(2, 0, 0)(1, 0, 0)[52]` | 5,4083 | 5,9023 | 4,8163 | 0,7670 | 29,04% |
| Terbaik ML (`M*`) | `M2: Random Forest` (`F2_kalender`, `level`) | 5,6058 | 4,9071 | 4,0433 | 0,6439 | 24,60% |
| Terbaik Uji Keseluruhan | `M1: Ridge` (`F3_lengkap`, `diff`, `alpha=10.0`) | 5,7067 | **4,5149** | **3,0359** | **0,4835** | **16,70%** |
| Klasik Lain | `K1: SES` | 6,0829 | 5,2882 | 3,8438 | 0,6121 | 21,78% |
| Klasik Lain | `K2: ARIMA(1, 0, 1)` | 5,8342 | 5,4384 | 4,4696 | 0,7118 | 26,76% |
| ML Lain | `M3: XGBoost` (`F2_kalender`, `level`) | 5,7890 | 6,0945 | 5,6335 | 0,8971 | 36,23% |
| Baseline Utama | `Naif (lag-1)` | 7,1460 | 5,4275 | 3,8105 | 0,6068 | 20,96% |
| Baseline Musiman | `Naif Musiman (m=52)` | 7,9469 | 8,5851 | 6,2232 | 0,9910 | 36,63% |

- **Uji Diebold-Mariano Utama (`K*` vs `M*`, loss kuadratik, $n=12$):** `DM = 1,3536`,
  `p = 0,2030` (`AC1 = 0,4108`) — perbedaan tidak signifikan pada $\alpha = 5\%$. Dengan
  $n_{\text{uji}} = 12$, kuasa statistik uji rendah sehingga hasil non-signifikan tidak dapat
  ditafsirkan sebagai bukti bahwa kedua model setara.
- **Uji Tambahan (`M1: Ridge` vs `K*`):** `DM = -1,6038`, `p = 0,1371`; vs `Naif (lag-1)`:
  `DM = -0,9572`, `p = 0,3590`.
- **Reproduksibilitas Terverifikasi (Fase 5):** `RANDOM_SEED = 42` (dengan `n_jobs=1` untuk
  Random Forest agar deterministik). Dua eksekusi ulang bersih berturut-turut via `nbconvert`
  menghasilkan perbedaan numerik maksimum `0,000e+00` pada seluruh `758` entri numerik JSON dan
  `17` tabel CSV (`tab00`–`tab10`).

### B. Ringkasan Tugas Pertemuan 1–7 (`src/analysis.py`, Arsip Klasik `104 | 12`)

- **Model terpilih (AICc):** `SARIMA(2,1,0)(1,0,0)[52]`, `RMSE Uji = 4,81 µg/m³`, `MAE = 2,95 µg/m³`,
  `MAPE = 15,95%`, `MASE = 0,38`, `Naive RMSE = 4,64 µg/m³`, `DM vs naive p = 0,197` (tidak signifikan).

## Struktur Repo

```text
.
├── src/
│   ├── fetch_openmeteo.py      # unduh data mentah
│   ├── preprocess.py           # agregasi harian/mingguan/bulanan
│   ├── check_homogeneity.py    # cek patahan PM10/PM2.5
│   ├── analysis.py             # pipeline analisis Pertemuan 1-7
│   ├── boosting_experiment.py  # eksperimen boosting P11
│   └── build_report.py         # generator laporan Pertemuan 1-7
├── notebooks/
│   ├── 01_analisis_pm25_surakarta.ipynb          # Tugas Pertemuan 1-7 (klasik)
│   ├── 02_boosting_dan_perbandingan_model.ipynb  # Progres Boosting P11
│   └── 03_proyek_akhir_klasik_vs_ml.ipynb        # Notebook utama Proyek Akhir (terverifikasi Fase 1-5)
├── data/
│   ├── raw/                    # data mentah CSV/JSON
│   └── processed/              # data siap analisis (pm25_surakarta_weekly_model.csv)
├── outputs/
│   ├── proyek_akhir/
│   │   ├── figures/            # 8 grafik Proyek Akhir (fig01-fig08)
│   │   ├── tables/             # 17 tabel CSV tervalidasi (tab00-tab10)
│   │   └── results_proyek_akhir.json
│   ├── figures/                # 10 gambar arsip Pertemuan 1-7
│   ├── tables/                 # tabel CSV arsip Pertemuan 1-7
│   └── results.json            # ringkasan arsip Pertemuan 1-7
├── .gitignore
├── requirements.txt            # 14 dependensi terverifikasi (pinned ==)
└── README.md
```

## Cara Menjalankan

```powershell
# 1. Buat dan aktifkan virtual environment lokal (.venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Verifikasi kompatibilitas paket & daftarkan kernel Jupyter
pip check
python -m ipykernel install --user --name adt-project-venv --display-name "Python (.venv adt-project)"

# 3. Reproduksi penuh notebook utama Proyek Akhir (Cell 0-37, ~7-9 menit)
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --ExecutePreprocessor.kernel_name=adt-project-venv --inplace notebooks/03_proyek_akhir_klasik_vs_ml.ipynb
```

Untuk reproduksi hasil Proyek Akhir, data mentah dan olahan (`data/processed/pm25_surakarta_weekly_model.csv`)
sudah tersedia di repo sehingga tidak perlu mengunduh ulang dari internet. `src/fetch_openmeteo.py`
hanya diperlukan jika ingin menarik ulang data mentah dari Open-Meteo API.

### Lingkungan Terverifikasi (`.venv`)

- **OS & Python:** Windows (`Windows-10-10.0.26300-SP0`), Python `3.11.9`
- **Random Seed:** `RANDOM_SEED = 42` (`random`, `numpy`, `scikit-learn`, `xgboost`)
- **Pustaka Utama:** `numpy 2.4.6`, `pandas 3.1.2`, `scipy 1.17.1`, `statsmodels 0.15.0`,
  `scikit-learn 1.9.1`, `xgboost 3.2.0`, `matplotlib 3.11.2`, `openpyxl 3.1.5`,
  `python-docx 1.2.0`, `nbformat 5.11.1`, `nbconvert 7.17.2`, `ipykernel 7.4.0`,
  `jupyterlab 4.6.7`, `pypdf 7.3.1` (`pip check`: tidak ada konflik).

### Notebook Interaktif

```powershell
jupyter lab notebooks/03_proyek_akhir_klasik_vs_ml.ipynb
```

Notebook `01_analisis_pm25_surakarta.ipynb` dan `02_boosting_dan_perbandingan_model.ipynb`
dipertahankan sebagai arsip progres Pertemuan 1–11, sedangkan
`03_proyek_akhir_klasik_vs_ml.ipynb` merupakan notebook utama Proyek Akhir (`92 | 12 | 12`).

## Output Proyek Akhir

- `outputs/proyek_akhir/results_proyek_akhir.json` — ringkasan lengkap metrik, koefisien, prediksi uji, dan uji DM.
- `outputs/proyek_akhir/tables/` — 17 tabel evaluasi & diagnostik (`tab00`–`tab10`).
- `outputs/proyek_akhir/figures/` — 8 grafik beresolusi tinggi (`fig01`–`fig08`).

## Lisensi dan Sitasi

Kode proyek ini dibuat untuk keperluan mata kuliah Analisis Data Time Series.
Data mengikuti ketentuan lisensi Open-Meteo/CAMS; sitasi sumber data tercantum di
laporan. Sitasi data:

> Copernicus Atmosphere Monitoring Service. (2024). *CAMS global reanalysis (EAC4)*.
> ECMWF. https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4

> Open-Meteo. (2026). *Air quality API documentation*.
> https://open-meteo.com/en/docs/air-quality-api
