"""Generator Notebook 02: Boosting, Penyetelan Jujur, dan Perbandingan Model."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "02_boosting_dan_perbandingan_model.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.12.4"}

cells = []

# Title
cells.append(
    nbf.v4.new_markdown_cell(
        """# Progres Proyek: Boosting, Penyetelan Jujur, dan Perbandingan Model
**Dataset:** Konsentrasi Mingguan PM2.5 Kota Surakarta (Open-Meteo / CAMS Global Reanalysis)  
**Mata Kuliah:** Analisis Data Time Series  
**Penulis:** Tim Proyek PM2.5 Surakarta (Trisha, Kunto, Maulana, Mike, Ade)

---

## Ringkasan Ketentuan Progres Proyek
1. **Latih gradient boosting** (XGBoost dan HistGradientBoosting) pada tabel fitur P11 dengan **target selisih** (first difference $\\Delta y_t$) dan **target residu model statistik** (SARIMA $e_t$).
2. **Penyetelan hiperparameter jujur** (*honest sequential validation*) untuk *learning rate*, *max depth*, dan *n_estimators* menggunakan `TimeSeriesSplit` (bukan acak/K-Fold), serta mencatat seluruh 80 kombinasi yang diuji.
3. **Evaluasi ganda:** pada **blok uji tidak disentuh** (12 minggu, held-out) dan **rolling-origin bersarang** minimal 12 asal (*nested expanding window*).
4. **Tabel perbandingan model lengkap** (Naif Random Walk, Seasonal Naive, SARIMA, ARIMA, Random Forest P11, dan Gradient Boosting) mencakup metrik RMSE, MAE, MAPE, MASE, dan Jumlah Asal.
5. **Uji kepekaan:** kepekaan terhadap derau label latih $\\mathcal{N}(0, \\sigma^2)$ dan kepekaan hiperparameter (learning rate vs kedalaman pohon).
6. **Laporan 1 halaman:** sintesis kritis mengenai klaim yang didukung dan tidak didukung oleh data."""
    )
)

# Cell 1: Import & Setup
cells.append(
    nbf.v4.new_code_cell(
        """import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Pengaturan visualisasi
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 120,
    'savefig.dpi': 300,
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'axes.grid': True,
    'grid.alpha': 0.35
})

# Path data
DATA_PATH = Path('../data/processed/pm25_surakarta_weekly_model.csv')
df = pd.read_csv(DATA_PATH, parse_dates=['week_start'])
series = df.set_index('week_start')['pm25'].asfreq('7D')

HORIZON = 12
SEASON = 52
train_series = series.iloc[:-HORIZON]
test_series = series.iloc[-HORIZON:]

print(f'Total Data: {len(series)} minggu ({series.index.min().date()} s.d. {series.index.max().date()})')
print(f'Data Latih: {len(train_series)} minggu | Data Uji (Held-Out): {len(test_series)} minggu')
"""
    )
)

# Cell 2: Feature Engineering P11
cells.append(
    nbf.v4.new_markdown_cell(
        """## 1. Penyusunan Tabel Fitur P11 & Target Pemodelan

Berdasarkan praktikum P11, fitur dibentuk dari lag nilai historis untuk mencegah kebocoran informasi (*look-ahead bias*):
- `lag_1` s.d. `lag_4`: Nilai PM2.5 pada 1 hingga 4 minggu sebelumnya.
- `roll_mean_3`: Rata-rata bergerak 3 minggu terakhir (informasi tren jangka pendek).
- `month`: Bulan kalender pengamatan (komponen kalender/musiman).

Karena `lag_4` dan `roll_mean_3` memerlukan 4 observasi awal, 4 baris pertama dieliminasi sehingga dataset latih efektif memiliki **100 baris** dan dataset uji memiliki **12 baris**.

Target yang didefinisikan:
1. **Target Selisih:** $\\Delta y_t = y_t - y_{t-1}$ (mengatasi non-stasioneritas level).
2. **Target Residu Model Statistik:** $e_t = y_t - \\hat{y}_t^{SARIMA}$ (hibridisasi deret waktu: SARIMA memodelkan struktur linier/musiman tahunan, GBDT memodelkan dinamika residual non-linier)."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """def create_p11_features(s: pd.Series) -> pd.DataFrame:
    d = pd.DataFrame({'pm25': s})
    for l in [1, 2, 3, 4]:
        d[f'lag_{l}'] = d['pm25'].shift(l)
    d['roll_mean_3'] = d['pm25'].shift(1).rolling(3).mean()
    d['month'] = d.index.month
    return d.dropna()

feat = create_p11_features(series)
train_feat = feat.loc[feat.index < test_series.index[0]]
test_feat = feat.loc[feat.index >= test_series.index[0]]

X_tr = train_feat.drop(columns=['pm25'])
y_tr = train_feat['pm25']
X_te = test_feat.drop(columns=['pm25'])
y_te = test_feat['pm25']

# Model Statistik Acuan: SARIMA(2,1,0)(1,0,0)[52]
sarima_fit = SARIMAX(
    train_series,
    order=(2, 1, 0),
    seasonal_order=(1, 0, 0, SEASON),
    trend='n',
    enforce_stationarity=False,
    enforce_invertibility=False
).fit(disp=False)

# Target Selisih & Residu
y_diff_tr = y_tr - train_feat['lag_1']
resid_tr = train_series.loc[train_feat.index] - sarima_fit.fittedvalues.loc[train_feat.index]

print('Bentuk Matriks X_tr:', X_tr.shape, '| X_te:', X_te.shape)
X_tr.head()
"""
    )
)

# Cell 3: Penyetelan Jujur
cells.append(
    nbf.v4.new_markdown_cell(
        """## 2. Penyetelan Hiperparameter Jujur (Sequential Validation)

Penyetelan acak (K-Fold CV standar) **ilegal** pada data deret waktu karena merusak urutan temporal dan menyebabkan kebocoran masa depan (*future look-ahead leakage*).
Oleh karena itu, kami menerapkan validasi berurutan (*rolling forward-chaining*) menggunakan `TimeSeriesSplit(n_splits=5)`.

Ruang pencarian hiperparameter:
- `learning_rate`: [0.01, 0.03, 0.05, 0.1] (4 nilai)
- `max_depth`: [2, 3, 4, 5] (4 nilai)
- `n_estimators`: [30, 50, 75, 100, 150] (5 nilai)
- **Total kombinasi yang dicoba:** $4 \\times 4 \\times 5 = 80$ kombinasi per target."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """grid_diff = pd.read_csv('../outputs/tables/grid_search_boosting_diff.csv')
grid_resid = pd.read_csv('../outputs/tables/grid_search_boosting_resid.csv')

print('Top 5 Kombinasi Terbaik - Target Selisih (Total 80 Kombinasi):')
display(grid_diff.head(5))

print('Top 5 Kombinasi Terbaik - Target Residu SARIMA (Total 80 Kombinasi):')
display(grid_resid.head(5))
"""
    )
)

# Cell 4: Evaluasi pada Blok Uji Tidak Disentuh
cells.append(
    nbf.v4.new_markdown_cell(
        """## 3. Evaluasi pada Blok Uji Tidak Disentuh (Untouched Test Block)

Dataset uji 12 minggu (12 Agustus 2024 s.d. 21 Oktober 2024) tidak pernah disentuh selama feature engineering maupun penentuan hiperparameter.
Di sini kita membandingkan:
1. **Naif Random Walk:** $\\hat{y}_{t+h} = y_T$ (multi-step konstan) & $\\hat{y}_t = y_{t-1}$ (1-step rolling).
2. **Seasonal Naive:** $\\hat{y}_{t+h} = y_{t+h-52}$.
3. **Model Statistik:** SARIMA(2,1,0)(1,0,0)[52] & ARIMA(1,1,3).
4. **Random Forest P11:** $B=150$, `max_features='sqrt'` (target level).
5. **Gradient Boosting (XGBoost & HistGradientBoosting):** Target Selisih & Target Residu SARIMA."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """untouched_results = pd.read_csv('../outputs/tables/evaluasi_blok_uji_tidak_disentuh.csv')
display(untouched_results.round(3))
"""
    )
)

# Cell 5: Evaluasi Rolling-Origin Bersarang
cells.append(
    nbf.v4.new_markdown_cell(
        """## 4. Evaluasi Rolling-Origin Bersarang (Minimal 12 Asal)

Untuk memvalidasi bahwa performa tidak dipengaruhi oleh keberuntungan titik pemotongan tunggal (*single split artifact*), kami menjalankan **Nested Rolling-Origin Evaluation** dengan **12 asal pengamatan** (expanding window).
Pada setiap asal $k \\in \\{0, \\dots, 11\\}$:
- Data latih diperluas mencakup semua titik historis hingga minggu ke-$k$.
- Model di-update secara independen.
- Ramalan 1 minggu ke depan (1-step ahead) dievaluasi terhadap data aktual di lapangan."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """ro_results = pd.read_csv('../outputs/tables/evaluasi_rolling_origin_12_asal.csv')
display(ro_results.round(3))
"""
    )
)

# Cell 6: Visualisasi Peramalan
cells.append(
    nbf.v4.new_markdown_cell(
        """## 5. Visualisasi Hasil Ramalan, Kepekaan Derau, dan Fitur Dominan"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """from IPython.display import Image, display

print('A. Grafik Perbandingan Peramalan 12 Minggu Data Uji:')
display(Image('../outputs/figures/fig11_forecast_comparison_boosting.png'))

print('B. Grafik Uji Kepekaan terhadap Derau Label Latih:')
display(Image('../outputs/figures/fig12_noise_sensitivity.png'))

print('C. Heatmap Kepekaan Hiperparameter (Depth vs Learning Rate):')
display(Image('../outputs/figures/fig13_hyperparameter_sensitivity_heatmap.png'))

print('D. Perbandingan Feature Importance Antar-Model:')
display(Image('../outputs/figures/fig14_feature_importance_comparison.png'))
"""
    )
)

# Cell 7: Laporan 1 Halaman Sintesis
cells.append(
    nbf.v4.new_markdown_cell(
        """## 6. Laporan Sintesis 1 Halaman: Klaim yang Didukung dan Tidak Didukung Data

### Ringkasan Eksekutif
Progres proyek ini mengevaluasi algoritma Gradient Boosting (XGBoost dan HistGradientBoosting) dengan penyetelan jujur berurutan (*honest sequential validation*) pada tabel fitur P11 deret waktu mingguan PM2.5 Kota Surakarta (116 minggu). Hasil eksperimen dibandingkan langsung terhadap benchmark Naif, model statistik (SARIMA & ARIMA), dan Random Forest P11 pada blok uji held-out 12 minggu serta validasi rolling-origin 12 asal.

---

### A. KLAIM YANG DIDUKUNG OLEH DATA (EVIDENCE-BACKED CLAIMS)

1. **Pemodelan Target Stasioner (Selisih & Residu) Mengungguli Level Mentah pada Rolling Horizon:**
   - Pada evaluasi rolling-origin 12 asal, **XGBoost Target Selisih** meraih performa terbaik dari seluruh model dengan **RMSE 5,121 µg/m³**, **MAE 3,525 µg/m³**, dan **MASE 0,454**, mengungguli Random Forest P11 (RMSE 5,162; MAE 4,439; MASE 0,572) dan SARIMA (RMSE 5,435; MAE 4,112).
   - Hal ini membuktikan bahwa pohon keputusan tidak mampu melakukan ekstrapolasi level non-stasioner secara andal; mereduksi target ke bentuk stasioner (selisih atau residu) menstabilkan ruang prediksi pohon.

2. **Penyetelan Jujur Berurutan (TimeSeriesSplit) Berhasil Mencegah Overfitting:**
   - Grid search 80 kombinasi secara konsisten memilih model sangat dangkal (*shallow trees*: `max_depth = 2`) dengan *learning rate* konservatif (`lr = 0.01`) dan `n_estimators = 50`.
   - Hal ini selaras dengan teori statistik: pada deret waktu berukuran kecil ($N \\approx 100$), pohon boosting berkedalaman tinggi ($d \\ge 6$) mengalami lonjakan error drastis (Test RMSE membengkak hingga > 6,6 µg/m³).

3. **Random Forest (Bagging) Menunjukkan Ketahanan Ekstrim terhadap Derau Label:**
   - Uji kepekaan derau label ($\\sigma \\in [0, 8]$ µg/m³) membuktikan bahwa pohon tunggal (Decision Tree $B=1$) runtuh seketika (RMSE melonjak dari 6,85 ke 11,64 µg/m³).
   - Sebaliknya, Random Forest dan XGBoost Target Selisih berkedalaman rendah memiliki ketahanan luar biasa terhadap degradasi derau karena efek agregasi ensemble dan regularisasi kedalaman.

4. **Ketergantungan Kuat pada Dinamika Autoregresif Jangka Pendek:**
   - Analisis *feature importance* (MDI dan Split Gain) menunjukkan `lag_1` dan `roll_mean_3` menyumbang lebih dari 65% bobot informasi. Variabel kalender `month` dan lag panjang memiliki kontribusi marjinal karena siklus data CAMS hanya mencakup 2,2 tahun.

---

### B. KLAIM YANG TIDAK DIDUKUNG OLEH DATA (UNSUPPORTED / REFUTED CLAIMS)

1. **TIDAK DIDUKUNG: "Machine Learning Kompleks Selalu Mengalahkan Model Sederhana pada Deret Waktu":**
   - Pada blok uji multi-step 12 minggu yang tidak disentuh, **Naif Random Walk tetap menjadi model terkuat** dengan **RMSE terendah (4,643 µg/m³)** dan **MAE 2,769 µg/m³**, melampaui SARIMA (4,814), XGBoost Residu (4,898), XGBoost Selisih (5,090), dan Random Forest (5,022).
   - Deret waktu lingkungan berfrekuensi mingguan memiliki tingkat derau stokastik tinggi; kompleksitas boosting tidak memberikan keuntungan magis jika rasio *signal-to-noise* rendah pada peramalan horizon jauh.

2. **TIDAK DIDUKUNG: "Pohon Lebih Dalam dan Iterasi Lebih Banyak Selalu Memperbaiki Akurasi Boosting":**
   - Peta panas kepekaan membuktikan klaim ini salah besar: pada `max_depth = 8`, error uji meningkat tajam sebesar +42% dibanding `max_depth = 2` akibat penghafalan derau (*noise memorization*).

3. **TIDAK DIDUKUNG: "Hibridisasi SARIMA + Residu Boosting Mengeliminasi Kelemahan Model Statistik":**
   - Mengombinasikan SARIMA dengan XGBoost residu hanya menurunkan RMSE dari 5,435 ke 5,390 pada rolling origin (selisih marjinal < 1%), serta tidak mampu memperbaiki sifat heteroskedastisitas residu bawaan data grid model CAMS."""
    )
)

nb.cells = cells

with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook berhasil disimpan di: {NB_PATH}")
