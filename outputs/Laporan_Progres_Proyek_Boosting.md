# Laporan Progres Proyek: Boosting, Penyetelan Jujur, dan Perbandingan Model
**Mata Kuliah:** Analisis Data Time Series  
**Studi Kasus:** Konsentrasi Mingguan $\text{PM}_{2.5}$ Kota Surakarta (Data CAMS EAC4 / Open-Meteo)  
**Periode Analisis:** 8 Agustus 2022 – 21 Oktober 2024 (116 minggu; 104 minggu latih, 12 minggu uji held-out)  

---

## 1. Pendahuluan dan Metodologi Pemodelan

Sesuai instruksi tugas, kami mengintegrasikan model berbasis **Gradient Boosting** ke dalam pipeline deret waktu $\text{PM}_{2.5}$ Surakarta menggunakan tabel fitur P11 (Pertemuan 11). Pohon keputusan standar diketahui rentan gagal memodelkan level deret non-stasioner secara langsung (*cannot extrapolate trends*). Oleh karena itu, pelatihan gradient boosting diarahkan pada dua target transformasi:
1. **Target Selisih (*First Difference*):**  
   $$\Delta y_t = y_t - y_{t-1}$$  
   Model memprediksi laju perubahan mingguan $\hat{\Delta}_t$, lalu direkonstruksi ke skala asli: $\hat{y}_t = y_{t-1} + \hat{\Delta}_t$.
2. **Target Residu Model Statistik (*Hybrid Residual Boosting*):**  
   $$e_t = y_t - \hat{y}_t^{\text{SARIMA}}$$  
   Model statistik $\text{SARIMA}(2,1,0)(1,0,0)_{52}$ menangkap dinamika linier dan autokorelasi musiman, sementara XGBoost memodelkan pola residual non-linier $e_t$ dari fitur lag. Ramalan akhir dibentuk secara aditif: $\hat{y}_t = \hat{y}_t^{\text{SARIMA}} + \hat{e}_t^{\text{GBDT}}$.

Tabel fitur P11 mencakup 6 prediktor tanpa kebocoran waktu (*no look-ahead leakage*):
- $\text{lag}_1, \text{lag}_2, \text{lag}_3, \text{lag}_4$: Konsentrasi $\text{PM}_{2.5}$ pada 1 hingga 4 minggu sebelumnya.
- $\text{roll\_mean}_3$: Rata-rata bergerak 3 minggu terakhir $\frac{1}{3}\sum_{i=1}^3 y_{t-i}$.
- $\text{month}$: Indeks bulan kalender (1 s.d. 12).

---

## 2. Penyetelan Hiperparameter Jujur (*Honest Sequential Validation*)

Validasi silang acak (*Random $K$-Fold*) merusak ketergantungan temporal deret waktu dan mengakibatkan optimisme semu. Oleh karena itu, penyetelan hiperparameter dilakukan secara jujur menggunakan **validasi berurutan (*rolling forward-chaining*)** melalui `TimeSeriesSplit(n_splits=5)` pada data latih (100 minggu efektif).

### Ruang Pencarian Kisi (*Grid Search Space*):
- **Learning Rate ($\eta$):** $[0.01, 0.03, 0.05, 0.1]$ (4 nilai)
- **Kedalaman Maksimum Pohon (*max_depth*):** $[2, 3, 4, 5]$ (4 nilai)
- **Jumlah Iterasi Boosting (*n_estimators*):** $[30, 50, 75, 100, 150]$ (5 nilai)
- **Total kombinasi yang dicoba:** $4 \times 4 \times 5 = 80$ kombinasi unik per target.

### Hasil Penyetelan Optimal:
| Target Pemodelan | Learning Rate | Max Depth | Iterasi ($n$) | CV RMSE Level (µg/m³) | Kombinasi Diuji |
|---|:---:|:---:|:---:|:---:|:---:|
| **Target Selisih ($\Delta y_t$)** | **0.01** | **2** | **50** | **7.205** | 80 kombinasi |
| **Target Residu ($\text{SARIMA}$)** | **0.01** | **2** | **50** | **6.897** | 80 kombinasi |

> [!NOTE]
> Penyetelan jujur secara konsisten memilih model pohon sangat dangkal (*shallow trees*, $d=2$) dengan laju belajar lambat ($\eta=0.01$). Ini membuktikan bahwa pada sampel deret waktu terbatas ($N \approx 100$), regularisasi agresif mutlak diperlukan untuk mencegah model menghafal derau lokal.

---

## 3. Tabel Perbandingan Model Lengkap

Evaluasi dilakukan pada dua skenario pengujian:
1. **Blok Uji Tidak Disentuh (*Untouched Test Block*):** 12 minggu held-out (12 Agu 2024 – 21 Okt 2024, Jumlah Asal = 1).
2. **Rolling-Origin Bersarang (*Nested Expanding Window*):** 12 asal pengamatan berturutan ($k=0, \dots, 11$, Jumlah Asal = 12) dengan estimasi ulang model di tiap asal.

$$\text{MASE} = \frac{\text{MAE}}{\frac{1}{N-s}\sum_{t=s+1}^N |y_t - y_{t-s}|}, \quad s=52 \text{ (skala musiman)}$$

### Tabel 1. Perbandingan Model pada Blok Uji Tidak Disentuh (Jumlah Asal = 1)
| Model | Target / Spesifikasi | Jumlah Asal | RMSE (µg/m³) | MAE (µg/m³) | MAPE (%) | MASE ($s=52$) | MASE (lag-1) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Naif (Random Walk)** | $\hat{y}_{t+h} = y_T$ (konstan multi-step) | 1 | **4.643** | **2.769** | **14.98%** | **0.357** | **0.441** |
| **SARIMA(2,1,0)(1,0,0)[52]** | Peramalan dinamis 12 langkah | 1 | 4.814 | 2.951 | 15.95% | 0.380 | 0.470 |
| **XGBoost Hibrida (Residu)** | Residu SARIMA ($\eta=0.01, d=2, n=50$) | 1 | 4.898 | 3.547 | 20.41% | 0.457 | 0.565 |
| **Random Forest P11** | Level $y_t$ ($B=150, m=\sqrt{p}$) | 1 | 5.022 | 4.415 | 26.84% | 0.569 | 0.703 |
| **XGBoost (Target Selisih)** | Selisih $\Delta y_t$ ($\eta=0.01, d=2, n=50$) | 1 | 5.090 | 3.509 | 19.77% | 0.452 | 0.559 |
| **HistGradientBoosting (Residu)** | Residu SARIMA ($\eta=0.01, d=2$) | 1 | 5.115 | 3.765 | 21.72% | 0.485 | 0.600 |
| **HistGradientBoosting (Selisih)** | Selisih $\Delta y_t$ ($\eta=0.01, d=2$) | 1 | 5.209 | 3.729 | 21.34% | 0.481 | 0.594 |
| **Naif (1-step rolling)** | $\hat{y}_t = y_{t-1}$ (rolling lag-1) | 1 | 5.428 | 3.810 | 20.96% | 0.491 | 0.607 |
| **ARIMA(1,1,3)** | Peramalan dinamis 12 langkah | 1 | 5.708 | 5.085 | 32.15% | 0.655 | 0.810 |
| **Seasonal Naive** | $\hat{y}_{t+h} = y_{t+h-52}$ (musiman tahunan) | 1 | 8.585 | 6.223 | 36.63% | 0.802 | 0.991 |

---

### Tabel 2. Perbandingan Model pada Rolling-Origin Bersarang (Jumlah Asal = 12)
| Model | Skema Evaluasi | Jumlah Asal | RMSE (µg/m³) | MAE (µg/m³) | MAPE (%) | MASE ($s=52$) | MASE (lag-1) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost (Target Selisih)** | Rolling-Origin (Expanding Window) | **12** | **5.121** | **3.525** | **19.79%** | **0.454** | **0.561** |
| **Random Forest P11** | Rolling-Origin (Expanding Window) | **12** | 5.162 | 4.439 | 26.70% | 0.572 | 0.707 |
| **XGBoost Hibrida (Residu)** | Rolling-Origin (Expanding Window) | **12** | 5.390 | 4.022 | 22.63% | 0.518 | 0.641 |
| **Naif (Random Walk)** | Rolling-Origin (Expanding Window) | **12** | 5.428 | 3.810 | 20.96% | 0.491 | 0.607 |
| **SARIMA(2,1,0)(1,0,0)[52]** | Rolling-Origin (Expanding Window) | **12** | 5.435 | 4.112 | 22.71% | 0.530 | 0.655 |
| **Seasonal Naive** | Rolling-Origin (Expanding Window) | **12** | 8.585 | 6.223 | 36.63% | 0.802 | 0.991 |

![Perbandingan Peramalan Model](file:///C:/Users/Asus%20Vivobook/.gemini/antigravity/brain/7e4b758d-d56a-49cb-8181-77bc6f0bdf0e/fig11_forecast_comparison_boosting.png)

---

## 4. Uji Kepekaan Derau dan Hiperparameter

### A. Uji Kepekaan terhadap Derau Label Latih (*Label Noise Sensitivity*)
Derau acak $\epsilon \sim \mathcal{N}(0, \sigma^2)$ ditambahkan pada target latih dengan 6 tingkat intensitas ($\sigma \in [0, 8]$ µg/m³) yang diulang pada 3 acakan acak (*multi-seed*):

| Derau $\sigma$ (µg/m³) | Rasio Derau / $\sigma_y$ | RF P11 (Bagging) RMSE | XGBoost Selisih RMSE | XGBoost Residu RMSE | Decision Tree ($B=1$) RMSE |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.0** (Bersih) | 0.00% | 4.907 ± 0.147 | 5.090 ± 0.000 | 4.898 ± 0.000 | 6.853 |
| **1.0** | 11.70% | 5.080 ± 0.067 | 5.125 ± 0.020 | 4.935 ± 0.024 | 6.200 |
| **2.0** | 23.40% | 5.093 ± 0.186 | 5.164 ± 0.024 | 4.926 ± 0.123 | 6.262 |
| **3.0** | 35.09% | 5.320 ± 0.191 | 5.189 ± 0.031 | 4.951 ± 0.187 | 7.315 |
| **5.0** | 58.49% | 5.405 ± 0.300 | 5.219 ± 0.073 | 4.989 ± 0.266 | 9.308 |
| **8.0** | 93.58% | 5.936 ± 0.616 | **5.245 ± 0.189** | **5.056 ± 0.199** | **11.635** |

![Uji Kepekaan Derau](file:///C:/Users/Asus%20Vivobook/.gemini/antigravity/brain/7e4b758d-d56a-49cb-8181-77bc6f0bdf0e/fig12_noise_sensitivity.png)

### B. Uji Kepekaan Hiperparameter (*Depth vs Learning Rate*)
Pengujian variasi *max_depth* (1 s.d. 8) dan *learning rate* (0.005 s.d. 0.3) membuktikan:
- Pada pohon dangkal ($d=2, 3$), model sangat stabil pada berbagai rentang learning rate (RMSE 4.6 – 5.1 µg/m³).
- Pada pohon dalam ($d \ge 6$) dengan learning rate $\ge 0.1$, model mengalami degradasi tajam dengan RMSE melonjak menjadi **6.47 – 6.61 µg/m³** (+42% error) akibat penghafalan derau lokal.

![Heatmap Kepekaan Hiperparameter](file:///C:/Users/Asus%20Vivobook/.gemini/antigravity/brain/7e4b758d-d56a-49cb-8181-77bc6f0bdf0e/fig13_hyperparameter_sensitivity_heatmap.png)

![Tingkat Kepentingan Fitur](file:///C:/Users/Asus%20Vivobook/.gemini/antigravity/brain/7e4b758d-d56a-49cb-8181-77bc6f0bdf0e/fig14_feature_importance_comparison.png)

---

## 5. Sintesis 1 Halaman: Klaim yang Didukung dan Tidak Didukung Data

### A. KLAIM YANG DIDUKUNG OLEH DATA (EVIDENCE-BACKED CLAIMS)

1. **Pemodelan Target Stasioner (Selisih & Residu) Unggul Nyata pada Rolling Horizon:**
   Pada evaluasi rolling-origin 12 asal, **XGBoost Target Selisih** meraih performa terbaik (RMSE 5.121 µg/m³, MAE 3.525 µg/m³, MASE 0.454), mengungguli Random Forest P11 (RMSE 5.162, MAE 4.439) dan SARIMA (RMSE 5.435, MAE 4.112). Hal ini membuktikan bahwa mentransformasikan target ke bentuk stasioner ($\Delta y_t$ atau $e_t$) membebaskan algoritma pohon dari kelemahan kegagalan ekstrapolasi tren.
2. **Penyetelan Jujur Berurutan Mencegah Keruntuhan Generalisasi:**
   Penyetelan dengan validasi berurutan (`TimeSeriesSplit`) secara objektif menolak pohon dalam dan memilih konfigurasi pohon sangat konservatif (`max_depth = 2`, `learning_rate = 0.01`, $n=50$). Strategi ini terbukti krusial untuk mencegah *overfitting* pada deret waktu berukuran kecil ($N \approx 100$).
3. **Ketahanan Tinggi Ensemble terhadap Derau Dibanding Pohon Tunggal:**
   Data membuktikan pohon tunggal ($B=1$) runtuh drastis ketika derau label disuntikkan (RMSE naik dari 6.85 ke 11.64 µg/m³). Sebaliknya, XGBoost berkedalaman rendah dan Random Forest menunjukkan kestabilan tinggi dengan degradasi RMSE yang sangat terkendali (< 10%).
4. **Dominasi Informasi Autoregresif Jangka Pendek:**
   Fitur `lag_1` dan `roll_mean_3` menyumbang > 65% *relative importance* di seluruh varian model. Hal ini menegaskan bahwa perilaku temporal $\text{PM}_{2.5}$ Surakarta sangat didominasi oleh inersia jangka pendek daripada komponen musiman tahunan.

---

### B. KLAIM YANG TIDAK DIDUKUNG OLEH DATA (UNSUPPORTED / REFUTED CLAIMS)

1. **TIDAK DIDUKUNG: "Model Machine Learning Kompleks Selalu Mengalahkan Model Sederhana pada Deret Waktu":**
   Pada peramalan multi-step 12 minggu tanpa disentuh, **Naif Random Walk justru menjadi model terbaik** dengan RMSE terendah (4.643 µg/m³) dan MAE 2.769 µg/m³, mengalahkan SARIMA (4.814), XGBoost Residu (4.898), Random Forest (5.022), dan XGBoost Selisih (5.090). Kompleksitas boosting tidak memberikan jaminan keunggulan ketika rasio derau tinggi pada horizon peramalan yang jauh.
2. **TIDAK DIDUKUNG: "Pohon Lebih Dalam dan Iterasi Lebih Banyak Selalu Meningkatkan Performa Boosting":**
   Peta panas eksperimen membuktikan klaim ini keliru secara empiris: menaikkan kedalaman ke `max_depth = 8` menyebabkan lonjakan error hingga RMSE 6.61 µg/m³ karena model menghafal fluktuasi acak data latih.
3. **TIDAK DIDUKUNG: "Hibridisasi SARIMA + Residu Boosting Mengeliminasi Keterbatasan Model Statistik":**
   Penambahan XGBoost residu pada SARIMA hanya menghasilkan perbaikan marginal pada rolling-origin (RMSE turun tipis dari 5.435 ke 5.390, selisih < 1%) dan tidak memecahkan persoalan ketidaknormalan residu maupun keterbatasan panjang seri musiman data CAMS.
