"""Eksperimen Boosting, Penyetelan Jujur, dan Perbandingan Model PM2.5 Surakarta.

Memenuhi ketentuan Progres Proyek:
1. Pelatihan gradient boosting (XGBoost dan HistGradientBoosting) pada tabel fitur P11
   dengan target selisih (difference) dan target residu model statistik (SARIMA).
2. Penyetelan jujur hiperparameter (learning_rate, max_depth, n_estimators) menggunakan
   validasi berurutan (TimeSeriesSplit, bukan acak) dan pencatatan seluruh kombinasi.
3. Evaluasi ganda: pada blok uji 12 minggu yang tidak disentuh (untouched test block)
   dan rolling-origin bersarang minimal 12 asal (nested rolling-origin, 12 origins).
4. Tabel perbandingan model lengkap: Naif, Model Statistik (SARIMA & ARIMA),
   Random Forest P11, dan Gradient Boosting (RMSE, MAE, MAPE, MASE, Jumlah Asal).
5. Uji kepekaan terhadap derau pada label latih dan kepekaan hiperparameter.
6. Pembuatan figur, tabel output, dan data pendukung laporan 1 halaman.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# Setup Direktori
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

for d in (OUT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEASON = 52
HORIZON = 12

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.35,
    }
)

COLORS = {
    "blue": "#1d4ed8",
    "teal": "#0d9488",
    "orange": "#d97706",
    "red": "#dc2626",
    "green": "#059669",
    "gray": "#4b5563",
    "purple": "#7c3aed",
    "black": "#1e293b",
}


def load_dataset() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Muat data mingguan PM2.5 Surakarta dan buat train/test split."""
    csv_path = DATA_DIR / "pm25_surakarta_weekly_model.csv"
    df = pd.read_csv(csv_path, parse_dates=["week_start"])
    df = df.sort_values("week_start").reset_index(drop=True)
    series = df.set_index("week_start")["pm25"].asfreq("7D")

    train_series = series.iloc[:-HORIZON]
    test_series = series.iloc[-HORIZON:]
    return df, series, train_series, test_series


def create_p11_features(s: pd.Series) -> pd.DataFrame:
    """Tabel fitur P11: lag 1-4, rolling mean 3 minggu, dan bulan."""
    d = pd.DataFrame({"pm25": s})
    for l in [1, 2, 3, 4]:
        d[f"lag_{l}"] = d["pm25"].shift(l)
    d["roll_mean_3"] = d["pm25"].shift(1).rolling(3).mean()
    d["month"] = d.index.month
    return d.dropna()


def compute_mase(y_true: np.ndarray, y_pred: np.ndarray, train_values: np.ndarray, season: int = SEASON) -> float:
    """Hitung MASE menggunakan skala musiman (atau lag 1 bila panjang train < season)."""
    mae = float(np.mean(np.abs(y_true - y_pred)))
    if len(train_values) > season:
        scale = float(np.mean(np.abs(train_values[season:] - train_values[:-season])))
    else:
        scale = float(np.mean(np.abs(train_values[1:] - train_values[:-1])))
    return mae / scale if scale > 0 else np.nan


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_values: np.ndarray) -> dict:
    """Hitung metrik evaluasi lengkap."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    mase = compute_mase(y_true, y_pred, train_values, season=SEASON)
    mase_lag1 = compute_mase(y_true, y_pred, train_values, season=1)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "MASE": mase, "MASE_lag1": mase_lag1}


def fit_sarima_model(train_series: pd.Series):
    """Fit model statistik terbaik SARIMA(2,1,0)(1,0,0)[52]."""
    fit = SARIMAX(
        train_series,
        order=(2, 1, 0),
        seasonal_order=(1, 0, 0, SEASON),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    return fit


def honest_sequential_tuning(
    X_tr: pd.DataFrame,
    y_target: pd.Series,
    target_type: str = "selisih",
    y_level_tr: pd.Series | None = None,
    lag1_tr: pd.Series | None = None,
    sarima_fitted_tr: pd.Series | None = None,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Penyetelan hiperparameter jujur menggunakan TimeSeriesSplit (validasi berurutan)."""
    learning_rates = [0.01, 0.03, 0.05, 0.1]
    max_depths = [2, 3, 4, 5]
    n_estimators_list = [30, 50, 75, 100, 150]

    total_combinations = len(learning_rates) * len(max_depths) * len(n_estimators_list)
    print(f"\n[Penyetelan Jujur - Target {target_type.upper()}] Menguji {total_combinations} kombinasi hiperparameter...")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    grid_results = []

    for lr in learning_rates:
        for depth in max_depths:
            for n_est in n_estimators_list:
                cv_rmse_target = []
                cv_rmse_level = []
                cv_mae_level = []

                for fold, (train_idx, val_idx) in enumerate(tscv.split(X_tr)):
                    X_cv_tr, X_cv_val = X_tr.iloc[train_idx], X_tr.iloc[val_idx]
                    y_cv_tr, y_cv_val = y_target.iloc[train_idx], y_target.iloc[val_idx]

                    model = XGBRegressor(
                        n_estimators=n_est,
                        max_depth=depth,
                        learning_rate=lr,
                        random_state=42,
                        verbosity=0,
                    )
                    model.fit(X_cv_tr, y_cv_tr)
                    pred_target = model.predict(X_cv_val)

                    cv_rmse_target.append(np.sqrt(mean_squared_error(y_cv_val, pred_target)))

                    # Rekonstruksi ke level asli
                    if target_type == "selisih":
                        pred_level = lag1_tr.iloc[val_idx].values + pred_target
                        actual_level = y_level_tr.iloc[val_idx].values
                    elif target_type == "residu":
                        pred_level = sarima_fitted_tr.iloc[val_idx].values + pred_target
                        actual_level = y_level_tr.iloc[val_idx].values
                    else:
                        pred_level = pred_target
                        actual_level = y_level_tr.iloc[val_idx].values

                    cv_rmse_level.append(np.sqrt(mean_squared_error(actual_level, pred_level)))
                    cv_mae_level.append(mean_absolute_error(actual_level, pred_level))

                mean_rmse_target = float(np.mean(cv_rmse_target))
                mean_rmse_level = float(np.mean(cv_rmse_level))
                mean_mae_level = float(np.mean(cv_mae_level))

                grid_results.append(
                    {
                        "target_type": target_type,
                        "learning_rate": lr,
                        "max_depth": depth,
                        "n_estimators": n_est,
                        "cv_rmse_target": mean_rmse_target,
                        "cv_rmse_level": mean_rmse_level,
                        "cv_mae_level": mean_mae_level,
                    }
                )

    grid_df = pd.DataFrame(grid_results).sort_values("cv_rmse_level").reset_index(drop=True)
    best_params = grid_df.iloc[0].to_dict()
    print(f"Optimal {target_type.upper()}: lr={best_params['learning_rate']}, depth={int(best_params['max_depth'])}, n_est={int(best_params['n_estimators'])}, CV RMSE Level: {best_params['cv_rmse_level']:.3f}")
    return grid_df, best_params


def evaluate_models_untouched(
    train_series: pd.Series,
    test_series: pd.Series,
    X_tr: pd.DataFrame,
    y_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    best_diff_params: dict,
    best_resid_params: dict,
    sarima_fit,
) -> tuple[pd.DataFrame, dict]:
    """Evaluasi pada Blok Uji 12 Minggu yang Tidak Disentuh (Untouched Test Block)."""
    rows = []
    preds = {}

    train_vals = train_series.values
    test_vals = test_series.values

    # 1. Naif (Random walk level)
    # Naif multi-step (konstan y_T)
    pred_naive_rw = np.repeat(train_series.values[-1], HORIZON)
    m = compute_metrics(test_vals, pred_naive_rw, train_vals)
    rows.append({"Model": "Naif (Random Walk)", "Target / Spesifikasi": "ŷₜ₊ₕ = yₜ (konstan multi-step)", "Jumlah Asal": 1, **m})
    preds["Naif (Random Walk)"] = pred_naive_rw

    # Naif 1-step rolling (ŷₜ = yₜ₋₁)
    pred_naive_1step = test_feat["lag_1"].values
    m = compute_metrics(test_vals, pred_naive_1step, train_vals)
    rows.append({"Model": "Naif (1-step rolling)", "Target / Spesifikasi": "ŷₜ = yₜ₋₁ (rolling lag-1)", "Jumlah Asal": 1, **m})
    preds["Naif (1-step rolling)"] = pred_naive_1step

    # 2. Seasonal Naive
    pred_snaive = train_series.values[-SEASON:][:HORIZON]
    m = compute_metrics(test_vals, pred_snaive, train_vals)
    rows.append({"Model": "Seasonal Naive", "Target / Spesifikasi": "ŷₜ₊ₕ = yₜ₊ₕ₋₅₂ (musiman tahunan)", "Jumlah Asal": 1, **m})
    preds["Seasonal Naive"] = pred_snaive

    # 3. Model Statistik: SARIMA(2,1,0)(1,0,0)[52]
    # Forecast 12-step dinamis
    pred_sarima_12 = np.asarray(sarima_fit.forecast(HORIZON))
    m = compute_metrics(test_vals, pred_sarima_12, train_vals)
    rows.append({"Model": "SARIMA(2,1,0)(1,0,0)[52]", "Target / Spesifikasi": "Peramalan dinamis 12 langkah", "Jumlah Asal": 1, **m})
    preds["SARIMA(2,1,0)(1,0,0)[52]"] = pred_sarima_12

    # 4. Model Statistik: ARIMA(1,1,3)
    fit_arima = SARIMAX(train_series, order=(1, 1, 3), trend="n", enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    pred_arima = np.asarray(fit_arima.forecast(HORIZON))
    m = compute_metrics(test_vals, pred_arima, train_vals)
    rows.append({"Model": "ARIMA(1,1,3)", "Target / Spesifikasi": "Peramalan dinamis 12 langkah", "Jumlah Asal": 1, **m})
    preds["ARIMA(1,1,3)"] = pred_arima

    # 5. Random Forest P11 (Tuned B=150, max_features='sqrt')
    rf_p11 = RandomForestRegressor(n_estimators=150, max_features="sqrt", random_state=42).fit(X_tr, y_tr)
    pred_rf_p11 = rf_p11.predict(X_te)
    m = compute_metrics(test_vals, pred_rf_p11, train_vals)
    rows.append({"Model": "Random Forest P11", "Target / Spesifikasi": "Level yₜ (B=150, max_features=sqrt)", "Jumlah Asal": 1, **m})
    preds["Random Forest P11"] = pred_rf_p11

    # 6. Gradient Boosting (XGBoost) - Target Selisih
    y_diff_tr = y_tr - train_feat["lag_1"]
    xgb_diff = XGBRegressor(
        n_estimators=int(best_diff_params["n_estimators"]),
        max_depth=int(best_diff_params["max_depth"]),
        learning_rate=float(best_diff_params["learning_rate"]),
        random_state=42,
        verbosity=0,
    ).fit(X_tr, y_diff_tr)
    pred_xgb_diff_delta = xgb_diff.predict(X_te)
    pred_xgb_diff_level = test_feat["lag_1"].values + pred_xgb_diff_delta
    m = compute_metrics(test_vals, pred_xgb_diff_level, train_vals)
    rows.append({"Model": "XGBoost (Target Selisih)", "Target / Spesifikasi": f"Selisih Δyₜ (lr={best_diff_params['learning_rate']}, d={int(best_diff_params['max_depth'])}, n={int(best_diff_params['n_estimators'])})", "Jumlah Asal": 1, **m})
    preds["XGBoost (Target Selisih)"] = pred_xgb_diff_level

    # 7. Gradient Boosting (HistGradientBoosting) - Target Selisih
    hgb_diff = HistGradientBoostingRegressor(
        max_iter=int(best_diff_params["n_estimators"]),
        max_depth=int(best_diff_params["max_depth"]),
        learning_rate=float(best_diff_params["learning_rate"]),
        random_state=42,
    ).fit(X_tr, y_diff_tr)
    pred_hgb_diff_level = test_feat["lag_1"].values + hgb_diff.predict(X_te)
    m = compute_metrics(test_vals, pred_hgb_diff_level, train_vals)
    rows.append({"Model": "HistGradientBoosting (Target Selisih)", "Target / Spesifikasi": f"Selisih Δyₜ (lr={best_diff_params['learning_rate']}, d={int(best_diff_params['max_depth'])})", "Jumlah Asal": 1, **m})
    preds["HistGradientBoosting (Target Selisih)"] = pred_hgb_diff_level

    # 8. Gradient Boosting (XGBoost) - Target Residu Model Statistik (SARIMA)
    # Residu in-sample pada baris fitur
    resid_tr = train_series.loc[train_feat.index] - sarima_fit.fittedvalues.loc[train_feat.index]
    xgb_resid = XGBRegressor(
        n_estimators=int(best_resid_params["n_estimators"]),
        max_depth=int(best_resid_params["max_depth"]),
        learning_rate=float(best_resid_params["learning_rate"]),
        random_state=42,
        verbosity=0,
    ).fit(X_tr, resid_tr)
    pred_xgb_resid = xgb_resid.predict(X_te)
    pred_hybrid_xgb = pred_sarima_12 + pred_xgb_resid
    m = compute_metrics(test_vals, pred_hybrid_xgb, train_vals)
    rows.append({"Model": "XGBoost Hibrida (Residu SARIMA)", "Target / Spesifikasi": f"Residu SARIMA eₜ (lr={best_resid_params['learning_rate']}, d={int(best_resid_params['max_depth'])}, n={int(best_resid_params['n_estimators'])})", "Jumlah Asal": 1, **m})
    preds["XGBoost Hibrida (Residu SARIMA)"] = pred_hybrid_xgb

    # 9. HistGradientBoosting - Target Residu SARIMA
    hgb_resid = HistGradientBoostingRegressor(
        max_iter=int(best_resid_params["n_estimators"]),
        max_depth=int(best_resid_params["max_depth"]),
        learning_rate=float(best_resid_params["learning_rate"]),
        random_state=42,
    ).fit(X_tr, resid_tr)
    pred_hybrid_hgb = pred_sarima_12 + hgb_resid.predict(X_te)
    m = compute_metrics(test_vals, pred_hybrid_hgb, train_vals)
    rows.append({"Model": "HistGradientBoosting (Residu SARIMA)", "Target / Spesifikasi": f"Residu SARIMA eₜ (lr={best_resid_params['learning_rate']}, d={int(best_resid_params['max_depth'])})", "Jumlah Asal": 1, **m})
    preds["HistGradientBoosting (Residu SARIMA)"] = pred_hybrid_hgb

    res_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return res_df, preds, xgb_diff, xgb_resid, rf_p11


def evaluate_nested_rolling_origin(
    series: pd.Series,
    best_diff_params: dict,
    best_resid_params: dict,
    n_origins: int = 12,
) -> pd.DataFrame:
    """Evaluasi Rolling-Origin Bersarang pada minimal 12 asal (12 origins).

    Untuk setiap asal k = 0 s.d. 11:
    - Data latih adalah seluruh observasi hingga asal k (expanding window).
    - Model dilatih ulang secara independen (honest updates).
    - Evaluasi ramalan 1 langkah ke depan (1-step ahead) di tiap asal.
    """
    total_len = len(series)
    start_origin = total_len - n_origins  # index 104

    actuals = []
    pred_dict = {
        "Naif (Random Walk)": [],
        "Seasonal Naive": [],
        "SARIMA(2,1,0)(1,0,0)[52]": [],
        "Random Forest P11": [],
        "XGBoost (Target Selisih)": [],
        "XGBoost Hibrida (Residu SARIMA)": [],
    }

    print(f"\n[Evaluasi Rolling-Origin Bersarang] Menjalankan {n_origins} asal evaluasi...")

    # Pra-hitung fitur untuk seluruh deret
    full_feat = create_p11_features(series)

    for k in range(n_origins):
        origin_idx = start_origin + k
        cur_date = series.index[origin_idx]
        cur_actual = series.iloc[origin_idx]
        actuals.append(cur_actual)

        # Seri historis sebelum titik asal
        hist_series = series.iloc[:origin_idx]
        hist_feat = full_feat.loc[full_feat.index < cur_date]
        target_feat_row = full_feat.loc[[cur_date]].drop(columns=["pm25"])

        # 1. Naif (Random walk): y_{t-1}
        pred_dict["Naif (Random Walk)"].append(hist_series.iloc[-1])

        # 2. Seasonal Naive: y_{t-52}
        pred_dict["Seasonal Naive"].append(hist_series.iloc[-SEASON])

        # 3. SARIMA: fit pada data histori hingga t-1, forecast 1 step
        sarima_k = SARIMAX(
            hist_series,
            order=(2, 1, 0),
            seasonal_order=(1, 0, 0, SEASON),
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        sarima_1step = float(sarima_k.forecast(1).iloc[0])
        pred_dict["SARIMA(2,1,0)(1,0,0)[52]"].append(sarima_1step)

        # 4. Random Forest P11
        X_k_tr = hist_feat.drop(columns=["pm25"])
        y_k_tr = hist_feat["pm25"]
        rf_k = RandomForestRegressor(n_estimators=150, max_features="sqrt", random_state=42).fit(X_k_tr, y_k_tr)
        pred_rf_k = float(rf_k.predict(target_feat_row)[0])
        pred_dict["Random Forest P11"].append(pred_rf_k)

        # 5. XGBoost (Target Selisih)
        y_k_diff_tr = y_k_tr - hist_feat["lag_1"]
        xgb_k_diff = XGBRegressor(
            n_estimators=int(best_diff_params["n_estimators"]),
            max_depth=int(best_diff_params["max_depth"]),
            learning_rate=float(best_diff_params["learning_rate"]),
            random_state=42,
            verbosity=0,
        ).fit(X_k_tr, y_k_diff_tr)
        pred_delta = float(xgb_k_diff.predict(target_feat_row)[0])
        pred_xgb_k_diff = float(full_feat.loc[cur_date, "lag_1"] + pred_delta)
        pred_dict["XGBoost (Target Selisih)"].append(pred_xgb_k_diff)

        # 6. XGBoost Hibrida (Residu SARIMA)
        resid_k_tr = hist_series.loc[hist_feat.index] - sarima_k.fittedvalues.loc[hist_feat.index]
        xgb_k_res = XGBRegressor(
            n_estimators=int(best_resid_params["n_estimators"]),
            max_depth=int(best_resid_params["max_depth"]),
            learning_rate=float(best_resid_params["learning_rate"]),
            random_state=42,
            verbosity=0,
        ).fit(X_k_tr, resid_k_tr)
        pred_e = float(xgb_k_res.predict(target_feat_row)[0])
        pred_dict["XGBoost Hibrida (Residu SARIMA)"].append(sarima_1step + pred_e)

    # Agregasi metrik rolling-origin
    actuals = np.array(actuals)
    base_train = series.iloc[:start_origin].values

    ro_rows = []
    for model_name, preds_list in pred_dict.items():
        preds_arr = np.array(preds_list)
        m = compute_metrics(actuals, preds_arr, base_train)
        ro_rows.append(
            {
                "Model": model_name,
                "Evaluasi": "Rolling-Origin Bersarang (Expanding)",
                "Jumlah Asal": n_origins,
                "RMSE": m["RMSE"],
                "MAE": m["MAE"],
                "MAPE": m["MAPE"],
                "MASE": m["MASE"],
                "MASE_lag1": m["MASE_lag1"],
            }
        )

    ro_df = pd.DataFrame(ro_rows).sort_values("RMSE").reset_index(drop=True)
    return ro_df


def test_noise_sensitivity(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    train_series: pd.Series,
    test_series: pd.Series,
    best_diff_params: dict,
    best_resid_params: dict,
    sarima_fit,
) -> pd.DataFrame:
    """Uji kepekaan terhadap derau pada label latih.

    Menambahkan derau Gaussian e ~ N(0, sigma^2) pada label latih untuk melihat ketahanan model.
    """
    noise_sigmas = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
    seeds = [42, 101, 2024]
    rows = []

    print("\n[Uji Kepekaan Derau Label Latih] Menguji 6 tingkat derau dengan multi-seed...")

    y_diff_tr_clean = y_tr - train_feat["lag_1"]
    resid_tr_clean = train_series.loc[train_feat.index] - sarima_fit.fittedvalues.loc[train_feat.index]
    pred_sarima_12 = sarima_fit.forecast(HORIZON)

    for sigma in noise_sigmas:
        rf_rmses = []
        xgb_diff_rmses = []
        xgb_resid_rmses = []
        dt_single_rmses = []

        for s in seeds:
            rng = np.random.RandomState(s)
            noise = rng.normal(0, sigma, size=len(y_tr)) if sigma > 0 else np.zeros(len(y_tr))

            y_tr_noisy = y_tr + noise
            y_diff_tr_noisy = y_diff_tr_clean + noise
            resid_tr_noisy = resid_tr_clean + noise

            # 1. Random Forest (Bagging)
            rf = RandomForestRegressor(n_estimators=150, max_features="sqrt", random_state=s).fit(X_tr, y_tr_noisy)
            rf_rmses.append(np.sqrt(mean_squared_error(y_te, rf.predict(X_te))))

            # 2. Single Decision Tree (B=1)
            from sklearn.tree import DecisionTreeRegressor

            dt = DecisionTreeRegressor(random_state=s).fit(X_tr, y_tr_noisy)
            dt_single_rmses.append(np.sqrt(mean_squared_error(y_te, dt.predict(X_te))))

            # 3. XGBoost Target Selisih
            xgb_d = XGBRegressor(
                n_estimators=int(best_diff_params["n_estimators"]),
                max_depth=int(best_diff_params["max_depth"]),
                learning_rate=float(best_diff_params["learning_rate"]),
                random_state=s,
                verbosity=0,
            ).fit(X_tr, y_diff_tr_noisy)
            pred_d = test_feat["lag_1"].values + xgb_d.predict(X_te)
            xgb_diff_rmses.append(np.sqrt(mean_squared_error(y_te, pred_d)))

            # 4. XGBoost Target Residu
            xgb_r = XGBRegressor(
                n_estimators=int(best_resid_params["n_estimators"]),
                max_depth=int(best_resid_params["max_depth"]),
                learning_rate=float(best_resid_params["learning_rate"]),
                random_state=s,
                verbosity=0,
            ).fit(X_tr, resid_tr_noisy)
            pred_r = pred_sarima_12.values + xgb_r.predict(X_te)
            xgb_resid_rmses.append(np.sqrt(mean_squared_error(y_te, pred_r)))

        rows.append(
            {
                "Noise_Sigma": sigma,
                "Noise_Ratio_Std": sigma / y_tr.std(),
                "RF_RMSE_Mean": np.mean(rf_rmses),
                "RF_RMSE_Std": np.std(rf_rmses),
                "XGB_Diff_RMSE_Mean": np.mean(xgb_diff_rmses),
                "XGB_Diff_RMSE_Std": np.std(xgb_diff_rmses),
                "XGB_Resid_RMSE_Mean": np.mean(xgb_resid_rmses),
                "XGB_Resid_RMSE_Std": np.std(xgb_resid_rmses),
                "DT_Single_RMSE_Mean": np.mean(dt_single_rmses),
            }
        )

    noise_df = pd.DataFrame(rows)
    return noise_df


def test_hyperparameter_sensitivity(
    X_tr: pd.DataFrame,
    y_target: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    test_feat: pd.DataFrame,
) -> pd.DataFrame:
    """Uji kepekaan model boosting terhadap variasi learning rate dan tree depth."""
    lrs = [0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3]
    depths = [1, 2, 3, 4, 6, 8]
    rows = []

    for depth in depths:
        for lr in lrs:
            model = XGBRegressor(n_estimators=100, max_depth=depth, learning_rate=lr, random_state=42, verbosity=0)
            model.fit(X_tr, y_target)
            pred_delta = model.predict(X_te)
            pred_level = test_feat["lag_1"].values + pred_delta
            rmse = np.sqrt(mean_squared_error(y_te, pred_level))
            mae = mean_absolute_error(y_te, pred_level)
            rows.append({"max_depth": depth, "learning_rate": lr, "Test_RMSE": rmse, "Test_MAE": mae})

    return pd.DataFrame(rows)


def plot_all_results(
    test_series: pd.Series,
    preds_untouched: dict,
    grid_diff_df: pd.DataFrame,
    grid_resid_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    hp_df: pd.DataFrame,
    xgb_diff_model,
    xgb_resid_model,
    rf_model,
    feature_names: list[str],
):
    """Buat seluruh grafik visualisasi pendukung laporan."""
    # FIG 1: Visualisasi Ramalan 12 Minggu Data Uji
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(test_series.index, test_series.values, color=COLORS["black"], marker="o", lw=2.4, label="Aktual Uji (12 Minggu)")
    ax.plot(test_series.index, preds_untouched["Naif (Random Walk)"], color=COLORS["gray"], linestyle=":", lw=1.6, label="Naif Random Walk")
    ax.plot(test_series.index, preds_untouched["SARIMA(2,1,0)(1,0,0)[52]"], color=COLORS["blue"], linestyle="--", lw=1.8, label="SARIMA(2,1,0)(1,0,0)[52]")
    ax.plot(test_series.index, preds_untouched["Random Forest P11"], color=COLORS["green"], linestyle="-.", lw=1.8, label="Random Forest P11")
    ax.plot(test_series.index, preds_untouched["XGBoost (Target Selisih)"], color=COLORS["orange"], marker="^", ms=4, lw=1.9, label="XGBoost (Target Selisih)")
    ax.plot(test_series.index, preds_untouched["XGBoost Hibrida (Residu SARIMA)"], color=COLORS["purple"], marker="s", ms=4, lw=1.9, label="XGBoost Hibrida (Residu SARIMA)")

    ax.set_title("Perbandingan Peramalan Model pada 12 Minggu Periode Uji PM2.5 Surakarta", fontweight="bold")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_xlabel("Tanggal Pengamatan Mingguan")
    ax.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_forecast_comparison_boosting.png")
    plt.close(fig)

    # FIG 2: Kurva Kepekaan Derau (Noise Degradation)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(noise_df["Noise_Sigma"], noise_df["RF_RMSE_Mean"], marker="o", color=COLORS["green"], lw=2.0, label="Random Forest (Bagging)")
    ax.plot(noise_df["Noise_Sigma"], noise_df["XGB_Diff_RMSE_Mean"], marker="s", color=COLORS["orange"], lw=2.0, label="XGBoost (Target Selisih)")
    ax.plot(noise_df["Noise_Sigma"], noise_df["XGB_Resid_RMSE_Mean"], marker="^", color=COLORS["purple"], lw=2.0, label="XGBoost Hibrida (Residu)")
    ax.plot(noise_df["Noise_Sigma"], noise_df["DT_Single_RMSE_Mean"], marker="x", color=COLORS["red"], linestyle=":", lw=1.5, label="Decision Tree Tunggal (B=1)")

    ax.set_title("Uji Kepekaan Model terhadap Penambahan Derau Label Latih", fontweight="bold")
    ax.set_xlabel("Standar Deviasi Derau Tambahan σ (µg/m³)")
    ax.set_ylabel("RMSE pada Data Uji (µg/m³)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_noise_sensitivity.png")
    plt.close(fig)

    # FIG 3: Heatmap Kepekaan Hiperparameter (Depth vs LR)
    pivot_hp = hp_df.pivot(index="max_depth", columns="learning_rate", values="Test_RMSE")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    im = ax.imshow(pivot_hp.values, cmap="YlOrRd", aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Test RMSE (µg/m³)")

    ax.set_xticks(range(len(pivot_hp.columns)))
    ax.set_xticklabels([f"{c:.3f}" for c in pivot_hp.columns])
    ax.set_yticks(range(len(pivot_hp.index)))
    ax.set_yticklabels(pivot_hp.index)
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Max Depth (Kedalaman Pohon)")
    ax.set_title("Kepekaan Hiperparameter: Test RMSE terhadap Depth dan Learning Rate", fontweight="bold")

    # Annotate numbers
    for i in range(len(pivot_hp.index)):
        for j in range(len(pivot_hp.columns)):
            val = pivot_hp.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="black" if val < 6.0 else "white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig13_hyperparameter_sensitivity_heatmap.png")
    plt.close(fig)

    # FIG 4: Feature Importance Comparison
    rf_imp = rf_model.feature_importances_
    xgb_d_imp = xgb_diff_model.feature_importances_
    xgb_r_imp = xgb_resid_model.feature_importances_

    imp_df = pd.DataFrame(
        {
            "Fitur": feature_names,
            "Random Forest": rf_imp,
            "XGBoost Selisih": xgb_d_imp,
            "XGBoost Residu": xgb_r_imp,
        }
    ).set_index("Fitur")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    imp_df.plot(kind="barh", ax=ax, colormap="viridis", alpha=0.85, width=0.75)
    ax.set_title("Perbandingan Tingkat Kepentingan Fitur Antar-Model", fontweight="bold")
    ax.set_xlabel("Relative Importance (MDI / Gain)")
    ax.set_ylabel("Fitur P11")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig14_feature_importance_comparison.png")
    plt.close(fig)


def main():
    print("=" * 70)
    print("EKSPERIMEN BOOSTING, PENYETELAN JUJUR, DAN PERBANDINGAN MODEL")
    print("=" * 70)

    # 1. Muat data
    df, series, train_series, test_series = load_dataset()
    print(f"Total deret: {len(series)} minggu ({series.index.min().date()} s.d. {series.index.max().date()})")
    print(f"Data latih: {len(train_series)} minggu | Data uji: {len(test_series)} minggu")

    # 2. Fitur P11
    feat = create_p11_features(series)
    train_feat = feat.loc[feat.index < test_series.index[0]]
    test_feat = feat.loc[feat.index >= test_series.index[0]]

    X_tr = train_feat.drop(columns=["pm25"])
    y_tr = train_feat["pm25"]
    X_te = test_feat.drop(columns=["pm25"])
    y_te = test_feat["pm25"]

    print(f"Matriks fitur latih: {X_tr.shape} | Matriks fitur uji: {X_te.shape}")

    # 3. Model statistik SARIMA acuan
    print("\nFitting SARIMA(2,1,0)(1,0,0)[52] pada data latih...")
    sarima_fit = fit_sarima_model(train_series)

    # Hitung target
    y_diff_tr = y_tr - train_feat["lag_1"]
    resid_tr = train_series.loc[train_feat.index] - sarima_fit.fittedvalues.loc[train_feat.index]

    # 4. Penyetelan jujur berurutan
    grid_diff_df, best_diff_params = honest_sequential_tuning(
        X_tr, y_diff_tr, target_type="selisih", y_level_tr=y_tr, lag1_tr=train_feat["lag_1"]
    )
    grid_resid_df, best_resid_params = honest_sequential_tuning(
        X_tr, resid_tr, target_type="residu", y_level_tr=y_tr, sarima_fitted_tr=sarima_fit.fittedvalues.loc[train_feat.index]
    )

    grid_diff_df.to_csv(TAB_DIR / "grid_search_boosting_diff.csv", index=False)
    grid_resid_df.to_csv(TAB_DIR / "grid_search_boosting_resid.csv", index=False)

    # 5. Evaluasi Blok Uji Tidak Disentuh (Untouched Test Block)
    untouched_df, preds_untouched, xgb_diff_model, xgb_resid_model, rf_model = evaluate_models_untouched(
        train_series, test_series, X_tr, y_tr, X_te, y_te, train_feat, test_feat, best_diff_params, best_resid_params, sarima_fit
    )
    untouched_df.to_csv(TAB_DIR / "evaluasi_blok_uji_tidak_disentuh.csv", index=False)

    # 6. Evaluasi Rolling-Origin Bersarang (Minimal 12 asal)
    ro_df = evaluate_nested_rolling_origin(series, best_diff_params, best_resid_params, n_origins=12)
    ro_df.to_csv(TAB_DIR / "evaluasi_rolling_origin_12_asal.csv", index=False)

    # 7. Uji Kepekaan Derau
    noise_df = test_noise_sensitivity(
        X_tr, y_tr, X_te, y_te, train_feat, test_feat, train_series, test_series, best_diff_params, best_resid_params, sarima_fit
    )
    noise_df.to_csv(TAB_DIR / "uji_kepekaan_derau.csv", index=False)

    # 8. Uji Kepekaan Hiperparameter
    hp_df = test_hyperparameter_sensitivity(X_tr, y_diff_tr, X_te, y_te, test_feat)
    hp_df.to_csv(TAB_DIR / "uji_kepekaan_hiperparameter.csv", index=False)

    # 9. Visualisasi
    plot_all_results(
        test_series,
        preds_untouched,
        grid_diff_df,
        grid_resid_df,
        noise_df,
        hp_df,
        xgb_diff_model,
        xgb_resid_model,
        rf_model,
        list(X_tr.columns),
    )

    # 10. Gabungkan Tabel Perbandingan Komprehensif
    print("\n" + "=" * 70)
    print("TABEL PERBANDINGAN MODEL LENGKAP (BLOK UJI TIDAK DISENTUH)")
    print("=" * 70)
    print(untouched_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("TABEL PERBANDINGAN MODEL (ROLLING-ORIGIN 12 ASAL)")
    print("=" * 70)
    print(ro_df.to_string(index=False))

    print("\nSemua hasil tabel dan grafik berhasil disimpan ke outputs/")


if __name__ == "__main__":
    main()
