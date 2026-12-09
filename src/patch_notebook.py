"""Patch path resolution in notebooks across all locations."""

import json
from pathlib import Path


def patch_nb(path_str):
    p = Path(path_str)
    if not p.exists():
        print(f"Skipping non-existent: {p}")
        return
    with open(p, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if "DATA_PATH = Path(" in src:
                cell["source"] = [
                    "import warnings\n",
                    "from pathlib import Path\n",
                    "warnings.filterwarnings('ignore')\n",
                    "\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "from sklearn.model_selection import TimeSeriesSplit\n",
                    "from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor\n",
                    "from sklearn.metrics import mean_squared_error, mean_absolute_error\n",
                    "from xgboost import XGBRegressor\n",
                    "from statsmodels.tsa.statespace.sarimax import SARIMAX\n",
                    "\n",
                    "# Pengaturan visualisasi\n",
                    "plt.style.use('seaborn-v0_8-whitegrid')\n",
                    "plt.rcParams.update({\n",
                    "    'figure.dpi': 120,\n",
                    "    'savefig.dpi': 300,\n",
                    "    'font.size': 10,\n",
                    "    'axes.titlesize': 11,\n",
                    "    'axes.labelsize': 10,\n",
                    "    'axes.grid': True,\n",
                    "    'grid.alpha': 0.35\n",
                    "})\n",
                    "\n",
                    "# Path data fleksibel\n",
                    "candidates = [\n",
                    "    Path('data/pm25_surakarta_weekly_model.csv'),\n",
                    "    Path('../data/processed/pm25_surakarta_weekly_model.csv'),\n",
                    "    Path('pm25_surakarta_weekly_model.csv')\n",
                    "]\n",
                    "DATA_PATH = next((c for c in candidates if c.exists()), candidates[0])\n",
                    "df = pd.read_csv(DATA_PATH, parse_dates=['week_start'])\n",
                    "series = df.set_index('week_start')['pm25'].asfreq('7D')\n",
                    "\n",
                    "HORIZON = 12\n",
                    "SEASON = 52\n",
                    "train_series = series.iloc[:-HORIZON]\n",
                    "test_series = series.iloc[-HORIZON:]\n",
                    "\n",
                    "print('Data Path :', DATA_PATH)\n",
                    "print(f'Total Data: {len(series)} minggu')\n",
                    "print(f'Data Latih: {len(train_series)} minggu | Data Uji (Held-Out): {len(test_series)} minggu')\n",
                ]
            if "grid_diff = pd.read_csv(" in src:
                cell["source"] = [
                    "candidates_t = [Path('tables'), Path('../outputs/tables'), Path('outputs/tables')]\n",
                    "TAB_DIR = next((p for p in candidates_t if p.exists()), Path('tables'))\n",
                    "grid_diff = pd.read_csv(TAB_DIR / 'grid_search_boosting_diff.csv')\n",
                    "grid_resid = pd.read_csv(TAB_DIR / 'grid_search_boosting_resid.csv')\n",
                    "\n",
                    "print('Top 5 Kombinasi Terbaik - Target Selisih (Total 80 Kombinasi):')\n",
                    "display(grid_diff.head(5))\n",
                    "\n",
                    "print('Top 5 Kombinasi Terbaik - Target Residu SARIMA (Total 80 Kombinasi):')\n",
                    "display(grid_resid.head(5))\n",
                ]
            if "untouched_results = pd.read_csv(" in src:
                cell["source"] = [
                    "candidates_t = [Path('tables'), Path('../outputs/tables'), Path('outputs/tables')]\n",
                    "TAB_DIR = next((p for p in candidates_t if p.exists()), Path('tables'))\n",
                    "untouched_results = pd.read_csv(TAB_DIR / 'evaluasi_blok_uji_tidak_disentuh.csv')\n",
                    "display(untouched_results.round(3))\n",
                ]
            if "ro_results = pd.read_csv(" in src:
                cell["source"] = [
                    "candidates_t = [Path('tables'), Path('../outputs/tables'), Path('outputs/tables')]\n",
                    "TAB_DIR = next((p for p in candidates_t if p.exists()), Path('tables'))\n",
                    "ro_results = pd.read_csv(TAB_DIR / 'evaluasi_rolling_origin_12_asal.csv')\n",
                    "display(ro_results.round(3))\n",
                ]
            if "Image('../outputs/figures/" in src or "fig11_forecast_comparison_boosting.png" in src:
                cell["source"] = [
                    "from IPython.display import Image, display\n",
                    "candidates_f = [Path('figures'), Path('../outputs/figures'), Path('outputs/figures')]\n",
                    "FIG_DIR = next((p for p in candidates_f if p.exists()), Path('figures'))\n",
                    "\n",
                    "print('A. Grafik Perbandingan Peramalan 12 Minggu Data Uji:')\n",
                    "display(Image(str(FIG_DIR / 'fig11_forecast_comparison_boosting.png')))\n",
                    "\n",
                    "print('B. Grafik Uji Kepekaan terhadap Derau Label Latih:')\n",
                    "display(Image(str(FIG_DIR / 'fig12_noise_sensitivity.png')))\n",
                    "\n",
                    "print('C. Heatmap Kepekaan Hiperparameter (Depth vs Learning Rate):')\n",
                    "display(Image(str(FIG_DIR / 'fig13_hyperparameter_sensitivity_heatmap.png')))\n",
                    "\n",
                    "print('D. Perbandingan Feature Importance Antar-Model:')\n",
                    "display(Image(str(FIG_DIR / 'fig14_feature_importance_comparison.png')))\n",
                ]

    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Patched: {p}")


targets = [
    r"D:\SEMESTER5\Time Series\Progres_Proyek_Boosting\02_boosting_dan_perbandingan_model.ipynb",
    r"D:\SEMESTER5\Time Series\02_boosting_dan_perbandingan_model.ipynb",
    r"D:\SEMESTER5\adt-project\notebooks\02_boosting_dan_perbandingan_model.ipynb",
    r"C:\Users\Asus Vivobook\.gemini\antigravity\scratch\adt-project\notebooks\02_boosting_dan_perbandingan_model.ipynb",
]

for t in targets:
    patch_nb(t)
