# ============================================================
# GROUP 7: Forecasting malaria case trends (WHO GHO data)
# Models: ARIMA (baseline), Random Forest, XGBoost
# Metrics: MAE, RMSE (+ % error), actual vs predicted plots
#
# HOW TO RUN (Google Colab):
#   1. Upload malaria_cleaned_lags.csv using the folder icon on the left.
#   2. Paste this whole script into one cell (or split at the "STEP" lines).
#   3. Run it. Results are printed and saved as files in the Colab folder.
# ============================================================

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
np.random.seed(42)

# ---------- SETTINGS (change here if your group decides) ----------
CSV_FILE = "malaria_cleaned_lags.csv"
EXCLUDE = []                 # e.g. ["South Sudan"] if the group decides to drop it
ARIMA_ORDER = (1, 1, 0)      # small order because each country has few points
USE_LOG = True               # Random Forest / XGBoost learn on log scale so that tiny
                             # and huge countries are treated fairly (set False for raw counts)
PLOT_COUNTRIES = ["Ghana", "Nigeria", "Togo", "Burkina Faso"]
# ------------------------------------------------------------------

# ---------- STEP 1: Load data ----------
df = pd.read_csv(CSV_FILE)
df = df[~df["Country"].isin(EXCLUDE)].copy()
print("Countries:", df["Country"].nunique(), "| Rows:", len(df))
print(df["Set"].value_counts().to_string(), "\n")

train = df[df["Set"] == "train"].sort_values(["Year", "Country"]).copy()
test = df[df["Set"] == "test"].sort_values(["Country", "Year"]).copy()
FEATURES = ["Lag1", "Lag2"]

if USE_LOG:
    X_train, y_train = np.log1p(train[FEATURES]), np.log1p(train["Cases"])
    X_test = np.log1p(test[FEATURES])
else:
    X_train, y_train = train[FEATURES], train["Cases"]
    X_test = test[FEATURES]
# Test rows already hold the ACTUAL previous years in Lag1/Lag2, so every
# model below makes a fair one-year-ahead forecast.
# (Log scale: the counts range from about 10 to 30 million, so without it the
#  tree models are dominated by the biggest countries.)

# ---------- STEP 2: Naive reference (last year's value) ----------
# Not required by the brief, but it shows whether the models add anything.
pred_naive = test["Lag1"].values

# ---------- STEP 3: ARIMA (baseline), one-year-ahead per country ----------
arima_pred, fallbacks = [], 0
for country, g in df.groupby("Country"):
    g = g.sort_values("Year")
    for _, row in g[g["Set"] == "test"].iterrows():
        history = g[g["Year"] < row["Year"]]["Cases"].astype(float).values
        try:
            fit = ARIMA(history, order=ARIMA_ORDER).fit()
            p = float(fit.forecast(1)[0])
            if not np.isfinite(p) or p < 0:
                raise ValueError("bad forecast")
        except Exception:
            p = float(history[-1])      # fall back to last value
            fallbacks += 1
        arima_pred.append((country, int(row["Year"]), p))
arima_df = pd.DataFrame(arima_pred, columns=["Country", "Year", "ARIMA"])
print("ARIMA fallbacks to last value:", fallbacks, "of", len(arima_df))

# ---------- STEP 4: Random Forest (pooled, light tuning) ----------
tscv = TimeSeriesSplit(n_splits=3)   # train rows are sorted by Year
rf_grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    {"n_estimators": [200, 400], "max_depth": [3, 5, None], "min_samples_leaf": [1, 3]},
    cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
rf_grid.fit(X_train, y_train)
print("Best Random Forest settings:", rf_grid.best_params_)
pred_rf = rf_grid.best_estimator_.predict(X_test)
if USE_LOG:
    pred_rf = np.expm1(pred_rf)

# ---------- STEP 5: XGBoost (pooled, light tuning) ----------
xgb_grid = GridSearchCV(
    XGBRegressor(random_state=42, objective="reg:squarederror"),
    {"n_estimators": [100, 300], "max_depth": [2, 3, 4], "learning_rate": [0.05, 0.1]},
    cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
xgb_grid.fit(X_train, y_train)
print("Best XGBoost settings:", xgb_grid.best_params_)
pred_xgb = xgb_grid.best_estimator_.predict(X_test)
if USE_LOG:
    pred_xgb = np.expm1(pred_xgb)

# ---------- STEP 6: Combine predictions ----------
res = test[["Country", "Year", "Cases"]].reset_index(drop=True)
res["Naive"] = pred_naive
res["RandomForest"] = pred_rf
res["XGBoost"] = pred_xgb
res = res.merge(arima_df, on=["Country", "Year"], how="left")
res.to_csv("predictions_test_set.csv", index=False)

# ---------- STEP 7: Scores ----------
def scores(actual, pred):
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mape = np.mean(np.abs(actual - pred) / actual) * 100   # % error (all actuals > 0)
    return mae, rmse, mape

models = ["ARIMA", "RandomForest", "XGBoost", "Naive"]
rows = []
for m in models:
    mae, rmse, mape = scores(res["Cases"].values, res[m].values)
    rows.append([m, round(mae), round(rmse), round(mape, 1)])
table = pd.DataFrame(rows, columns=["Model", "MAE (cases)", "RMSE (cases)", "MAPE (%)"])
print("\n===== RESULTS: all test rows =====")
print(table.to_string(index=False))
table.to_csv("results_table.csv", index=False)

# Large countries only (average cases above 1 million) so tiny countries don't distort %
big = df.groupby("Country")["Cases"].mean()
big = big[big > 1_000_000].index
res_big = res[res["Country"].isin(big)]
rows = []
for m in models:
    mae, rmse, mape = scores(res_big["Cases"].values, res_big[m].values)
    rows.append([m, round(mae), round(rmse), round(mape, 1)])
table_big = pd.DataFrame(rows, columns=["Model", "MAE (cases)", "RMSE (cases)", "MAPE (%)"])
print("\n===== RESULTS: countries averaging > 1 million cases (%d countries) =====" % len(big))
print(table_big.to_string(index=False))
table_big.to_csv("results_table_large_countries.csv", index=False)

# Ghana only
gh = res[res["Country"] == "Ghana"]
if len(gh):
    rows = []
    for m in models:
        mae, rmse, mape = scores(gh["Cases"].values, gh[m].values)
        rows.append([m, round(mae), round(rmse), round(mape, 1)])
    print("\n===== RESULTS: Ghana only =====")
    print(pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "MAPE (%)"]).to_string(index=False))

# ---------- STEP 8: Plots ----------
colors = {"Actual": "black", "ARIMA": "#1f77b4", "RandomForest": "#2ca02c", "XGBoost": "#d62728"}
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, country in zip(axes.ravel(), PLOT_COUNTRIES):
    if country not in set(df["Country"]):
        ax.set_visible(False)
        continue
    hist = df[df["Country"] == country].sort_values("Year")
    ax.plot(hist["Year"], hist["Cases"] / 1e6, "o-", color="black", label="Actual")
    r = res[res["Country"] == country].sort_values("Year")
    for m in ["ARIMA", "RandomForest", "XGBoost"]:
        ax.plot(r["Year"], r[m] / 1e6, "s--", color=colors[m], label=m)
    ax.axvspan(2021.5, 2024.5, color="orange", alpha=0.12)
    ax.set_title(country)
    ax.set_ylabel("Cases (millions)")
    ax.set_xticks(range(2015, 2025, 2))
    ax.grid(alpha=0.3)
axes.ravel()[0].legend(fontsize=8)
plt.suptitle("Actual vs predicted confirmed malaria cases (shaded = test period)")
plt.tight_layout()
plt.savefig("plot_actual_vs_predicted.png", dpi=160)
plt.show()

plt.figure(figsize=(6, 4))
plt.bar(table["Model"], table["MAE (cases)"] / 1e3, color=["#1f77b4", "#2ca02c", "#d62728", "gray"])
plt.ylabel("MAE (thousand cases)")
plt.title("Average error by model (lower is better)")
plt.tight_layout()
plt.savefig("plot_mae_by_model.png", dpi=160)
plt.show()

print("\nSaved: predictions_test_set.csv, results_table.csv, "
      "results_table_large_countries.csv, plot_actual_vs_predicted.png, plot_mae_by_model.png")
