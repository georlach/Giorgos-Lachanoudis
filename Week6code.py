#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 26 21:07:51 2025

@author: giorgoslachanoudes
"""

"""
Task 1 
"""
import yfinance as yf
import pandas as pd
import numpy as np
import datetime, os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import ttest_rel

# === 1️⃣ Ρυθμίσεις ===
tickers = ['AAPL','MSFT','GOOGL','AMZN','META','TSLA','NVDA','JPM','V','XOM']
start_date = '2015-01-01'
end_date   = datetime.date.today().strftime('%Y-%m-%d')
out_dir = os.path.expanduser("~/Desktop/week6")
os.makedirs(out_dir, exist_ok=True)

# === 2️⃣ Κατέβασμα δεδομένων ===
print("📥 Downloading data...")
prices = yf.download(tickers, start=start_date, end=end_date)['Close']
returns = prices.pct_change().dropna()
prices.to_csv(f"{out_dir}/prices.csv")
returns.to_csv(f"{out_dir}/returns.csv")

# === 3️⃣ Δημιουργία features ===
print("⚙️ Creating features...")
vol = returns.rolling(20, min_periods=10).std()
risk = returns / (vol + 1e-6)
mom7 = returns.rolling(7, min_periods=3).mean()
mom30 = returns.rolling(30, min_periods=10).mean()
X_all = pd.concat([returns, vol, risk, mom7, mom30], axis=1)
X_all.columns = (
    [f"{c}_ret" for c in returns] + [f"{c}_vol" for c in returns] +
    [f"{c}_risk" for c in returns] + [f"{c}_mom7" for c in returns] +
    [f"{c}_mom30" for c in returns]
)
X_all = X_all.shift(1).dropna()
X_all.to_csv(f"{out_dir}/features.csv")
print(f"✅ Features saved ({X_all.shape[0]} rows, {X_all.shape[1]} cols)")

# === 4️⃣ Ορισμός μοντέλων ===
models = {
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                            subsample=0.8, colsample_bytree=0.8,
                            random_state=42, eval_metric='rmse', n_jobs=-1, verbosity=0)
}

# === 5️⃣ Συνάρτηση για κάθε asset ===
def process_asset(asset):
    print(f"🔹 Processing {asset}...")
    y = returns[asset].loc[X_all.index]
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_all), index=X_all.index, columns=X_all.columns)

    tscv = TimeSeriesSplit(n_splits=5)
    results = {}
    preds = pd.DataFrame(index=y.index)

    for name, model in models.items():
        train_r2, test_r2, mse, mae = [], [], [], []
        y_pred_all = np.zeros_like(y)

        for tr, te in tscv.split(X_scaled):
            X_tr, X_te = X_scaled.iloc[tr], X_scaled.iloc[te]
            y_tr, y_te = y.iloc[tr], y.iloc[te]

            model.fit(X_tr, y_tr)
            y_tr_pred = model.predict(X_tr)
            y_te_pred = model.predict(X_te)
            y_pred_all[te] = y_te_pred

            train_r2.append(r2_score(y_tr, y_tr_pred))
            test_r2.append(r2_score(y_te, y_te_pred))
            mse.append(mean_squared_error(y_te, y_te_pred))
            mae.append(mean_absolute_error(y_te, y_te_pred))

        results[name] = {
            "Train R²": np.mean(train_r2),
            "Test R²": np.mean(test_r2),
            "MSE": np.mean(mse),
            "MAE": np.mean(mae)
        }
        preds[name] = y_pred_all

    preds["Actual"] = y.values
    preds["Asset"] = asset
    preds["Date"] = preds.index
    return asset, pd.DataFrame(results).T, preds


# === 6️⃣ Εκτέλεση για όλα τα assets ===
all_metrics = {}
all_preds = []

for asset in tickers:
    asset_name, metrics, preds = process_asset(asset)
    all_metrics[asset_name] = metrics
    all_preds.append(preds)

final_results = pd.concat(all_metrics, names=["Asset", "Model"])
predictions_all = pd.concat(all_preds, ignore_index=True)

# === 7️⃣ Global paired t-tests ===
print("\n📊 Performing GLOBAL paired t-tests (all assets)...")
p_rf_gb  = round(ttest_rel(predictions_all["Random Forest"], predictions_all["Gradient Boosting"]).pvalue, 6)
p_rf_xgb = round(ttest_rel(predictions_all["Random Forest"], predictions_all["XGBoost"]).pvalue, 6)
p_gb_xgb = round(ttest_rel(predictions_all["Gradient Boosting"], predictions_all["XGBoost"]).pvalue, 6)
print(f"  RF vs GB :  {p_rf_gb}\n  RF vs XGB: {p_rf_xgb}\n  GB vs XGB: {p_gb_xgb}")

# === 7️⃣ Global paired t-tests ===
print("\n📊 Performing GLOBAL paired t-tests (all assets)...")
p_rf_gb  = round(ttest_rel(predictions_all["Random Forest"], predictions_all["Gradient Boosting"]).pvalue, 6)
p_rf_xgb = round(ttest_rel(predictions_all["Random Forest"], predictions_all["XGBoost"]).pvalue, 6)
p_gb_xgb = round(ttest_rel(predictions_all["Gradient Boosting"], predictions_all["XGBoost"]).pvalue, 6)

# Όμορφη εκτύπωση των t-tests
print("\n📊 Paired t-tests (p-values)")
print("─" * 56)
print(f"{'Model Comparison'.ljust(35)} {'p-value':>10}")
print("─" * 56)
print(f"{'Random Forest vs Gradient Boosting'.ljust(35)} {p_rf_gb:>10.6f}")
print(f"{'Random Forest vs XGBoost'.ljust(35)} {p_rf_xgb:>10.6f}")
print(f"{'Gradient Boosting vs XGBoost'.ljust(35)} {p_gb_xgb:>10.6f}")
print("─" * 56)

# === 8️⃣ Αποθήκευση αποτελεσμάτων ===
res_path = f"{out_dir}/task1_final_results.csv"
pred_path = f"{out_dir}/task1_predictions.csv"
final_results.to_csv(res_path, float_format="%.6f")
predictions_all.to_csv(pred_path, index=False, float_format="%.6f")

# Αποθήκευση και των p-values σε ξεχωριστό πίνακα (π.χ. για report)
pvals_df = pd.DataFrame({
    "Comparison": [
        "Random Forest vs Gradient Boosting",
        "Random Forest vs XGBoost",
        "Gradient Boosting vs XGBoost"
    ],
    "p-value": [p_rf_gb, p_rf_xgb, p_gb_xgb]
})
pvals_path = f"{out_dir}/task1_pvalues.csv"
pvals_df.to_csv(pvals_path, index=False)
print(f"\n✅ Results saved → {res_path}")
print(f"✅ Predictions saved → {pred_path}")
print(f"✅ P-values saved → {pvals_path}")

# === 9️⃣ Summary table ===
summary = final_results.groupby("Model")[["Train R²", "Test R²", "MSE"]].mean()
summary["p_RF_vs_GB"], summary["p_RF_vs_XGB"], summary["p_GB_vs_XGB"] = p_rf_gb, p_rf_xgb, p_gb_xgb

print("\n=== FINAL TASK 1 SUMMARY (Multi-stock, Spyder-safe) ===")
print("Model".ljust(20), "TrainR²".rjust(9), "TestR²".rjust(9), "MSE".rjust(10),
      "p_RFvsGB".rjust(12), "p_RFvsXGB".rjust(12), "p_GBvsXGB".rjust(12))
print("-"*85)
for m, row in summary.iterrows():
    print(f"{m.ljust(20)} {row['Train R²']:.4f}   {row['Test R²']:.4f}   {row['MSE']:.6f}   "
          f"{row['p_RF_vs_GB']:.6f}   {row['p_RF_vs_XGB']:.6f}   {row['p_GB_vs_XGB']:.6f}")

# === 8️⃣ Αποθήκευση αποτελεσμάτων ===
res_path = f"{out_dir}/task1_final_results.csv"
pred_path = f"{out_dir}/task1_predictions.csv"
final_results.to_csv(res_path, float_format="%.6f")
predictions_all.to_csv(pred_path, index=False, float_format="%.6f")

print(f"\n✅ Results saved → {res_path}")
print(f"✅ Predictions saved → {pred_path}")

# === 9️⃣ Summary table ===
summary = final_results.groupby("Model")[["Train R²", "Test R²", "MSE", "MAE"]].mean()

print("\n=== FINAL TASK 1 SUMMARY (Multi-stock, Spyder-safe) ===")
print("Model".ljust(20),
      "TrainR²".rjust(9),
      "TestR²".rjust(9),
      "MSE".rjust(10),
      "MAE".rjust(10))
print("-" * 65)
for m, row in summary.iterrows():
    print(f"{m.ljust(20)} {row['Train R²']:.4f}   {row['Test R²']:.4f}   "
          f"{row['MSE']:.6f}   {row['MAE']:.6f}")
print("-" * 65)


# Residual Comparison & Visualization


import matplotlib.pyplot as plt
import seaborn as sns

# === 1️⃣ Load predictions ===
out_dir = os.path.expanduser("~/Desktop/week6")
pred_path = f"{out_dir}/task1_predictions.csv"
preds = pd.read_csv(pred_path)

# === 2️⃣ Compute residuals (prediction error = predicted - actual) ===
preds["rf_resid"]  = preds["Random Forest"]     - preds["Actual"]
preds["gb_resid"]  = preds["Gradient Boosting"] - preds["Actual"]
preds["xgb_resid"] = preds["XGBoost"]           - preds["Actual"]

# === 3️⃣ Visual 1: Residual Distributions ===
plt.figure(figsize=(8,5))
sns.kdeplot(data=preds, x="rf_resid",  label="Random Forest", fill=True, alpha=0.4)
sns.kdeplot(data=preds, x="gb_resid",  label="Gradient Boosting", fill=True, alpha=0.4)
sns.kdeplot(data=preds, x="xgb_resid", label="XGBoost", fill=True, alpha=0.4)
plt.title("Residual Distributions Across Models")
plt.xlabel("Prediction Error")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()

# === 4️⃣ Visual 2: Residual Scatter – RF vs XGB ===
plt.figure(figsize=(5,5))
plt.scatter(preds["rf_resid"], preds["xgb_resid"], alpha=0.3, s=10, color="purple")
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.axvline(0, color="gray", linestyle="--", linewidth=1)
plt.xlabel("RF Residuals")
plt.ylabel("XGB Residuals")
plt.title("Residual Relationship: Random Forest vs XGBoost")
plt.tight_layout()
plt.show()

# === 5️⃣ Visual 3: Boxplot Comparison ===
resid_df = preds[["rf_resid","gb_resid","xgb_resid"]].melt(var_name="Model", value_name="Residual")
plt.figure(figsize=(6,5))
sns.boxplot(x="Model", y="Residual", hue="Model", data=resid_df, palette="Set2", legend=False)
plt.title("Residual Dispersion by Model")
plt.tight_layout()
plt.show()

# === 6️⃣ Print basic stats ===
print("\n=== Residual Summary (Mean ± Std) ===")
for col in ["rf_resid","gb_resid","xgb_resid"]:
    mean = preds[col].mean()
    std = preds[col].std()
    print(f"{col:<10s}  mean={mean: .6f}   std={std: .6f}")

"""
Task 3 – Feature Importance & SHAP Analysis

"""

import shap
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# === 1️⃣ Load data ===
out_dir = os.path.expanduser("~/Desktop/week6")
features = pd.read_csv(f"{out_dir}/features.csv", index_col=0, parse_dates=True)
returns = pd.read_csv(f"{out_dir}/returns.csv", index_col=0, parse_dates=True)

# === 2️⃣ Define target: portfolio average return ===
y = returns.mean(axis=1).loc[features.index]
X = features.copy()

# === 3️⃣ Split & scale ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), index=X_train.index, columns=X_train.columns)
X_test_scaled  = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X_test.columns)

# === 4️⃣ Train best model (XGBoost) ===
model = XGBRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=3,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, eval_metric='rmse', n_jobs=-1, verbosity=0
)
model.fit(X_train_scaled, y_train)

# === 5️⃣ Built-in feature importance ===
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
top10_builtin = importances.head(10)

plt.figure(figsize=(8,5))
top10_builtin[::-1].plot(kind='barh', color='steelblue')
plt.title("Built-in Feature Importance (Portfolio-level)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

# === 6️⃣ SHAP values ===
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

# === 7️⃣ SHAP summary plot ===
shap.summary_plot(shap_values, X_test_scaled, plot_size=(8,5), show=True)

# === 8️⃣ SHAP-based importance ===
shap_importance = pd.DataFrame({
    "Feature": X.columns,
    "Mean(|SHAP|)": np.abs(shap_values).mean(axis=0)
}).sort_values("Mean(|SHAP|)", ascending=False)
top10_shap = shap_importance.head(10)

plt.figure(figsize=(8,5))
plt.barh(top10_shap["Feature"][::-1], top10_shap["Mean(|SHAP|)"][::-1], color='darkorange')
plt.title("SHAP Feature Importance (Portfolio-level)")
plt.xlabel("Mean(|SHAP value|)")
plt.tight_layout()
plt.show()

# === 9️⃣ Compare built-in vs SHAP ===
comparison = pd.DataFrame({
    "Built-in": importances,
    "SHAP": shap_importance.set_index("Feature")["Mean(|SHAP|)"]
}).dropna()

plt.figure(figsize=(7,5))
plt.scatter(comparison["Built-in"], comparison["SHAP"], color="purple")
plt.xlabel("Built-in Importance")
plt.ylabel("SHAP Importance")
plt.title("Built-in vs SHAP Importance (Portfolio-level)")
plt.tight_layout()
plt.show()

# === 🔟 Save results ===
comparison.to_csv(f"{out_dir}/task3_global_feature_importance.csv", float_format="%.6f")
print(f"\n✅ Saved portfolio-level feature importance → {out_dir}/task3_global_feature_importance.csv")

# === 11️⃣ Top 5 features ===
top5 = shap_importance.head(5)
print("\n=== Top 5 Features by SHAP Importance (Global) ===")
print(top5)

print("\n📘 Interpretation Template:")
print("The top features represent key drivers of portfolio-level predicted returns.")
print("High SHAP values indicate that changes in these features have a strong non-linear effect on overall predictions.")
print("Features such as momentum and volatility metrics likely capture systemic trends and market-wide risk dynamics.")
print("This suggests that portfolio behavior is driven by both short-term momentum and cross-asset volatility regimes.")


