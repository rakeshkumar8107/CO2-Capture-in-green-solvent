# ============================================================
#  CO2 Capture in Green Solvents — AI/ML Prediction
#  FIXED VERSION — paste entire code into one Colab cell
# ============================================================

# ── STEP 0: Imports ──────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from xgboost import XGBRegressor

# ── STEP 1: Build Dataset (row-by-row — NO length mismatch) ──
# Each tuple: (name, type, category, MW, T_K, P_kPa, CO2_solubility)
rows = [
    # ── Physical ILs (Table 1) ────────────────────────────────
    ("[AMIM][Tf2N]",        "IL","physical", 404.33, 313.2,  950,    0.27),
    ("[AMIM][Tf2N]",        "IL","physical", 404.33, 313.2,  5830,   3.88),
    ("[EMIM][ATZ]",         "IL","physical", 194.24, 293.15, 100,    0.67),
    ("[EMIM][ATZ]",         "IL","physical", 194.24, 298.15, 100,    0.67),
    ("[BMIM][ATZ]",         "IL","physical", 222.29, 293.15, 100,    0.36),
    ("[BMIM][ATZ]",         "IL","physical", 222.29, 298.15, 150,    0.55),
    ("[BMIM][ATZ]",         "IL","physical", 222.29, 323.15, 200,    0.85),
    ("[EIMH][CuCl2]",       "IL","physical", 231.59, 303.2,  100,    0.022),
    ("[EMIM][CuCl2]",       "IL","physical", 245.61, 303.2,  100,    0.073),
    ("[EMIM][SCN]",         "IL","physical", 169.25, 298.2,  100,    0.059),
    ("[EMIM][SCN]",         "IL","physical", 169.25, 323.2,  200,    0.08),
    ("[EMIM][SCN]",         "IL","physical", 169.25, 373.2,  308,    0.11),
    ("[EMIM][DCA]",         "IL","physical", 177.21, 298.2,  100,    0.096),
    ("[EMIM][DCA]",         "IL","physical", 177.21, 323.2,  200,    0.13),
    ("[EMIM][DCA]",         "IL","physical", 177.21, 373.2,  305,    0.17),
    ("[EMIM][TCM]",         "IL","physical", 201.23, 298.2,  100,    0.16),
    ("[EMIM][TCM]",         "IL","physical", 201.23, 323.2,  200,    0.22),
    ("[EMIM][TCM]",         "IL","physical", 201.23, 373.2,  306.3,  0.30),
    ("[BMIM][OTf]",         "IL","physical", 288.29, 303.15, 500,    0.50),
    ("[BMIM][OTf]",         "IL","physical", 288.29, 323.15, 1500,   1.20),
    ("[BMIM][OTf]",         "IL","physical", 288.29, 353.15, 3236.7, 2.48),
    ("[C12MIM][PF6]",       "IL","physical", 396.40, 333.15, 990,    0.22),
    ("[C12MIM][PF6]",       "IL","physical", 396.40, 353.15, 3000,   1.10),
    ("[C12MIM][PF6]",       "IL","physical", 396.40, 373.15, 5790,   2.04),
    ("[C12MIM][Tf2N]",      "IL","physical", 531.58, 333.15, 760,    0.18),
    ("[C12MIM][Tf2N]",      "IL","physical", 531.58, 353.15, 3000,   1.05),
    ("[C12MIM][Tf2N]",      "IL","physical", 531.58, 373.15, 5670,   1.97),
    ("[C12MIM][BF4]",       "IL","physical", 338.24, 333.15, 940,    0.29),
    ("[C12MIM][BF4]",       "IL","physical", 338.24, 353.15, 3000,   1.30),
    ("[C12MIM][BF4]",       "IL","physical", 338.24, 373.15, 5730,   2.50),
    ("[BMIM][BF4]",         "IL","physical", 226.02, 273.15, 528,    2.49),
    ("[BMIM][BF4]",         "IL","physical", 226.02, 298.15, 1500,   3.50),
    ("[BMIM][BF4]",         "IL","physical", 226.02, 313.15, 2000,   3.80),
    ("[BMIM][BF4]",         "IL","physical", 226.02, 353.15, 3438,   4.20),
    ("[DEA][Bu]",           "IL","physical", 161.29, 303,    725,    0.63),
    ("[DEA][Bu]",           "IL","physical", 161.29, 313,    5000,   2.10),
    ("[DEA][Bu]",           "IL","physical", 161.29, 333,    19670,  3.71),
    ("[N1114][Tf2N]",       "IL","physical", 396.37, 298,    6,      0.004),
    ("[N1114][Tf2N]",       "IL","physical", 396.37, 298,    500,    0.35),
    ("[N1114][Tf2N]",       "IL","physical", 396.37, 298,    995,    0.61),
    ("[PMPy][DCA]",         "IL","physical", 194.23, 298,    6,      0.0044),
    ("[PMPy][DCA]",         "IL","physical", 194.23, 298,    500,    0.38),
    ("[PMPy][DCA]",         "IL","physical", 194.23, 298,    994,    0.71),
    ("[EMIM][Ac]_phys",     "IL","physical", 170.20, 298,    6,      0.0043),
    ("[EMIM][Ac]_phys",     "IL","physical", 170.20, 298,    500,    0.40),
    ("[EMIM][Ac]_phys",     "IL","physical", 170.20, 298,    994,    0.78),
    ("[TBMP][Formate]",     "IL","physical", 262.30, 298,    6,      0.004),
    ("[TBMP][Formate]",     "IL","physical", 262.30, 298,    500,    0.42),
    ("[TBMP][Formate]",     "IL","physical", 262.30, 298,    990,    0.78),
    # ── Chemical ILs (Table 2) ────────────────────────────────
    ("[EMIM][Ac]",          "IL","chemical", 170.20, 313.2,  100,    1.65),
    ("[EMIM][Ala]",         "IL","chemical", 200.26, 313.2,  100,    1.89),
    ("[EMIM][Gly]",         "IL","chemical", 186.23, 313.2,  100,    2.32),
    ("[DETAH][Lys]",        "IL","chemical", 277.39, 313.15, 100,    7.68),
    ("[TETAH][Lys]",        "IL","chemical", 266.43, 313.15, 100,    9.72),
    ("[DETAH][Tz]",         "IL","chemical", 172.23, 313.15, 100,   10.10),
    ("[DETAH][Gly]",        "IL","chemical", 178.24, 313.15, 100,   10.15),
    ("[DETAH][Py]",         "IL","chemical", 171.25, 313.15, 100,   11.39),
    ("[DETAH][Im]",         "IL","chemical", 171.25, 313.15, 100,   11.91),
    ("[DMAPAH][2F-PhO]",    "IL","chemical", 214.40, 303.2,  100,    3.12),
    ("[DMAPAH][3F-PhO]",    "IL","chemical", 214.40, 303.2,  100,    3.39),
    ("[DMAPAH][3,5F-PhO]",  "IL","chemical", 232.30, 303.2,  100,    3.52),
    ("[DMAPAH][4F-PhO]",    "IL","chemical", 214.40, 303.2,  100,    3.99),
    ("[N1111][Lys]",        "IL","chemical", 219.11, 303,    100,    1.84),
    ("[P2228][6-BrBnIm]",   "IL","chemical", 428.42, 333.15, 100,    1.20),
    ("[P2228][BnIm]",       "IL","chemical", 349.52, 298.15, 100,    2.78),
    ("[P2228][2CNPyr]",     "IL","chemical", 323.48, 295.15, 100,    2.84),
    ("[BMIM][2-Op]",        "IL","chemical", 233.31, 303.15, 100,    4.37),
    ("[BMmim][2-Op]",       "IL","chemical", 247.34, 303.15, 100,    4.29),
    ("[BMPyr][2-Op]",       "IL","chemical", 236.36, 303.15, 100,    4.95),
    ("[N4442][2-Op]",       "IL","chemical", 308.51, 303.15, 100,    4.02),
    ("[P4442OH][2-Op]",     "IL","chemical", 341.47, 303.15, 100,    2.75),
    ("[P4442][2-OP]",       "IL","chemical", 325.47, 303.15, 100,    4.30),
    ("[Ph-C8eim][2-Op]",    "IL","chemical", 379.54, 293.15, 100,    4.45),
    ("[P4442][DAA]",        "IL","chemical", 331.48, 293.15, 10,     3.78),
    ("[P4442][Suc]_a",      "IL","chemical", 329.46, 293.15, 10,     5.00),
    ("[P4442][Suc]_b",      "IL","chemical", 329.46, 303.15, 10,     3.40),
    ("[P4442][Ph-Suc]",     "IL","chemical", 329.47, 293.15, 100,    4.25),
    ("[P4442][Suc]_c",      "IL","chemical", 329.46, 293.15, 100,    5.62),
    ("[P4442][Cy-Suc]",     "IL","chemical", 383.56, 293.15, 100,    5.76),
    ("[P66614][Beta-Ala]",  "IL","chemical", 572.96, 303.15, 100,    1.74),
    ("[P66614]2[Asp]",      "IL","chemical",1068.83, 303.15, 100,    1.83),
    ("[P66614][MA-Tetz]",   "IL","chemical", 582.96, 303.15, 100,    1.94),
    ("[P66614][Gly]",       "IL","chemical", 558.93, 303.15, 100,    2.15),
    ("[TMGH][PhO]",         "IL","chemical", 209.29, 313.15, 100,    0.24),
    ("[TMGH][Im]",          "IL","chemical", 183.26, 313.15, 100,    3.49),
    ("[TMGH][Pyrr]",        "IL","chemical", 182.27, 313.15, 100,    3.62),
    ("[VBTMA][Ala]",        "IL","chemical", 294.44, 298,    100,    0.98),
    ("[VBTMA][Pro]",        "IL","chemical", 320.47, 298,    100,    1.19),
    ("[VBTMA][Ser]",        "IL","chemical", 310.44, 298,    100,    1.26),
    ("[VBTMA][Hist]",       "IL","chemical", 360.50, 298,    100,    1.28),
    ("[VBTMA][Tau]",        "IL","chemical", 330.48, 298,    100,    1.33),
    ("[VBTMA][Gly]",        "IL","chemical", 280.41, 298,    100,    1.68),
    ("[VBTMA][Lys]",        "IL","chemical", 351.53, 298,    100,    1.88),
    ("[VBTMA][Arg]",        "IL","chemical", 379.55, 298,    100,    2.19),
    # ── Physical DESs (Table 3) ───────────────────────────────
    ("[BTPP]Br-EG",         "DES","physical",300, 298.15, 1000,   0.60),
    ("[BTPP]Cl-GLY",        "DES","physical",300, 298.15, 1000,   0.40),
    ("[TBA]Br-TEA",         "DES","physical",300, 298.15, 1000,   0.40),
    ("[TBA]Br-MEA",         "DES","physical",300, 298.15, 1000,   1.30),
    ("[MTPP]Br-MEA",        "DES","physical",300, 298.15, 1000,   1.60),
    ("[Ch]Cl-EA",           "DES","physical",300, 298.15, 1000,   0.75),
    ("[Gua]Cl-EA",          "DES","physical",300, 298.15, 1000,   0.35),
    ("[Ch]Cl-Urea",         "DES","physical",300, 308.20, 2000,   0.50),
    ("[Ch]Cl-1,2-PRO",      "DES","physical",300, 323.15, 3000,   1.10),
    ("[L-Arg]-GLY",         "DES","physical",300, 333.15, 100,    4.92),
    ("[N4444]Cl-DECA",      "DES","physical",300, 298.15, 1990,   1.52),
    ("[N8881]Cl-DECA",      "DES","physical",300, 298.15, 1990,   0.80),
    ("[N8881]Br-DECA",      "DES","physical",300, 298.15, 1990,   0.85),
    ("[N8888]Cl-DECA",      "DES","physical",300, 298.15, 1990,   1.10),
    ("[N8888]Br-DECA",      "DES","physical",300, 298.15, 1990,   1.00),
    # ── Chemical DESs (Table 4) ───────────────────────────────
    ("[TETA]Cl-DEG",        "DES","chemical",300, 313.15, 100,    3.20),
    ("[TETA]Cl-EG",         "DES","chemical",300, 313.15, 100,    3.50),
    ("[HMIM]Cl-AP 1:1",     "DES","chemical",300, 298.15, 100,    2.10),
    ("[HMIM]Cl-AP 1:2",     "DES","chemical",300, 298.15, 100,    3.80),
    ("[HMIM]Cl-AP 1:3",     "DES","chemical",300, 298.15, 100,    4.50),
    ("[HMIM]Cl-AP 1:4",     "DES","chemical",300, 298.15, 100,    5.20),
    ("[HMIM]Cl-EDA 1:1",    "DES","chemical",300, 298.15, 100,    3.00),
    ("[HMIM]Cl-EDA 1:2",    "DES","chemical",300, 298.15, 100,    4.80),
    ("[HMIM]Cl-EDA 1:3",    "DES","chemical",300, 298.15, 100,    5.90),
    ("[HMIM]Cl-EDA 1:4",    "DES","chemical",300, 298.15, 100,    6.96),
    ("[HMIM]Cl-PEHA",       "DES","chemical",300, 298.15, 100,    2.80),
    ("[HMIM]Cl-TEPA",       "DES","chemical",300, 298.15, 100,    3.10),
    ("[HMIM]Cl-DETA",       "DES","chemical",300, 298.15, 100,    4.20),
    ("[MEA]Cl-AP 1:1",      "DES","chemical",300, 298.15, 100,    3.50),
    ("[MEA]Cl-AP 1:2",      "DES","chemical",300, 298.15, 100,    4.90),
    ("[MEA]Cl-AP 1:3",      "DES","chemical",300, 298.15, 100,    5.80),
    ("[MEA]Cl-AP 1:4",      "DES","chemical",300, 298.15, 100,    6.20),
    ("[MEA]Cl-PEHA",        "DES","chemical",300, 298.15, 100,    3.30),
    ("[MEA]Cl-TEPA",        "DES","chemical",300, 298.15, 100,    3.80),
    ("[MEA]Cl-DETA",        "DES","chemical",300, 298.15, 100,    4.60),
    ("[TBA]Br-AP 1:2",      "DES","chemical",300, 298.15, 100,    2.50),
    ("[TBA]Br-AP 1:3",      "DES","chemical",300, 298.15, 100,    3.20),
    ("[TBA]Br-AP 1:4",      "DES","chemical",300, 298.15, 100,    3.90),
    ("[TBA]Br-AMP 1:3",     "DES","chemical",300, 298.15, 100,    2.80),
    ("[TBA]Br-AMP 1:4",     "DES","chemical",300, 298.15, 100,    3.40),
    ("DBU-BA 1:1",          "DES","chemical",300, 298.15, 100,    1.80),
    ("DBU-EG 1:1",          "DES","chemical",300, 298.15, 100,    3.50),
    ("DBU-MDEA 1:2",        "DES","chemical",300, 298.15, 100,    4.20),
    ("DBU-BA 1:4",          "DES","chemical",300, 298.15, 100,    5.10),
    ("DBU-EG 1:4",          "DES","chemical",300, 298.15, 100,    6.80),
    ("TBD-BA 1:1",          "DES","chemical",300, 298.15, 100,    3.20),
    ("TBD-EG 1:1",          "DES","chemical",300, 298.15, 100,    5.50),
    ("TBD-MDEA 1:2",        "DES","chemical",300, 298.15, 100,    7.10),
    ("TBD-BA 1:4",          "DES","chemical",300, 298.15, 100,    9.30),
    ("TBD-EG 1:4",          "DES","chemical",300, 298.15, 100,   12.90),
    ("DBN-DMU 2:1",         "DES","chemical",300, 318.15, 100,    3.80),
    ("DBN-DMLU 2:1",        "DES","chemical",300, 318.15, 100,    4.10),
    ("DBN-EU 2:1",          "DES","chemical",300, 318.15, 100,    6.20),
    ("DBN-EU 3:1",          "DES","chemical",300, 318.15, 100,    5.40),
]

cols = ["solvent_name","solvent_type","solvent_category",
        "MW_g_per_mol","T_K","P_kPa","CO2_solubility_mol_per_kg"]
df = pd.DataFrame(rows, columns=cols)
print(f"✅ Dataset ready: {df.shape[0]} rows × {df.shape[1]} columns")
print(df[["solvent_name","solvent_type","solvent_category","CO2_solubility_mol_per_kg"]].head(8))

# ── STEP 2: Encode + Feature Setup ───────────────────────────
le_type = LabelEncoder()
le_cat  = LabelEncoder()
df["type_enc"] = le_type.fit_transform(df["solvent_type"])      # DES=0, IL=1
df["cat_enc"]  = le_cat.fit_transform(df["solvent_category"])   # chemical=0, physical=1

features = ["type_enc","cat_enc","MW_g_per_mol","T_K","P_kPa"]
X = df[features]
y = df["CO2_solubility_mol_per_kg"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"\n✅ Train: {len(X_train)} | Test: {len(X_test)}")

# ── STEP 3: Train Models ─────────────────────────────────────
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest":     RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost":           XGBRegressor(n_estimators=200, learning_rate=0.05,
                                      max_depth=4, random_state=42, verbosity=0),
}

results = {}
print("\n" + "="*58)
print(f"{'Model':<22} {'R²':>8} {'MAE':>8} {'RMSE':>8} {'CV R²':>8}")
print("="*58)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    cv   = cross_val_score(model, X, y, cv=5, scoring="r2").mean()
    results[name] = {"model":model,"y_pred":y_pred,"R2":r2,"MAE":mae,"RMSE":rmse,"CV_R2":cv}
    print(f"{name:<22} {r2:>8.3f} {mae:>8.3f} {rmse:>8.3f} {cv:>8.3f}")
print("="*58)

# ── STEP 4: Four Plots ───────────────────────────────────────
colors = {"Linear Regression":"#5B8DB8","Random Forest":"#27AE60","XGBoost":"#E67E22"}
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("CO₂ Capture in Green Solvents — AI/ML Results\n(Liu et al. 2021 dataset)",
             fontsize=14, fontweight="bold")

# Plot 1 ── Predicted vs Actual
ax = axes[0,0]
for name, res in results.items():
    ax.scatter(y_test, res["y_pred"], alpha=0.75, s=55,
               label=f"{name} (R²={res['R2']:.3f})", color=colors[name])
mv = max(y_test.max(), max(r["y_pred"].max() for r in results.values()))
ax.plot([0,mv],[0,mv],"k--",lw=1.5,label="Perfect fit")
ax.set_xlabel("Actual CO₂ Solubility (mol/kg)")
ax.set_ylabel("Predicted CO₂ Solubility (mol/kg)")
ax.set_title("Predicted vs Actual", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Plot 2 ── Model Comparison
ax = axes[0,1]
mnames = list(results.keys())
x = np.arange(len(mnames)); w = 0.35
b1 = ax.bar(x-w/2, [results[m]["R2"]    for m in mnames], w,
            label="Test R²",    color=[colors[m] for m in mnames], alpha=0.85)
b2 = ax.bar(x+w/2, [results[m]["CV_R2"] for m in mnames], w,
            label="5-Fold CV R²",color=[colors[m] for m in mnames], alpha=0.45, edgecolor="black")
ax.set_xticks(x); ax.set_xticklabels(mnames, fontsize=9)
ax.set_ylabel("R² Score"); ax.set_title("Model Comparison", fontweight="bold")
ax.set_ylim(0,1.15); ax.axhline(y=1, color="gray", linestyle="--", lw=1)
ax.legend(fontsize=9); ax.grid(axis="y",alpha=0.3)
for b in b1:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02,
            f"{b.get_height():.3f}", ha="center", fontsize=8)

# Plot 3 ── Feature Importance (Random Forest)
ax = axes[1,0]
rf  = results["Random Forest"]["model"]
imp = rf.feature_importances_
flabels = ["Solvent\nType","Absorption\nType","Mol.\nWeight","Temp\n(K)","Pressure\n(kPa)"]
sidx = np.argsort(imp)[::-1]
bcols = ["#1A7A40" if imp[i]==max(imp) else "#A8D5B5" for i in sidx]
ax.bar(range(5), imp[sidx], color=bcols, edgecolor="black", alpha=0.85)
ax.set_xticks(range(5)); ax.set_xticklabels([flabels[i] for i in sidx], fontsize=9)
ax.set_ylabel("Feature Importance")
ax.set_title("Random Forest — Feature Importance", fontweight="bold")
ax.grid(axis="y",alpha=0.3)
for i,v in enumerate(imp[sidx]):
    ax.text(i, v+0.005, f"{v:.3f}", ha="center", fontsize=9)

# Plot 4 ── ML vs COSMO-RS Error
ax = axes[1,1]
rf_err  = (results["Random Forest"]["MAE"] / y_test.mean())*100
xgb_err = (results["XGBoost"]["MAE"]       / y_test.mean())*100
labels = ["COSMO-RS\nPhys. ILs","COSMO-RS\nChem. ILs",
          "COSMO-RS\nIL Henry's","COSMO-RS\nPhys. DESs",
          "Random\nForest ✓","XGBoost ✓"]
errors = [32.2, 404.3, 147.0, 64.5, rf_err, xgb_err]
bcols2 = ["#C0392B","#C0392B","#C0392B","#C0392B","#27AE60","#E67E22"]
bars = ax.bar(range(6), errors, color=bcols2, alpha=0.85, edgecolor="black")
ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Prediction Error (%)"); ax.set_title("ML vs COSMO-RS Error", fontweight="bold")
ax.grid(axis="y",alpha=0.3)
red_p = mpatches.Patch(color="#C0392B",alpha=0.85,label="COSMO-RS (paper)")
grn_p = mpatches.Patch(color="#27AE60",alpha=0.85,label="Random Forest (ours)")
org_p = mpatches.Patch(color="#E67E22",alpha=0.85,label="XGBoost (ours)")
ax.legend(handles=[red_p,grn_p,org_p],fontsize=8)
for b,v in zip(bars,errors):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+2,
            f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig("co2_ml_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Chart saved: co2_ml_results.png")

# ── STEP 5: Top 10 Solvents ──────────────────────────────────
print("\n" + "="*65)
print("  TOP 10 SOLVENTS BY CO₂ SOLUBILITY")
print("="*65)
top10 = df.nlargest(10,"CO2_solubility_mol_per_kg")[
    ["solvent_name","solvent_type","solvent_category","T_K","P_kPa","CO2_solubility_mol_per_kg"]]
print(top10.to_string(index=False))

# ── STEP 6: Predict a New Solvent ────────────────────────────
print("\n" + "="*65)
print("  PREDICT CO₂ SOLUBILITY FOR A NEW SOLVENT")
print("="*65)
new = pd.DataFrame({
    "type_enc":    [0],   # 0=DES
    "cat_enc":     [0],   # 0=chemical
    "MW_g_per_mol":[300],
    "T_K":         [298],
    "P_kPa":       [100],
})
pred = results["Random Forest"]["model"].predict(new)[0]
print(f"  Input  → DES | chemical | MW=300 g/mol | T=298 K | P=100 kPa")
print(f"  Output → Predicted CO₂ Solubility = {pred:.2f} mol/kg")
print("\n✅ All done! Save co2_ml_results.png for your presentation.")