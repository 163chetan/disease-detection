"""
Cross-Validation Accuracy Check
================================
Runs 5-fold StratifiedKFold CV for:
  - Parkinson's   : SVC(kernel='linear', C=1.0)   — UCI dataset via ucimlrepo
  - Liver         : LogisticRegression             — UCI dataset via ucimlrepo
  - Hepatitis C   : RandomForestClassifier         — UCI dataset via ucimlrepo
  - Chronic Kidney: LogisticRegression             — UCI dataset via ucimlrepo

Falls back to local CSVs if ucimlrepo unavailable.
"""

import os, sys, warnings, json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
MODELS_DIR = os.path.join(BASE, "models")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

# ── helper: try ucimlrepo fetch ───────────────────────────────────────────────
def try_fetch(dataset_id):
    try:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=dataset_id)
        return repo.data.features, repo.data.targets
    except Exception as e:
        return None, str(e)

# =============================================================================
# 1. PARKINSON'S  (UCI id=174)
# =============================================================================
print("\n" + "="*60)
print("  Parkinson's Disease — SVC (linear kernel)")
print("="*60)

pk_files = ["parkinsons.csv", "parkinsons_data.csv", "parkinson.csv"]
pk_path  = next((os.path.join(DATA, f) for f in pk_files
                 if os.path.exists(os.path.join(DATA, f))), None)

X_pk = y_pk = None
if pk_path:
    print(f"  Loading local: {pk_path}")
    df = pd.read_csv(pk_path)
    if "name" in df.columns: df = df.drop(columns=["name"])
    fc = ["MDVP:Fo(Hz)","MDVP:Fhi(Hz)","MDVP:Flo(Hz)","MDVP:Jitter(%)","MDVP:Jitter(Abs)",
          "MDVP:RAP","MDVP:PPQ","Jitter:DDP","MDVP:Shimmer","MDVP:Shimmer(dB)",
          "Shimmer:APQ3","Shimmer:APQ5","MDVP:APQ","Shimmer:DDA","NHR","HNR",
          "RPDE","DFA","spread1","spread2","D2","PPE"]
    fc = [c for c in fc if c in df.columns]
    X_pk = df[fc].fillna(df[fc].median())
    y_pk = df["status"]
else:
    print("  Local file missing — trying ucimlrepo (id=174)...")
    X_raw, info = try_fetch(174)
    if X_raw is not None:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=174)
        df_all = pd.concat([repo.data.features, repo.data.targets], axis=1)
        if "name" in df_all.columns: df_all = df_all.drop(columns=["name"])
        fc = [c for c in df_all.columns if c != "status"]
        X_pk = df_all[fc].fillna(df_all[fc].median())
        y_pk = df_all["status"]
        print("  Fetched from ucimlrepo.")
    else:
        print(f"  ucimlrepo unavailable: {info}")

if X_pk is not None:
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="linear", C=1.0))])
    scores = cross_val_score(pipe, X_pk, y_pk, cv=cv, scoring="accuracy")
    results["Parkinson's"] = scores
    print(f"  Samples : {len(y_pk)}")
    print(f"  Folds   : {[f'{s*100:.2f}%' for s in scores]}")
    print(f"  Mean CV : {scores.mean()*100:.2f}%  ±  {scores.std()*100:.2f}%")
else:
    results["Parkinson's"] = None
    print("  ⚠️  Cannot run CV — dataset unavailable.")

# =============================================================================
# 2. LIVER  (UCI id=225 — ILPD)
# =============================================================================
print("\n" + "="*60)
print("  Liver Disease — LogisticRegression")
print("="*60)

lv_files = ["liver.csv","indian_liver_patient.csv","liver_patient.csv","ILPD.csv"]
lv_path  = next((os.path.join(DATA, f) for f in lv_files
                 if os.path.exists(os.path.join(DATA, f))), None)

X_lv = y_lv = None
if lv_path:
    print(f"  Loading local: {lv_path}")
    df = pd.read_csv(lv_path)
else:
    print("  Local file missing — trying ucimlrepo (id=225)...")
    X_raw, info = try_fetch(225)
    if X_raw is not None:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=225)
        df = pd.concat([repo.data.features, repo.data.targets], axis=1)
        print("  Fetched from ucimlrepo.")
    else:
        print(f"  ucimlrepo unavailable: {info}")
        df = None

if df is not None:
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].map({"Male":0,"Female":1,"M":0,"F":1}).fillna(0)
    target_col = None
    for tc in ["Dataset","is_patient","Selector"]:
        if tc in df.columns: target_col = tc; break
    if target_col:
        df["target"] = df[target_col].map({1:1, 2:0})
    else:
        # last column may be the target as 1/0
        df["target"] = df.iloc[:, -1]
    fc = ["Gender","Age","Total_Bilirubin","Direct_Bilirubin","Alkaline_Phosphotase",
          "Alamine_Aminotransferase","Aspartate_Aminotransferase","Total_Protiens",
          "Albumin","Albumin_and_Globulin_Ratio"]
    fc = [c for c in fc if c in df.columns]
    X_lv = df[fc].fillna(df[fc].median())
    y_lv = df["target"].dropna()
    X_lv = X_lv.loc[y_lv.index]

if X_lv is not None:
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(C=1.0, max_iter=200, solver="lbfgs"))])
    scores = cross_val_score(pipe, X_lv, y_lv, cv=cv, scoring="accuracy")
    results["Liver"] = scores
    print(f"  Samples : {len(y_lv)}")
    print(f"  Folds   : {[f'{s*100:.2f}%' for s in scores]}")
    print(f"  Mean CV : {scores.mean()*100:.2f}%  ±  {scores.std()*100:.2f}%")
else:
    results["Liver"] = None
    print("  ⚠️  Cannot run CV — dataset unavailable.")

# =============================================================================
# 3. HEPATITIS C  (UCI id=571)
# =============================================================================
print("\n" + "="*60)
print("  Hepatitis C — RandomForestClassifier (n=100)")
print("="*60)

hep_files = ["hepatitis.csv","HepatitisCdata.csv","hepatitis_c.csv","hcv_data.csv"]
hep_path  = next((os.path.join(DATA, f) for f in hep_files
                  if os.path.exists(os.path.join(DATA, f))), None)

X_hep = y_hep = None
if hep_path:
    print(f"  Loading local: {hep_path}")
    df = pd.read_csv(hep_path)
else:
    print("  Local file missing — trying ucimlrepo (id=571)...")
    X_raw, info = try_fetch(571)
    if X_raw is not None:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=571)
        df = pd.concat([repo.data.features, repo.data.targets], axis=1)
        print("  Fetched from ucimlrepo.")
    else:
        print(f"  ucimlrepo unavailable: {info}")
        df = None

if df is not None:
    if "Unnamed: 0" in df.columns: df = df.drop(columns=["Unnamed: 0"])
    if "Sex" in df.columns and df["Sex"].dtype == object:
        df["Sex"] = df["Sex"].map({"m":1,"f":2,"M":1,"F":2}).fillna(1)
    if "Category" in df.columns:
        df["target"] = df["Category"].apply(lambda x: 0 if str(x).startswith("0") else 1)
        df = df.drop(columns=["Category"])
    elif "class" in df.columns:
        df = df.rename(columns={"class":"target"})
    fc = ["Age","Sex","ALB","ALP","ALT","AST","BIL","CHE","CHOL","CREA","GGT","PROT"]
    fc = [c for c in fc if c in df.columns]
    X_hep = df[fc].fillna(df[fc].median())
    y_hep = df["target"]

if X_hep is not None:
    model = RandomForestClassifier(n_estimators=100, criterion="gini", random_state=42)
    scores = cross_val_score(model, X_hep, y_hep, cv=cv, scoring="accuracy")
    results["Hepatitis"] = scores
    print(f"  Samples : {len(y_hep)}")
    print(f"  Folds   : {[f'{s*100:.2f}%' for s in scores]}")
    print(f"  Mean CV : {scores.mean()*100:.2f}%  ±  {scores.std()*100:.2f}%")
else:
    results["Hepatitis"] = None
    print("  ⚠️  Cannot run CV — dataset unavailable.")

# =============================================================================
# 4. CHRONIC KIDNEY  (UCI id=336)
# =============================================================================
print("\n" + "="*60)
print("  Chronic Kidney Disease — LogisticRegression")
print("="*60)

ckd_files = ["kidney_disease.csv","chronic_kidney.csv","ckd.csv"]
ckd_path  = next((os.path.join(DATA, f) for f in ckd_files
                  if os.path.exists(os.path.join(DATA, f))), None)

X_ckd = y_ckd = None
if ckd_path:
    print(f"  Loading local: {ckd_path}")
    df = pd.read_csv(ckd_path)
else:
    print("  Local file missing — trying ucimlrepo (id=336)...")
    X_raw, info = try_fetch(336)
    if X_raw is not None:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=336)
        df = pd.concat([repo.data.features, repo.data.targets], axis=1)
        print("  Fetched from ucimlrepo.")
    else:
        print(f"  ucimlrepo unavailable: {info}")
        df = None

if df is not None:
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    df = df.replace("?", np.nan)
    fc = ["age","bp","sg","al","su","rbc","pc","pcc","ba","bgr","bu","sc",
          "sod","pot","hemo","pcv","wc","rc","htn","dm","cad","appet","pe","ane"]
    cat_map = {
        "rbc":{"normal":1,"abnormal":0},"pc":{"normal":1,"abnormal":0},
        "pcc":{"present":1,"notpresent":0},"ba":{"present":1,"notpresent":0},
        "htn":{"yes":1,"no":0},"dm":{"yes":1,"no":0},"cad":{"yes":1,"no":0},
        "appet":{"good":1,"poor":0},"pe":{"yes":1,"no":0},"ane":{"yes":1,"no":0},
    }
    for col, mapping in cat_map.items():
        if col in df.columns: df[col] = df[col].map(mapping)
    for col in fc:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce")
    # target
    if "classification" in df.columns:
        df["classification"] = df["classification"].astype(str).str.strip()
        df["classification"] = df["classification"].map({"ckd":1,"notckd":0,
                                                         "1":1,"0":0}).fillna(
                                   pd.to_numeric(df["classification"], errors="coerce"))
        target = "classification"
    elif "Class" in df.columns:
        df["Class"] = df["Class"].astype(str).str.strip().map(
            {"ckd":1,"notckd":0,"1":1,"0":0})
        target = "Class"
    else:
        target = df.columns[-1]
        df[target] = df[target].astype(str).str.strip().map(
            {"ckd":1,"notckd":0,"1":1,"0":0})
    df = df.dropna(subset=[target])
    fc = [c for c in fc if c in df.columns]
    X_ckd = df[fc].fillna(df[fc].median())
    y_ckd = df[target].astype(int)

if X_ckd is not None:
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(C=1.0, max_iter=200,
                                                solver="lbfgs", random_state=42))])
    scores = cross_val_score(pipe, X_ckd, y_ckd, cv=cv, scoring="accuracy")
    results["Chronic Kidney"] = scores
    print(f"  Samples : {len(y_ckd)}")
    print(f"  Folds   : {[f'{s*100:.2f}%' for s in scores]}")
    print(f"  Mean CV : {scores.mean()*100:.2f}%  ±  {scores.std()*100:.2f}%")
else:
    results["Chronic Kidney"] = None
    print("  ⚠️  Cannot run CV — dataset unavailable.")

# ─── SUMMARY ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  SUMMARY — 5-Fold Stratified CV")
print("="*60)
print(f"  {'Model':<22} {'Mean Acc':>10}  {'Std':>8}")
print(f"  {'-'*22} {'-'*10}  {'-'*8}")
for name, scores in results.items():
    if scores is not None:
        print(f"  {name:<22} {scores.mean()*100:>9.2f}%  {scores.std()*100:>7.2f}%")
    else:
        print(f"  {name:<22} {'N/A — dataset missing':>19}")
print()

# ─── UPDATE metrics.json ─────────────────────────────────────────────────────
metrics_path = os.path.join(MODELS_DIR, "metrics.json")
try:
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
except Exception:
    metrics = {}

DATASET_INFO = {
    "Parkinson's": ("parkinsons", "UCI Parkinson's voice dataset (195 samples)", X_pk),
    "Liver":       ("liver",      "Indian Liver Patient Dataset ILPD",           X_lv),
    "Hepatitis":   ("hepatitis",  "UCI HCV / Hepatitis C dataset",               X_hep),
    "Chronic Kidney": ("chronic", "UCI Chronic Kidney Disease dataset",          X_ckd),
}
updated = False
for display, (key, desc, Xd) in DATASET_INFO.items():
    if results[display] is not None:
        sc = results[display]
        metrics[key] = {
            "accuracy": round(float(sc.mean()), 4),
            "std":      round(float(sc.std()),  4),
            "folds":    5,
            "samples":  int(len(Xd)),
            "dataset":  desc,
            "method":   "5-fold cross-validation",
            "evaluated": "2026-11-25"
        }
        updated = True

if updated:
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✅ metrics.json updated → {metrics_path}")
else:
    print("  ℹ️  metrics.json NOT updated (no CV results produced).")
