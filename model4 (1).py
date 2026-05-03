#!/usr/bin/env python3
"""
train_models_model4_fast_fix.py

Robust, fast training pipeline that:
- Stronger target detection (column name, small-cardinality column scan, filename fallback)
- Avoids "No objects to concatenate" when all rows were 'Unknown'
- Performs train/test split BEFORE resampling; resamples only training set
- Trains a set of fast models and prints accuracy/macro-F1 immediately after each model finishes
- Saves artifacts into ./models3/

Usage:
    python train_models_model4_fast_fix.py --force-cpu --target-per-class 2000 --max-upsample 3
"""
import os, argparse, runpy, time, traceback
import numpy as np, pandas as pd, random, re
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import joblib

# Try optional libs
try:
    from imblearn.over_sampling import BorderlineSMOTE, SMOTE
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

parser = argparse.ArgumentParser()
parser.add_argument("--force-cpu", action="store_true", help="set CUDA_VISIBLE_DEVICES='' before running TF")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--target-per-class", type=int, default=None,
                    help="preferred per-class target (if omitted script picks a modest auto-target to be fast)")
parser.add_argument("--max-upsample", type=int, default=3, help="cap factor for upsampling minority classes (default 3)")
parser.add_argument("--quick", action="store_true", help="make models even smaller for a very fast run")
args = parser.parse_args()

if args.force_cpu:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

SEED = args.seed
np.random.seed(SEED); random.seed(SEED)

ALLOWED_CLASSES = ["Cardio", "Diabetes", "Obesity", "Liver", "Healthy"]

# Minimal normalization map (reuseable)
SYNONYM_MAP = {
    "age": ["age","patient_age","years","yrs","age_years"],
    "bmi": ["bmi","body_mass_index"],
    "weight": ["weight","wt","body_weight","kg"],
    "height": ["height","ht","cm","height_cm"],
    "glucose": ["glucose","blood_sugar","blood_glucose","glucose_mg_dl"],
    "hba1c": ["hba1c","a1c"],
    "systolic_bp": ["systolic","systolic_bp","sbp"],
    "diastolic_bp": ["diastolic","diastolic_bp","dbp"],
    "smoker": ["smoker","smoking","smoker_flag","is_smoker"],
    "alcohol": ["alcohol","alcohol_level"],
    "physical_activity": ["physical_activity","exercise","activity_level"],
    "sleep_hours": ["sleep","sleep_hours"],
    "sex": ["sex","gender","male_female","m_f"],
}

def normalize_colname(col):
    c = str(col).lower().strip()
    c = re.sub(r"[^\w]+", "_", c)
    c = re.sub(r"__+", "_", c)
    return c.strip("_")

def build_reverse_synonym_map(smap):
    rev = {}
    for canon, variants in smap.items():
        for v in variants:
            rev[normalize_colname(v)] = canon
    return rev

REVERSE_MAP = build_reverse_synonym_map(SYNONYM_MAP)

def map_columns(df):
    old_to_new = {}
    for c in df.columns:
        nc = normalize_colname(c)
        mapped = REVERSE_MAP.get(nc, nc)
        old_to_new[c] = mapped
    df = df.rename(columns=old_to_new)
    df.columns = [normalize_colname(c) for c in df.columns]
    # merge duplicate columns
    cols = list(df.columns)
    for name in set(cols):
        matches = [c for c in cols if c == name]
        if len(matches) > 1:
            merged_series = df[matches[0]].copy()
            for col in matches[1:]:
                merged_series = merged_series.combine_first(df[col])
            df = df.drop(columns=matches)
            df[name] = merged_series
    return df

def detect_target_column(df):
    # 1) obvious names
    candidates = [c for c in df.columns if any(k in c.lower() for k in ("health_status","health","target","label","diagnosis","disease","class","outcome","diabetes","cvd","cardio","liver","obesity"))]
    if candidates:
        return candidates[0]
    # 2) small-cardinality numeric/string columns (binary or few categories)
    for c in df.columns:
        vals = df[c].dropna().unique()[:50]
        if len(vals) == 0: continue
        # If values are mostly numbers but few unique, or small set of strings like yes/no
        try:
            uniq = set([str(x).strip().lower() for x in vals if str(x).strip() != ""])
            if len(uniq) <= 4:
                return c
        except Exception:
            pass
    return None

def map_value_to_class(val, filename_hint=None, colname_hint=None):
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    fn = filename_hint.lower() if filename_hint else ""
    # numeric flags common
    if s in ("0","0.0","no","negative","n","false","neg"): 
        return "Healthy"
    if s in ("1","1.0","yes","positive","y","true"):
        # try to infer type from filename or column name
        if filename_hint:
            if "liver" in fn or "hepatic" in fn: return "Liver"
            if "diab" in fn or "diabetes" in fn: return "Diabetes"
            if "obes" in fn or "obesity" in fn: return "Obesity"
            if "cvd" in fn or "cardio" in fn or "hypert" in fn: return "Cardio"
        if colname_hint:
            cn = colname_hint.lower()
            if "liver" in cn or "hepatic" in cn: return "Liver"
            if "diab" in cn or "diabetes" in cn: return "Diabetes"
            if "obes" in cn or "obesity" in cn: return "Obesity"
            if "cvd" in cn or "cardio" in cn or "hypert" in cn: return "Cardio"
        # fallback: interpret '1' as positive but unknown which disease -> Unknown (handled upstream)
        return None
    # string contains keywords
    for a in ALLOWED_CLASSES:
        if a.lower() in s:
            return a
    return None

def infer_health_status_for_df(df, filename):
    """
    Attempt to produce a column 'health_status' for the df.
    Strategies:
    1) If there is an obvious target column, map it with map_value_to_class
    2) Else, scan every column for a small-cardinality numeric/binary column and map that
    3) If still nothing, guess entire file label from filename (e.g. 'diab' -> 'Diabetes')
    """
    dfn = df.copy()
    # remap columns first
    dfn = map_columns(dfn)
    file_hint = os.path.basename(filename).lower()

    # 1) detect explicit target column
    tcol = detect_target_column(dfn)
    if tcol:
        # produce health_status by mapping values in target column
        mapped = []
        for v in dfn[tcol].fillna("").values:
            mapped_val = map_value_to_class(v, filename_hint=filename, colname_hint=tcol)
            mapped.append(mapped_val if mapped_val is not None else "Unknown")
        dfn['health_status'] = mapped
        return dfn

    # 2) scan columns for binary-like column to interpret
    for c in dfn.columns:
        vals = dfn[c].dropna().unique()[:50]
        if len(vals) == 0: continue
        uniq = set([str(x).strip().lower() for x in vals if str(x).strip() != ""])
        if 1 < len(uniq) <= 4:
            # attempt mapping for that column
            mapped = []
            success = False
            for v in dfn[c].fillna("").values:
                mv = map_value_to_class(v, filename_hint=filename, colname_hint=c)
                mapped.append(mv if mv is not None else "Unknown")
                if mv is not None:
                    success = True
            if success:
                dfn['health_status'] = mapped
                return dfn

    # 3) filename guess (entire file)
    guess = None
    if "liver" in file_hint or "hepatic" in file_hint: guess = "Liver"
    elif "diab" in file_hint or "diabetes" in file_hint: guess = "Diabetes"
    elif "obes" in file_hint or "obesity" in file_hint: guess = "Obesity"
    elif "cvd" in file_hint or "cardio" in file_hint or "hypert" in file_hint: guess = "Cardio"
    elif "healthy" in file_hint or "control" in file_hint or "normal" in file_hint: guess = "Healthy"

    if guess:
        dfn['health_status'] = guess
        return dfn

    # final fallback: mark Unknown explicitly (caller will handle)
    dfn['health_status'] = "Unknown"
    return dfn

# ---------- load CSVs ----------
files = sorted([f for f in os.listdir(os.getcwd()) if f.lower().endswith(".csv")])
if not files:
    raise SystemExit("No CSV files found in current directory. Put your CSVs here and re-run.")
print("CSV files:", files)

dfs = []
for p in files:
    print("Loading:", p)
    try:
        # try robust encodings
        try:
            df = pd.read_csv(p, encoding='utf-8', low_memory=False)
        except Exception:
            try:
                df = pd.read_csv(p, encoding='latin-1', low_memory=False)
            except Exception:
                df = pd.read_csv(p, encoding='ISO-8859-1', low_memory=False)
        df2 = infer_health_status_for_df(df, p)
        print("  sample classes:", pd.Series(df2['health_status']).value_counts().to_dict())
        dfs.append((p, df2))
    except Exception as e:
        print("Failed to load/interpret", p, e)
        continue

if not dfs:
    raise SystemExit("No CSVs could be loaded or interpreted.")

# Merge but only keep rows that are mapped to known classes (allow some Unknowns but ensure we have allowed class rows)
merged = pd.concat([df for _, df in dfs], ignore_index=True, sort=False)
print("Merged shape:", merged.shape)
# coerce common numeric columns
for nm in ('age','bmi','weight','height','glucose','hba1c','systolic_bp','diastolic_bp'):
    if nm in merged.columns:
        merged[nm] = pd.to_numeric(merged[nm], errors='coerce')

# canonicalize
merged['health_status'] = merged['health_status'].astype(str).apply(lambda x: x.title() if pd.notna(x) else "Unknown")
# If a row contains a direct class name, keep; otherwise set Unknown
merged['health_status'] = merged['health_status'].apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')
print("Class counts after mapping:", merged['health_status'].value_counts().to_dict())

# If there are zero rows for ALL allowed classes -> try stronger fallback:
if merged['health_status'].isin(ALLOWED_CLASSES).sum() == 0:
    # attempt per-file override: if a file had only Unknown, but filename hinted a class, replace those rows
    print("No allowed-class rows found. Attempting filename-based override for each file.")
    rows_fixed = 0
    for p, df in dfs:
        guess = None
        fn = os.path.basename(p).lower()
        if "liver" in fn or "hepatic" in fn: guess = "Liver"
        elif "diab" in fn or "diabetes" in fn: guess = "Diabetes"
        elif "obes" in fn or "obesity" in fn: guess = "Obesity"
        elif "cvd" in fn or "cardio" in fn or "hypert" in fn: guess = "Cardio"
        elif "healthy" in fn or "control" in fn or "normal" in fn: guess = "Healthy"
        if guess:
            mask = (merged.index.isin(df.index))  # this isn't precise if indices overlap across files, but we'll approximate
            # safer approach: find rows where all columns except health_status equal df sample row - complicated; instead: set any Unknown row that came from same filename by recreating merged differently
            # Simpler: recreate merged by concatenating per-file with override applied
            pass
    # Rebuild merged with filename guess when file guess available
    new_frames = []
    for p, dfi in dfs:
        fn = os.path.basename(p).lower()
        guess = None
        if "liver" in fn or "hepatic" in fn: guess = "Liver"
        elif "diab" in fn or "diabetes" in fn: guess = "Diabetes"
        elif "obes" in fn or "obesity" in fn: guess = "Obesity"
        elif "cvd" in fn or "cardio" in fn or "hypert" in fn: guess = "Cardio"
        elif "healthy" in fn or "control" in fn or "normal" in fn: guess = "Healthy"
        dfi2 = dfi.copy()
        if guess:
            # Only set rows currently Unknown
            dfi2.loc[dfi2['health_status']=='Unknown', 'health_status'] = guess
        new_frames.append(dfi2)
    merged = pd.concat(new_frames, ignore_index=True, sort=False)
    merged['health_status'] = merged['health_status'].apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')
    print("After filename override, class counts:", merged['health_status'].value_counts().to_dict())

# After best-effort mapping, ensure we have at least one allowed-class row
if merged['health_status'].isin(ALLOWED_CLASSES).sum() == 0:
    raise SystemExit("No rows could be mapped to allowed classes (Cardio/Diabetes/Obesity/Liver/Healthy). Please check your CSVs or share a sample header + a few rows.")

# Controlled downsample/up/down balancing
# compute auto target if not provided (keeps runtime modest)
counts = merged['health_status'].value_counts().to_dict()
counts_arr = np.array([counts.get(a,0) for a in ALLOWED_CLASSES])
median_nonzero = int(np.median(counts_arr[counts_arr>0])) if np.any(counts_arr>0) else 200
auto_target = max(400, min(median_nonzero * 2, 2000))
target_per_class = args.target_per_class if args.target_per_class else auto_target
print("Using target_per_class:", target_per_class, "median_nonzero:", median_nonzero)

# Only keep rows for allowed classes for training pipeline
keep = merged[merged['health_status'].isin(ALLOWED_CLASSES)].copy()

# Downsample classes larger than target_per_class
downsamp_frames = []
for cls, grp in keep.groupby('health_status'):
    n = len(grp)
    if n > target_per_class:
        grp2 = grp.sample(n=target_per_class, random_state=SEED)
        print(f"Downsampled {cls}: {n} -> {target_per_class}")
    else:
        grp2 = grp.copy()
    downsamp_frames.append(grp2)
controlled = pd.concat(downsamp_frames, ignore_index=True, sort=False)
print("After controlled downsample counts:", controlled['health_status'].value_counts().to_dict())

# Select features (drop text/index-like)
drop_like = [c for c in controlled.columns if ('text' in c or 'note' in c or 'comment' in c or c.lower().startswith('id'))]
features = [c for c in controlled.columns if c != 'health_status' and c not in drop_like]
features = [c for c in features if not (controlled[c].dtype == object and controlled[c].nunique() > 0.6*len(controlled))]
if not features:
    raise SystemExit("No features detected after filtering. Aborting.")

# Numeric/categorical inference
numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(controlled[c])]
categorical_features = [c for c in features if c not in numeric_features]
for c in list(categorical_features):
    non_null = controlled[c].dropna()
    if non_null.shape[0] > 0:
        sample = non_null.astype(str).sample(min(50, non_null.shape[0]), random_state=SEED)
        if all(re.match(r"^-?\d+(\.\d+)?$", s.strip()) for s in sample):
            controlled[c] = pd.to_numeric(controlled[c], errors='coerce')
            numeric_features.append(c); categorical_features.remove(c)

for nf in numeric_features:
    controlled[nf] = pd.to_numeric(controlled[nf], errors='coerce')
for cf in categorical_features:
    controlled[cf] = controlled[cf].astype(object).where(controlled[cf].notna(), other="Unknown")
    controlled[cf] = controlled[cf].apply(lambda x: str(x).strip() if x is not None else "Unknown")

numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(controlled[c])]
categorical_features = [c for c in features if c not in numeric_features]

print("Final numeric features:", numeric_features)
print("Final categorical features:", categorical_features)

# Preprocessor
numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
ohe_kwargs = {'handle_unknown': 'ignore'}
try:
    ohe_kwargs['sparse_output'] = False
except Exception:
    try: ohe_kwargs['sparse'] = False
    except: pass
categorical_transformer = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), ('onehot', OneHotEncoder(**ohe_kwargs))])
transformers = []
if numeric_features: transformers.append(('num', numeric_transformer, numeric_features))
if categorical_features: transformers.append(('cat', categorical_transformer, categorical_features))
preprocessor = ColumnTransformer(transformers, remainder='drop')

train_df = controlled[controlled['health_status'].isin(ALLOWED_CLASSES)].copy()
X_raw = train_df[features].copy(); y_raw = train_df['health_status'].copy()
preprocessor.fit(X_raw)
X_proc = preprocessor.transform(X_raw)
if hasattr(X_proc, "toarray"):
    try: X_proc = X_proc.toarray()
    except: X_proc = np.asarray(X_proc)
else:
    X_proc = np.asarray(X_proc)

le = LabelEncoder(); le.fit(ALLOWED_CLASSES)
y_enc = le.transform(y_raw.apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown').values)

# Train/test split BEFORE resampling
X_train_raw, X_test, y_train_raw, y_test = train_test_split(X_proc, y_enc, test_size=0.2, random_state=SEED, stratify=y_enc)
print("Train/test shapes:", X_train_raw.shape, X_test.shape)
print("Train counts (before resampling):", Counter(y_train_raw))

# Build sampling strategy (train-side)
train_counts = Counter(y_train_raw)
sampling_strategy = {}
for idx, cls_name in enumerate(ALLOWED_CLASSES):
    n = train_counts.get(idx, 0)
    if n == 0: continue
    target_for_cls = min(target_per_class, int(n * args.max_upsample))
    if n < target_for_cls:
        sampling_strategy[idx] = target_for_cls
print("Sampling strategy (train-only):", {ALLOWED_CLASSES[k]: v for k,v in sampling_strategy.items()})

# Apply SMOTE (Borderline) if available, else bootstrap (train only)
X_train, y_train = None, None
if IMBLEARN_AVAILABLE and sampling_strategy:
    try:
        sm = BorderlineSMOTE(random_state=SEED, sampling_strategy=sampling_strategy, n_jobs=1)
        X_train, y_train = sm.fit_resample(X_train_raw, y_train_raw)
        print("After BorderlineSMOTE train counts:", Counter(y_train))
    except Exception as e:
        print("BorderlineSMOTE failed:", e)
        try:
            sm2 = SMOTE(random_state=SEED, sampling_strategy=sampling_strategy, n_jobs=1)
            X_train, y_train = sm2.fit_resample(X_train_raw, y_train_raw)
            print("After SMOTE train counts:", Counter(y_train))
        except Exception as e2:
            print("SMOTE also failed:", e2)
            X_train = None

if X_train is None:
    Xdf = pd.DataFrame(X_train_raw); Xdf['__y__'] = y_train_raw
    parts = []
    for cls_idx, grp in Xdf.groupby('__y__'):
        n = len(grp)
        target_for_cls = min(target_per_class, int(n * args.max_upsample))
        if n < target_for_cls:
            extra = grp.sample(n=target_for_cls - n, replace=True, random_state=SEED)
            grp2 = pd.concat([grp, extra], ignore_index=True)
            print(f"Bootstrap upsampled TRAIN {ALLOWED_CLASSES[int(cls_idx)]}: {n} -> {target_for_cls}")
        else:
            grp2 = grp.sample(n=min(n, target_for_cls), random_state=SEED) if n > target_for_cls else grp.copy()
        parts.append(grp2)
    updf = pd.concat(parts, ignore_index=True)
    y_train = updf['__y__'].astype(int).values
    X_train = updf.drop(columns='__y__').values
    print("After bootstrap train counts:", Counter(y_train))

print("Final train/test distribution:", Counter(y_train), Counter(y_test))

# create models3 dir
outdir = os.path.join(os.getcwd(), "models4")
os.makedirs(outdir, exist_ok=True)

results = {}
def eval_and_save(model, name):
    t0 = time.time()
    try:
        # Keras detection by attribute
        if TF_AVAILABLE and hasattr(model, "predict") and "keras" in str(type(model)).lower():
            # for MLP: 2D arrays; for CNN you'd reshape but we don't train CNN here for speed
            probs = model.predict(X_test, verbose=0)
            preds = probs.argmax(axis=1)
        else:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)
                preds = probs.argmax(axis=1)
            else:
                preds = model.predict(X_test)
                probs = None
        acc = accuracy_score(y_test, preds)
        _, _, f1_macro, _ = precision_recall_fscore_support(y_test, preds, average='macro', zero_division=0)
        results[name] = {"accuracy": float(acc), "f1_macro": float(f1_macro)}
        print(f"\n{name} -> acc: {acc:.4f}, macro-F1: {f1_macro:.4f} (eval {time.time()-t0:.1f}s)")
        print(classification_report(y_test, preds, target_names=ALLOWED_CLASSES, zero_division=0))
        print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    except Exception as e:
        print("Eval failed for", name, e)
    # save
    try:
        save_path = os.path.join(outdir, name.lower().replace(" ", "_") + (".keras" if (TF_AVAILABLE and hasattr(model, "predict") and "keras" in str(type(model)).lower()) else ".joblib"))
        if TF_AVAILABLE and hasattr(model, "predict") and "keras" in str(type(model)).lower():
            model.save(save_path, include_optimizer=False)
        else:
            joblib.dump(model, save_path)
        print("Saved", name, "->", save_path)
    except Exception as e:
        print("Save failed for", name, e)

# Train a compact set of models quickly
try:
    print("\nTraining ExtraTrees (n=100)...")
    et = ExtraTreesClassifier(n_estimators=100, random_state=SEED, n_jobs=2)
    et.fit(X_train, y_train)
    eval_and_save(et, "ExtraTrees")
except Exception:
    print("ExtraTrees failed:", traceback.format_exc())

try:
    print("\nTraining RandomForest (n=100, balanced_subsample)...")
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=2, class_weight='balanced_subsample')
    rf.fit(X_train, y_train)
    eval_and_save(rf, "RandomForest")
except Exception:
    print("RandomForest failed:", traceback.format_exc())

try:
    print("\nTraining HistGradientBoosting (fast defaults)...")
    hgb = HistGradientBoostingClassifier(max_iter=100, random_state=SEED)
    hgb.fit(X_train, y_train)
    eval_and_save(hgb, "HistGradientBoosting")
except Exception:
    print("HGB failed:", traceback.format_exc())

try:
    print("\nTraining Sklearn MLP (quick)...")
    hidden = (256,128) if not args.quick else (128,)
    mlp = MLPClassifier(hidden_layer_sizes=hidden, max_iter=100, batch_size=128, random_state=SEED, early_stopping=True)
    mlp.fit(X_train, y_train)
    eval_and_save(mlp, "SklearnMLP")
except Exception:
    print("Sklearn MLP failed:", traceback.format_exc())

# Optionally a tiny Keras MLP experiment (very fast)
if TF_AVAILABLE:
    try:
        print("\nTraining tiny Keras MLP (quick experiment)...")
        input_dim = X_train.shape[1]; n_classes = len(ALLOWED_CLASSES)
        model = keras.Sequential([
            keras.Input(shape=(input_dim,)),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.25),
            layers.Dense(64, activation='relu'),
            layers.Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train, y_train, validation_split=0.15, epochs=8, batch_size=128, verbose=2)
        eval_and_save(model, "KerasSmallMLP")
    except Exception:
        print("Keras experiment failed:", traceback.format_exc())

# Save preprocessors & summary
joblib.dump(preprocessor, os.path.join(outdir, "preprocessor.joblib"))
joblib.dump(le, os.path.join(outdir, "label_encoder.joblib"))
joblib.dump({'features': features, 'numeric_features': numeric_features, 'categorical_features': categorical_features},
            os.path.join(outdir, "feature_info.joblib"))
joblib.dump(results, os.path.join(outdir, "results_summary.joblib"))
print("\nArtifacts & models saved to", outdir)
print("Summary results:", results)

# Print key inputs
print("\n=== Key input features used ===")
for i, f in enumerate(features, 1):
    print(f"{i:03d}. {f}")

print("\nDone.")
