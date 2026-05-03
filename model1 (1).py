#!/usr/bin/env python3
"""
model1.py

Single-file training pipeline (final corrected):
- Robust CSV reading + harmonization
- Improved target detection (avoid sex/age as target; prefer disease-like columns or filename)
- Synthetic Healthy generation
- Preprocessing (imputer, scaler, one-hot) with runtime-safe kwargs for sklearn versions
- Balancing (SMOTE if available else bootstrap upsampling)
- Train & save models under model1/: RandomForest, LogisticRegression, (optional Keras: MLP, CNN, LSTM)
- Evaluate and print metrics; run prewritten sample inputs; save interpretability artifacts
- CPU-safe via --force-cpu
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")

import sys
import glob
import logging
import argparse
import traceback
import re
import inspect
import random
from collections import Counter

# deterministic-ish
RANDOM_STATE = 42
random.seed(RANDOM_STATE)

# core libs
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.inspection import permutation_importance
import joblib
import warnings

# optional libraries
IMBLEARN_AVAILABLE = True
try:
    from imblearn.over_sampling import SMOTE
except Exception:
    IMBLEARN_AVAILABLE = False

TF_AVAILABLE = True
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.random.set_seed(RANDOM_STATE)
except Exception:
    TF_AVAILABLE = False
    tf = None
    keras = None
    layers = None

# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger("model1")
logger.setLevel(logging.INFO)

# canonical classes
ALLOWED_CLASSES = ["Cardio", "Diabetes", "Obesity", "Liver", "Healthy"]

# synonyms for column harmonization
SYNONYM_MAP = {
    "age": ["age","patient_age","years","yrs","age_years"],
    "bmi": ["bmi","body_mass_index"],
    "weight": ["weight","wt","body_weight","kg"],
    "height": ["height","ht","cm","height_cm"],
    "glucose": ["glucose","blood_sugar","blood_glucose","glucose_mg_dl"],
    "hba1c": ["hba1c","a1c"],
    "cholesterol_total": ["cholesterol","cholesterol_total"],
    "hdl": ["hdl","hdl_cholesterol"],
    "ldl": ["ldl","ldl_cholesterol"],
    "ast": ["ast","sgot"],
    "alt": ["alt","sgpt"],
    "bilirubin": ["bilirubin"],
    "systolic_bp": ["systolic","systolic_bp","sbp"],
    "diastolic_bp": ["diastolic","diastolic_bp","dbp"],
    "smoker": ["smoker","smoking","smoker_flag","is_smoker"],
    "alcohol": ["alcohol","alcohol_level","hvyalcoholconsump"],
    "physical_activity": ["physical_activity","exercise","activity_level","exercise_frequency"],
    "sleep_hours": ["sleep","sleep_hours"],
    "sex": ["sex","gender","male_female","m_f"],
    "target": ["target","label","class","diagnosis","disease","health_status"]
}

def normalize_colname(col):
    col = str(col).lower().strip()
    col = re.sub(r"[^\w]+", "_", col)
    col = re.sub(r"__+", "_", col)
    return col.strip("_")

def build_reverse_synonym_map(smap):
    rev = {}
    for canon, variants in smap.items():
        for v in variants:
            rev[normalize_colname(v)] = canon
    return rev

REVERSE_MAP = build_reverse_synonym_map(SYNONYM_MAP)

def try_read_csv(path, encodings=("utf-8","latin-1","ISO-8859-1")):
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            logger.info(f"Loaded {os.path.basename(path)} with encoding={enc}, shape={df.shape}")
            return df
        except Exception as e:
            logger.debug(f"read_csv {path} with {enc} failed: {e}")
    logger.error(f"Could not read {path} with fallback encodings")
    return None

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

# Non-target and disease keyword lists to improve detection
_NON_TARGET_COLS = set(["sex","gender","age","patient_id","id","name","firstname","lastname","index","index_1"])
_DISEASE_KEYWORDS = ["diab","diabetes","diabetes_status","diabetes_012","diabetes_binary",
                     "liver","hepatic","obes","obesity","cardio","cvd","cardiovascular","heart","hypert","stroke","result","class","target","label"]

def detect_target_column(df):
    # 1) obvious names but avoid non-targets
    primary = [c for c in df.columns if c in ("health_status","health","target","label","diagnosis","disease","class")]
    for c in primary:
        if normalize_colname(c) not in _NON_TARGET_COLS:
            return c

    # 2) prefer columns containing disease keywords
    for c in df.columns:
        nc = normalize_colname(c)
        if nc in _NON_TARGET_COLS:
            continue
        for kw in _DISEASE_KEYWORDS:
            if kw in nc:
                return c

    # 3) heuristic: small unique set numeric/binary-like but not non-targets
    for c in df.columns:
        nc = normalize_colname(c)
        if nc in _NON_TARGET_COLS:
            continue
        vals = df[c].dropna().unique()[:20]
        if len(vals) == 0:
            continue
        try:
            numeric_vals = [float(v) for v in vals]
            if 1 < len(set(numeric_vals)) <= 4:
                return c
        except Exception:
            if len(set(vals)) <= 6:
                return c
    return None

def detect_health_label_from_file(filename):
    fn = filename.lower()
    if "liver" in fn or "hepatic" in fn: return "Liver"
    if "diabetes" in fn or "diabetic" in fn or "diab" in fn: return "Diabetes"
    if "obesity" in fn or "obese" in fn or "bmi" in fn: return "Obesity"
    if "cardio" in fn or "cvd" in fn or "cardiovascular" in fn or "hypert" in fn or "bp" in fn or "cvd dataset" in fn: return "Cardio"
    if "healthy" in fn or "control" in fn or "normal" in fn: return "Healthy"
    return None

def map_target_value_to_allowed(s, source_filename=None):
    if pd.isna(s):
        return "Unknown"
    st = str(s).strip().lower()
    if source_filename:
        fn = str(source_filename).lower()
        if "liver" in fn or "hepatic" in fn:
            if st in ("1","1.0","yes","positive","y","true"):
                return "Liver"
            if st in ("0","0.0","no","negative","n","false","2","2.0"):
                return "Healthy"
        if "diab" in fn or "diabetes" in fn:
            if st in ("1","1.0","yes","positive","y","true"):
                return "Diabetes"
            if st in ("0","0.0","no","negative","n","false","2","2.0"):
                return "Healthy"
        if "obes" in fn or "obesity" in fn:
            if st in ("1","1.0","yes","positive","y","true"):
                return "Obesity"
            if st in ("0","0.0","no","negative","n","false","2","2.0"):
                return "Healthy"
        if "cvd" in fn or "cardio" in fn or "cardiovascular" in fn:
            if st in ("1","1.0","yes","positive","y","true"):
                return "Cardio"
            if st in ("0","0.0","no","negative","n","false","2","2.0"):
                return "Healthy"
    # general fallbacks
    if st in ("0","0.0","no","negative","healthy","normal","control","2","2.0"):
        return "Healthy"
    if "diab" in st or "diabetes" in st or st in ("1","1.0","yes","positive"):
        return "Diabetes"
    if "liver" in st or "hepatic" in st:
        return "Liver"
    if "obes" in st or "obesity" in st or "obese" in st:
        return "Obesity"
    if "cardio" in st or "cvd" in st or "heart" in st or "hypert" in st:
        return "Cardio"
    for allowed in ALLOWED_CLASSES:
        if allowed.lower() in st:
            return allowed
    return "Unknown"

def find_csv_files():
    paths = []
    for base in (os.getcwd(), "/mnt/data"):
        try:
            for p in glob.glob(os.path.join(base, "*.csv")):
                if os.path.isfile(p):
                    paths.append(p)
        except Exception:
            continue
    paths = sorted(set(paths))
    logger.info(f"Discovered CSV files: {[os.path.basename(p) for p in paths]}")
    return paths

def load_and_harmonize(csv_files):
    datasets = []
    for f in csv_files:
        try:
            df = try_read_csv(f)
            if df is None:
                continue
            df = map_columns(df)
            df = df.reset_index(drop=True)
            target_col = detect_target_column(df)
            logger.info(f"File {os.path.basename(f)}: detected target column -> {target_col}")
            # if detected target looks like non-target (sex/age), ignore it
            if target_col and normalize_colname(target_col) in _NON_TARGET_COLS:
                logger.info(f"Detected target '{target_col}' appears to be non-target; ignoring and trying keyword/filename.")
                target_col = None

            if target_col:
                try:
                    df['health_status'] = df[target_col].apply(lambda s: map_target_value_to_allowed(s, source_filename=f))
                    if target_col in df.columns:
                        df = df.drop(columns=[target_col])
                    # if mapping produced mostly Unknown, treat as failure and fallback
                    unknown_ratio = (df['health_status'].isin(['Unknown'])).mean()
                    if unknown_ratio > 0.6:
                        logger.info(f"Mapping from column {target_col} produced {unknown_ratio:.2%} Unknown values; falling back to keyword/filename detection.")
                        target_col = None
                except Exception:
                    logger.exception(f"Mapping target failed for {f}")
                    df['health_status'] = 'Unknown'

            if not target_col:
                # try keyword column
                found = None
                for c in df.columns:
                    nc = normalize_colname(c)
                    if nc in _NON_TARGET_COLS:
                        continue
                    for kw in _DISEASE_KEYWORDS:
                        if kw in nc:
                            found = c
                            break
                    if found:
                        break
                if found:
                    logger.info(f"Using column {found} (keyword match) as target for {os.path.basename(f)}")
                    try:
                        df['health_status'] = df[found].apply(lambda s: map_target_value_to_allowed(s, source_filename=f))
                        if found in df.columns:
                            df = df.drop(columns=[found])
                    except Exception:
                        df['health_status'] = detect_health_label_from_file(os.path.basename(f)) or 'Unknown'
                else:
                    guessed = detect_health_label_from_file(os.path.basename(f))
                    if guessed:
                        logger.info(f"No explicit target column; labeling all rows in {os.path.basename(f)} as '{guessed}' from filename.")
                        df['health_status'] = guessed
                    else:
                        df['health_status'] = 'Unknown'

            datasets.append((f, df))
            logger.info(f"Harmonized {os.path.basename(f)} -> {df.shape}, class counts: {df['health_status'].value_counts().to_dict()}")
        except Exception:
            logger.error(f"Failed to load {f}: {traceback.format_exc()}")
    return datasets

# small utils
def is_keras_model(obj):
    return TF_AVAILABLE and (tf is not None) and isinstance(obj, tf.keras.Model)

def evaluate_model(name, model, X_test, y_test, labels=None):
    try:
        if is_keras_model(model):
            y_proba = model.predict(X_test, verbose=0)
            if y_proba.ndim == 1 or (y_proba.ndim == 2 and y_proba.shape[1] == 1):
                y_pred = (y_proba > 0.5).astype(int).ravel()
            else:
                y_pred = np.argmax(y_proba, axis=1)
        else:
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)
                y_pred = np.argmax(y_proba, axis=1)
            else:
                y_proba = None
                y_pred = model.predict(X_test)
    except Exception as e:
        logger.error(f"Prediction error for {name}: {e}")
        raise
    acc = accuracy_score(y_test, y_pred)
    try:
        _, _, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
    except Exception:
        f1_macro = 0.0
    report = classification_report(y_test, y_pred, target_names=labels, zero_division=0) if labels is not None else classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"=== {name} === Accuracy: {acc:.4f}, Macro F1: {f1_macro:.4f}")
    logger.info("Classification report:\n" + report)
    logger.info("Confusion matrix:\n" + str(cm))
    return {"name": name, "accuracy": acc, "macro_f1": f1_macro, "report": report, "cm": cm}

# Keras model builders (if TF available)
def build_mlp(input_dim, n_classes):
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(256, activation='relu')(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

def build_cnn_1d(input_dim, n_classes):
    inp = keras.Input(shape=(input_dim,1))
    x = layers.Conv1D(64, 3, activation='relu', padding='same')(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(32, 3, activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

def build_lstm(input_dim, n_classes):
    inp = keras.Input(shape=(input_dim,1))
    x = layers.LSTM(64, return_sequences=False)(inp)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

# gradient × input style attribution (simple) — used for Keras
def compute_gradient_attributions(keras_model, X, baseline=None):
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow not available")
    if baseline is None:
        baseline = np.zeros_like(X)
    X = X.astype(np.float32)
    baseline = baseline.astype(np.float32)
    attributions = []
    batch = 64
    for i in range(0, X.shape[0], batch):
        xb = X[i:i+batch]
        xb_tf = tf.convert_to_tensor(xb)
        with tf.GradientTape() as tape:
            tape.watch(xb_tf)
            preds = keras_model(xb_tf)
            top_scores = tf.reduce_max(preds, axis=1)
        grads = tape.gradient(top_scores, xb_tf).numpy()
        attr = grads * (xb - baseline[i:i+batch])
        attributions.append(attr)
    return np.vstack(attributions)

def main(args):
    # local copy for imblearn availability so we can reassign safely
    imblearn_available = IMBLEARN_AVAILABLE

    if args.force_cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        logger.info("Forcing CPU-only operation (CUDA_VISIBLE_DEVICES='')")

    csv_files = find_csv_files()
    datasets = load_and_harmonize(csv_files) if csv_files else []
    if not datasets and not os.path.exists('model1'):
        logger.error("No datasets and no existing model1 artifacts -> nothing to do.")
        return

    merged = pd.concat([df for _, df in datasets], ignore_index=True, sort=False) if datasets else pd.DataFrame()

    # drop index-like columns
    for c in ['unnamed_0','unnamed','index','id']:
        if c in merged.columns:
            merged = merged.drop(columns=[c], errors='ignore')

    # coerce some common numeric columns
    common_num = ['age','bmi','weight','height','glucose','hba1c','systolic_bp','diastolic_bp','cholesterol_total','hdl','ldl','ast','alt','bilirubin']
    for nm in common_num:
        if nm in merged.columns and not pd.api.types.is_numeric_dtype(merged[nm]):
            merged[nm] = pd.to_numeric(merged[nm], errors='coerce')

    if 'health_status' not in merged.columns:
        merged['health_status'] = 'Unknown'
    merged['health_status'] = merged['health_status'].astype(str).apply(lambda x: x.title() if pd.notna(x) else 'Unknown')
    merged['health_status'] = merged['health_status'].apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')

    logger.info("Class counts before synth: " + str(merged['health_status'].value_counts().to_dict()))

    # synthetic Healthy rows to reduce imbalance
    if not merged.empty:
        counts = merged['health_status'].value_counts().to_dict()
        non_healthy_counts = [v for k,v in counts.items() if k in ALLOWED_CLASSES and k!='Healthy']
        median_count = int(np.median(non_healthy_counts)) if non_healthy_counts else 300
        synth_count = max(300, median_count)
    else:
        synth_count = 300

    numeric_cols = merged.select_dtypes(include=[np.number]).columns.tolist() if not merged.empty else []
    numeric_stats = {}
    for col in numeric_cols:
        s = merged[col].dropna().astype(float)
        numeric_stats[col] = {'mean': float(s.mean()) if len(s)>0 else 0.0, 'std': float(s.std(ddof=0)) if len(s)>0 else 1.0}

    synth_rows = []
    for _ in range(synth_count):
        r = {}
        for col, st in numeric_stats.items():
            mu, sd = st['mean'], max(st['std'], 1e-3)
            r[col] = float(np.clip(np.random.normal(mu, sd), mu-4*sd, mu+4*sd))
        r['health_status'] = 'Healthy'
        synth_rows.append(r)
    if synth_rows:
        merged = pd.concat([merged, pd.DataFrame(synth_rows)], ignore_index=True, sort=False)
        logger.info("After adding synthetic Healthy rows: " + str(merged['health_status'].value_counts().to_dict()))

    # filter out free-text-like columns
    drop_like = [c for c in merged.columns if ('text' in c or 'note' in c or 'comment' in c or 'desc' in c)]
    features = [c for c in merged.columns if c != 'health_status' and c not in drop_like]
    if not features:
        logger.error("No features detected after filtering. Exiting.")
        return

    # detect numeric/categorical features
    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(merged[c])]
    categorical_features = [c for c in features if c not in numeric_features]

    # convert numeric-looking categorical strings
    for c in list(categorical_features):
        non_null = merged[c].dropna()
        if non_null.shape[0] > 0:
            sample = non_null.astype(str).sample(min(50, non_null.shape[0]), random_state=RANDOM_STATE)
            if all(re.match(r"^-?\d+(\.\d+)?$", s.strip()) for s in sample):
                merged[c] = pd.to_numeric(merged[c], errors='coerce')
                numeric_features.append(c)
                categorical_features.remove(c)

    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(merged[c])]
    categorical_features = [c for c in features if c not in numeric_features]

    logger.info(f'Numeric features ({len(numeric_features)}): {numeric_features}')
    logger.info(f'Categorical features ({len(categorical_features)}): {categorical_features}')

    # build preprocess pipelines
    numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])

    # Build Safe categorical imputer kwargs depending on sklearn version
    cat_imputer_kwargs = {'strategy': 'constant', 'fill_value': 'Unknown'}
    sig = inspect.signature(SimpleImputer.__init__)
    if 'keep_empty_features' in sig.parameters:
        cat_imputer_kwargs['keep_empty_features'] = True
    elif 'keep_empty_feature' in sig.parameters:
        cat_imputer_kwargs['keep_empty_feature'] = True

    # Build OneHotEncoder kwargs robustly
    ohe_kwargs = {'handle_unknown': 'ignore'}
    ohe_sig = inspect.signature(OneHotEncoder.__init__)
    if 'sparse_output' in ohe_sig.parameters:
        ohe_kwargs['sparse_output'] = False
    elif 'sparse' in ohe_sig.parameters:
        ohe_kwargs['sparse'] = False

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(**cat_imputer_kwargs)),
        ('onehot', OneHotEncoder(**ohe_kwargs))
    ])

    transformers = []
    if numeric_features:
        transformers.append(('num', numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(('cat', categorical_transformer, categorical_features))

    preprocessor = ColumnTransformer(transformers, remainder='drop', sparse_threshold=0)

    # prepare training data
    train_df = merged[merged['health_status'].isin(ALLOWED_CLASSES)].copy()
    if train_df.shape[0] == 0:
        logger.error("No rows for allowed classes found after harmonization. Cannot train.")
        return

    counts = train_df['health_status'].value_counts()
    target_n = int(counts.median()) if len(counts)>0 else 200
    target_n = max(target_n, 200)
    balanced_parts = []
    for cls, grp in train_df.groupby('health_status'):
        if len(grp) > target_n:
            down = grp.sample(n=target_n, random_state=RANDOM_STATE)
            balanced_parts.append(down)
        else:
            balanced_parts.append(grp)
    data_pre = pd.concat(balanced_parts, ignore_index=True, sort=False)

    X_raw = data_pre[features].copy()
    y_raw = data_pre['health_status'].copy()

    # fit preprocessor & transform
    preprocessor.fit(X_raw)
    X_proc = preprocessor.transform(X_raw)
    try:
        if hasattr(X_proc, "toarray"):
            X_proc = X_proc.toarray()
    except Exception:
        pass
    X_proc = np.asarray(X_proc)

    # label encoding using ALLOWED_CLASSES ordering
    le = LabelEncoder()
    le.fit(ALLOWED_CLASSES)
    y_mapped = y_raw.apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')
    y_enc = le.transform(y_mapped.values)

    # balancing with SMOTE or bootstrap upsampling
    X_bal, y_bal = None, None
    if imblearn_available:
        try:
            counts_enc = Counter(y_enc)
            up_target = max(target_n, max(counts_enc.values()))
            sampling_strategy = {cls: up_target for cls,cnt in counts_enc.items() if cnt < up_target}
            if sampling_strategy:
                sm = SMOTE(random_state=RANDOM_STATE, sampling_strategy=sampling_strategy, n_jobs=1)
                X_bal, y_bal = sm.fit_resample(X_proc, y_enc)
            else:
                X_bal, y_bal = X_proc.copy(), y_enc.copy()
        except Exception as e:
            logger.warning(f"SMOTE failed: {e}")
            imblearn_available = False

    if not imblearn_available:
        Xdf = pd.DataFrame(X_proc)
        Xdf['__y__'] = y_enc
        parts = []
        for cls, grp in Xdf.groupby('__y__'):
            if len(grp) < target_n:
                extra = grp.sample(n=target_n - len(grp), replace=True, random_state=RANDOM_STATE)
                grp = pd.concat([grp, extra], ignore_index=True)
            else:
                if len(grp) > target_n:
                    grp = grp.sample(n=target_n, random_state=RANDOM_STATE)
            parts.append(grp)
        updf = pd.concat(parts, ignore_index=True)
        y_bal = updf['__y__'].astype(int).values
        X_bal = updf.drop(columns='__y__').values

    logger.info('Final class counts after balancing: ' + str({le.inverse_transform([k])[0]: int(v) for k,v in Counter(y_bal).items()}))

    X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.2, random_state=RANDOM_STATE, stratify=y_bal)
    logger.info(f'Train shape: {X_train.shape}, Test shape: {X_test.shape}')

    artifact_dir = 'model1'
    os.makedirs(artifact_dir, exist_ok=True)

    results = {}

    # sklearn models
    try:
        rf = RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1)
        rf.fit(X_train, y_train)
        results['RandomForest'] = evaluate_model('RandomForest', rf, X_test, y_test, labels=list(le.classes_))
        joblib.dump(rf, os.path.join(artifact_dir, 'random_forest.joblib'))
        try:
            perm = permutation_importance(rf, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE, n_jobs=1)
            joblib.dump({'features': features, 'perm_importance': perm}, os.path.join(artifact_dir, 'rf_perm_and_features.joblib'))
        except Exception as e:
            logger.warning(f"Permutation importance for RF failed: {e}")
    except Exception as e:
        logger.error(f"RandomForest failed: {e}\n{traceback.format_exc()}")

    try:
        lr = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        lr.fit(X_train, y_train)
        results['LogisticRegression'] = evaluate_model('LogisticRegression', lr, X_test, y_test, labels=list(le.classes_))
        joblib.dump(lr, os.path.join(artifact_dir, 'logistic_regression.joblib'))
        try:
            perm_lr = permutation_importance(lr, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE, n_jobs=1)
            joblib.dump({'features': features, 'perm_importance': perm_lr}, os.path.join(artifact_dir, 'lr_perm_and_features.joblib'))
        except Exception as e:
            logger.warning(f"Permutation importance for LR failed: {e}")
    except Exception as e:
        logger.error(f"LogisticRegression failed: {e}\n{traceback.format_exc()}")

    # Keras models (optional)
    if TF_AVAILABLE:
        try:
            n_classes = len(le.classes_)
            input_dim = X_train.shape[1]

            def save_keras_model(m, name):
                p = os.path.join(artifact_dir, name)
                try:
                    m.save(p, include_optimizer=False)
                    logger.info(f"Saved Keras model -> {p}")
                except Exception:
                    try:
                        m_json = m.to_json()
                        with open(p + ".json", "w") as f:
                            f.write(m_json)
                        m.save_weights(p + ".weights.h5")
                        logger.info(f"Saved Keras model (json+weights) -> {p}.json & {p}.weights.h5")
                    except Exception as ee:
                        logger.warning(f"Failed to save Keras model {name}: {ee}")

            # MLP
            mlp = build_mlp(input_dim, n_classes)
            mlp.fit(X_train, y_train, validation_split=0.12, epochs=args.epochs, batch_size=64, verbose=2)
            results['MLP'] = evaluate_model('MLP', mlp, X_test, y_test, labels=list(le.classes_))
            save_keras_model(mlp, 'keras_mlp')

            # CNN 1D
            X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            X_test_cnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
            cnn = build_cnn_1d(input_dim, n_classes)
            cnn.fit(X_train_cnn, y_train, validation_split=0.12, epochs=max(6, args.epochs//2), batch_size=64, verbose=2)
            results['CNN_1D'] = evaluate_model('CNN_1D', cnn, X_test_cnn, y_test, labels=list(le.classes_))
            save_keras_model(cnn, 'keras_cnn1d')

            # LSTM
            lstm = build_lstm(input_dim, n_classes)
            lstm.fit(X_train_cnn, y_train, validation_split=0.12, epochs=max(6, args.epochs//2), batch_size=64, verbose=2)
            results['LSTM'] = evaluate_model('LSTM', lstm, X_test_cnn, y_test, labels=list(le.classes_))
            save_keras_model(lstm, 'keras_lstm')

            # Gradient attributions for a subset
            try:
                subset = X_test[:min(200, X_test.shape[0])]
                baseline = np.zeros_like(subset)
                grad_attrs = {}
                for model_obj, name in ((mlp, 'MLP'), (cnn, 'CNN_1D'), (lstm, 'LSTM')):
                    try:
                        inp = subset if name=='MLP' else subset.reshape((subset.shape[0], subset.shape[1], 1))
                        base = baseline if name=='MLP' else baseline.reshape((baseline.shape[0], baseline.shape[1], 1))
                        flat_inp = inp.reshape((inp.shape[0], -1))
                        attrs = compute_gradient_attributions(model_obj, flat_inp, baseline=base.reshape((base.shape[0], -1)))
                        mean_abs = np.mean(np.abs(attrs), axis=0)
                        grad_attrs[name] = mean_abs.tolist()
                    except Exception as e:
                        logger.warning(f"Grad attr failed for {name}: {e}")
                joblib.dump({'features': features, 'grad_attrs': grad_attrs}, os.path.join(artifact_dir, 'keras_gradient_attributions.joblib'))
            except Exception as e:
                logger.warning(f"Computing gradient attributions failed: {e}")

        except Exception as e:
            logger.error(f"Keras training failed: {e}\n{traceback.format_exc()}")
    else:
        logger.warning("TensorFlow not available; Keras models skipped.")

    # save preprocessing artifacts
    try:
        joblib.dump(preprocessor, os.path.join(artifact_dir, 'preprocessor.joblib'))
        joblib.dump(le, os.path.join(artifact_dir, 'label_encoder.joblib'))
        joblib.dump({'features': features, 'numeric_features': numeric_features, 'categorical_features': categorical_features}, os.path.join(artifact_dir, 'feature_info.joblib'))
        logger.info("Saved preprocessing artifacts to model1/")
    except Exception as e:
        logger.warning(f"Failed to save preprocessing artifacts: {e}")

    # summary
    logger.info("=== Training summary ===")
    for k,v in results.items():
        logger.info(f"{k}: acc={v.get('accuracy',0):.4f}, macro_f1={v.get('macro_f1',0):.4f}")

    # sample profiles (one per canonical class)
    def make_profile(cls):
        prof = {}
        for nf in numeric_features:
            prof[nf] = float(np.nan)
        for cf in categorical_features:
            prof[cf] = "Unknown"
        if 'age' in numeric_features:
            prof['age'] = 30 if cls=='Healthy' else (60 if cls in ('Liver','Cardio','Diabetes') else 45)
        if 'bmi' in numeric_features:
            prof['bmi'] = 22.0 if cls=='Healthy' else (32.0 if cls=='Obesity' else 27.0)
        if 'glucose' in numeric_features:
            prof['glucose'] = 90.0 if cls=='Healthy' else (180.0 if cls=='Diabetes' else 110.0)
        prof['expected'] = cls
        return prof

    sample_profiles = [make_profile(c) for c in ALLOWED_CLASSES]

    # run saved models on examples
    def run_saved_models_on_examples(example_profiles, artifact_dir='model1'):
        logger.info("Running saved models on sample profiles...")
        preprocessor_path = os.path.join(artifact_dir, 'preprocessor.joblib')
        labelenc_path = os.path.join(artifact_dir, 'label_encoder.joblib')
        featureinfo_path = os.path.join(artifact_dir, 'feature_info.joblib')
        if not (os.path.exists(preprocessor_path) and os.path.exists(labelenc_path) and os.path.exists(featureinfo_path)):
            logger.error("Missing artifacts; cannot run examples.")
            return
        preprocessor = joblib.load(preprocessor_path)
        le = joblib.load(labelenc_path)
        feature_info = joblib.load(featureinfo_path)
        features = feature_info.get('features', [])
        numeric_features_local = feature_info.get('numeric_features', []) or []
        categorical_features_local = feature_info.get('categorical_features', []) or []
        class_names = list(le.classes_)

        # load models
        models = {}
        rf_path = os.path.join(artifact_dir, 'random_forest.joblib')
        lr_path = os.path.join(artifact_dir, 'logistic_regression.joblib')
        if os.path.exists(rf_path):
            try:
                models['RandomForest'] = joblib.load(rf_path)
            except Exception as e:
                logger.warning(f"Failed loading RF: {e}")
        if os.path.exists(lr_path):
            try:
                models['LogisticRegression'] = joblib.load(lr_path)
            except Exception as e:
                logger.warning(f"Failed loading LR: {e}")
        if TF_AVAILABLE:
            for name in ('keras_mlp','keras_cnn1d','keras_lstm'):
                p = os.path.join(artifact_dir, name)
                if os.path.exists(p):
                    try:
                        models[name] = keras.models.load_model(p)
                    except Exception:
                        try:
                            models[name] = keras.models.load_model(p + ".keras")
                        except Exception:
                            logger.warning(f"Failed loading Keras model {name}")

        if not models:
            logger.error("No models found to run.")
            return

        ex_df = pd.DataFrame(example_profiles).copy()
        if 'expected' not in ex_df.columns:
            ex_df['expected'] = None

        for col in features:
            if col not in ex_df.columns:
                ex_df[col] = np.nan
        ex_df = ex_df[features + ['expected']] if 'expected' not in features else ex_df[features]

        for nf in numeric_features_local:
            if nf in ex_df.columns:
                ex_df[nf] = pd.to_numeric(ex_df[nf], errors='coerce')
        for cf in categorical_features_local:
            if cf in ex_df.columns:
                ex_df[cf] = ex_df[cf].astype(str).where(ex_df[cf].notna(), other="Unknown")
        for col in ex_df.columns:
            if ex_df[col].dtype == object:
                ex_df[col] = ex_df[col].fillna("Unknown").astype(str)

        try:
            X_ex = preprocessor.transform(ex_df[features])
            if hasattr(X_ex, "toarray"):
                X_ex = X_ex.toarray()
            X_ex = np.asarray(X_ex)
        except Exception as e:
            logger.error(f"Preprocessor.transform failed: {e}\n{traceback.format_exc()}")
            return

        def format_probs(probs_row):
            probs = np.asarray(probs_row).reshape(-1)
            return sorted([(class_names[i], float(probs[i])) for i in range(len(probs))], key=lambda x: x[1], reverse=True)

        for mname, mdl in models.items():
            print("\n" + "="*60)
            print(f"MODEL: {mname}")
            print("="*60)
            for i in range(X_ex.shape[0]):
                print(f"\nExample #{i+1} (expected={example_profiles[i].get('expected')})")
                for k,v in example_profiles[i].items():
                    if k in features or k=='expected':
                        print(f"  {k}: {v}")
                try:
                    if TF_AVAILABLE and isinstance(mdl, tf.keras.Model):
                        if mname in ('keras_cnn1d','keras_lstm'):
                            inp = X_ex[i].reshape((1, X_ex.shape[1], 1))
                        else:
                            inp = X_ex[i].reshape((1, X_ex.shape[1]))
                        probs = mdl.predict(inp, verbose=0)
                        if probs.ndim == 1:
                            probs = np.vstack([1-probs, probs]).T
                        preds_idx = int(np.argmax(probs, axis=1)[0])
                        formatted = format_probs(probs[0])
                    else:
                        if hasattr(mdl, "predict_proba"):
                            probs = mdl.predict_proba(X_ex[i].reshape(1, -1))
                            preds_idx = int(np.argmax(probs, axis=1)[0])
                            formatted = format_probs(probs[0])
                        else:
                            pred = mdl.predict(X_ex[i].reshape(1, -1))
                            preds_idx = int(pred[0])
                            formatted = [(class_names[preds_idx], 1.0)]
                    pred_label = class_names[preds_idx] if 0 <= preds_idx < len(class_names) else str(preds_idx)
                    print(f"  Predicted label: {pred_label}")
                    print("  Probabilities:")
                    for lab, p in formatted[:5]:
                        print(f"    {lab:12s}: {p*100:6.2f}%")
                except Exception as e:
                    logger.error(f"Prediction failed for model {mname}: {e}")

        # interpretability summaries
        print("\n\n=== Interpretability summary (if artifacts exist) ===")
        rf_perm_path = os.path.join(artifact_dir, 'rf_perm_and_features.joblib')
        if os.path.exists(rf_perm_path):
            try:
                obj = joblib.load(rf_perm_path)
                feats = obj['features']
                perm = obj['perm_importance']
                importances = perm.importances_mean
                top_idx = np.argsort(importances)[::-1][:10]
                print("\nRandomForest - top permutation importances:")
                for idx in top_idx:
                    print(f"  {feats[idx]:25s}: {importances[idx]:.6f}")
            except Exception as e:
                logger.warning(f"Failed reading RF permutation importance: {e}")

                grad_attr_path = os.path.join(artifact_dir, 'keras_gradient_attributions.joblib')
        if os.path.exists(grad_attr_path):
            try:
                obj = joblib.load(grad_attr_path)
                feats = obj['features']
                grad_attrs = obj['grad_attrs']
                for model_name, arr in grad_attrs.items():
                    arr = np.array(arr)
                    top_idx = np.argsort(np.abs(arr))[::-1][:10]
                    print(f"\nKeras {model_name} - top average abs gradient attributions:")
                    for idx in top_idx:
                        print(f"  {feats[idx]:25s}: {arr[idx]:.6f}")
            except Exception as e:
                logger.warning(f"Failed reading Keras gradient attributions: {e}")

    # End of run_saved_models_on_examples

    run_saved_models_on_examples(sample_profiles, artifact_dir=artifact_dir)
    logger.info("Pipeline finished. Artifacts (models, preprocessors, interpretability) are in ./model1/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multiple models on harmonized medical CSVs and save artifacts to ./model1/")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU-only TF (set CUDA_VISIBLE_DEVICES='')")
    parser.add_argument("--epochs", type=int, default=12, help="Epochs for MLP (Keras).")
    args = parser.parse_args()
    main(args)
