#!/usr/bin/env python3
"""
train_models_model2_fixed.py

Fixed version: ensures categorical columns are cast to string (no mixed types)
and numeric columns coerced to numbers before fitting ColumnTransformer.

Everything else is same as the previous train_models_model2.py:
- Controlled downsampling, then SMOTE/bootstrap upsampling
- Trains several sklearn models and optional Keras models
- Saves artifacts into models2/
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse, runpy, traceback, logging, math
parser = argparse.ArgumentParser()
parser.add_argument("--force-cpu", action="store_true", help="force CPU (set CUDA_VISIBLE_DEVICES='')")
parser.add_argument("--epochs-keras", type=int, default=60, help="max epochs for keras nets")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--target-per-class", type=int, default=20000, help="desired number of samples per class after balancing (default 20000)")
parser.add_argument("--min-per-class", type=int, default=200, help="minimum number of samples allowed per class before warning")
args = parser.parse_args()
if args.force_cpu:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np, pandas as pd, random
np.random.seed(args.seed); random.seed(args.seed)

# Try to reuse helpers from model.py if available
MODEL_HELPER = None
try:
    helper = runpy.run_path("model.py")
    MODEL_HELPER = helper
except Exception:
    MODEL_HELPER = None

# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_models_model2_fixed")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import joblib

# optional imblearn.SMOTE
try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except Exception:
    SMOTE = None
    IMBLEARN_AVAILABLE = False

# optional TF/Keras
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except Exception:
    tf = None
    keras = None
    layers = None
    TF_AVAILABLE = False

ALLOWED_CLASSES = MODEL_HELPER.get("ALLOWED_CLASSES") if MODEL_HELPER and "ALLOWED_CLASSES" in MODEL_HELPER else ["Cardio","Diabetes","Obesity","Liver","Healthy"]

def try_read_csv(path):
    for e in ("utf-8","latin-1","ISO-8859-1"):
        try:
            return pd.read_csv(path, encoding=e, low_memory=False)
        except Exception:
            continue
    raise IOError(f"Could not read CSV: {path}")

# --- Load CSVs ---
csvs = sorted([f for f in os.listdir(os.getcwd()) if f.lower().endswith(".csv")])
logger.info("Found CSVs: %s", csvs)
if not csvs:
    raise SystemExit("No CSV files found. Place your CSVs in current directory and retry.")

dfs = []
for f in csvs:
    try:
        df = try_read_csv(f)
        # map columns using uploaded model.py helpers if available
        if MODEL_HELPER and "map_columns" in MODEL_HELPER:
            df = MODEL_HELPER["map_columns"](df)
        # detect and map target column
        tcol = None
        if MODEL_HELPER and "detect_target_column" in MODEL_HELPER:
            tcol = MODEL_HELPER["detect_target_column"](df)
        if tcol:
            if MODEL_HELPER and "map_target_value_to_allowed" in MODEL_HELPER:
                df['health_status'] = df[tcol].apply(lambda s: MODEL_HELPER["map_target_value_to_allowed"](s, source_filename=f))
            else:
                df['health_status'] = df[tcol].astype(str)
            df = df.drop(columns=[tcol], errors='ignore')
        else:
            fn = f.lower()
            guess = None
            if "liver" in fn or "hepatic" in fn: guess = "Liver"
            if "diab" in fn or "diabetes" in fn: guess = "Diabetes"
            if "obes" in fn or "obesity" in fn: guess = "Obesity"
            if "cvd" in fn or "cardio" in fn: guess = "Cardio"
            df['health_status'] = guess if guess else "Unknown"
        dfs.append(df)
        logger.info("Loaded %s shape=%s classes=%s", f, df.shape, df['health_status'].value_counts().to_dict())
    except Exception as e:
        logger.warning("Failed to load %s: %s", f, e)

merged = pd.concat(dfs, ignore_index=True, sort=False)
# coerce common numeric columns (safe)
common_num = ['age','bmi','weight','height','glucose','hba1c','systolic_bp','diastolic_bp']
for nm in common_num:
    if nm in merged.columns:
        merged[nm] = pd.to_numeric(merged[nm], errors='coerce')

# Normalize labels to canonical classes
merged['health_status'] = merged['health_status'].astype(str).apply(lambda x: str(x).title())
merged['health_status'] = merged['health_status'].apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')

logger.info("Class counts after initial mapping: %s", merged['health_status'].value_counts().to_dict())

# Ensure no allowed class is completely missing - warn if so
missing_allowed = [c for c in ALLOWED_CLASSES if merged['health_status'].tolist().count(c) == 0]
if missing_allowed:
    logger.warning("The following allowed classes have 0 rows in your merged data: %s", missing_allowed)

# Create modest synthetic 'Healthy' rows only if there are NO healthy rows at all
if merged['health_status'].value_counts().get('Healthy', 0) == 0:
    numeric_cols = merged.select_dtypes(include=[float,int]).columns.tolist()
    logger.info("No Healthy rows found; creating small synthetic Healthy sample using numeric column stats.")
    numeric_stats = {}
    for c in numeric_cols:
        s = merged[c].dropna().astype(float)
        numeric_stats[c] = {'mean': float(s.mean()) if len(s)>0 else 0.0, 'std': float(s.std(ddof=0)) if len(s)>0 else 1.0}
    synth_rows = []
    synth_count = min(300, max(50, int(len(merged)*0.05)))
    for _ in range(synth_count):
        r = {}
        for c,st in numeric_stats.items():
            mu,sd = st['mean'], max(st['std'],1e-3)
            r[c] = float(np.clip(np.random.normal(mu,sd), mu-4*sd, mu+4*sd))
        r['health_status'] = 'Healthy'
        synth_rows.append(r)
    if synth_rows:
        merged = pd.concat([merged, pd.DataFrame(synth_rows)], ignore_index=True, sort=False)
        logger.info("Added %d synthetic Healthy rows.", len(synth_rows))

logger.info("Class counts BEFORE controlled downsample: %s", merged['health_status'].value_counts().to_dict())

# --- Controlled downsampling of very large classes ---
target = args.target_per_class
min_allowed = args.min_per_class
logger.info("Configured target-per-class = %d", target)

downsamp_frames = []
for cls, grp in merged.groupby('health_status'):
    if cls not in ALLOWED_CLASSES:
        continue
    n = len(grp)
    if n > target:
        grp2 = grp.sample(n=target, random_state=args.seed)
        logger.info("Downsampled %s: %d -> %d", cls, n, target)
    else:
        grp2 = grp.copy()
    downsamp_frames.append(grp2)
controlled = pd.concat(downsamp_frames, ignore_index=True, sort=False)
logger.info("After controlled downsample counts: %s", controlled['health_status'].value_counts().to_dict())

# Prepare features list
drop_like = [c for c in controlled.columns if ('text' in c or 'note' in c or 'comment' in c)]
features = [c for c in controlled.columns if c != 'health_status' and c not in drop_like]
features = [c for c in features if not (controlled[c].dtype == object and controlled[c].nunique() > 0.6*len(controlled))]
if not features:
    raise SystemExit("No features detected after filtering. Aborting.")

# detect numeric/categorical and coerce numeric-like strings
numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(controlled[c])]
categorical_features = [c for c in features if c not in numeric_features]

import re
for c in list(categorical_features):
    non_null = controlled[c].dropna()
    if non_null.shape[0] > 0:
        sample = non_null.astype(str).sample(min(50, non_null.shape[0]), random_state=args.seed)
        if all(re.match(r"^-?\d+(\.\d+)?$", s.strip()) for s in sample):
            controlled[c] = pd.to_numeric(controlled[c], errors='coerce')
            numeric_features.append(c); categorical_features.remove(c)

# *** CRITICAL FIX: Force types before fitting preprocessor ***
# - numeric_features -> coerce to numeric
# - categorical_features -> convert to string and fillna with "Unknown"
for nf in numeric_features:
    if nf in controlled.columns:
        controlled[nf] = pd.to_numeric(controlled[nf], errors='coerce')

for cf in categorical_features:
    if cf in controlled.columns:
        # convert everything to string; replace nan with "Unknown"
        controlled[cf] = controlled[cf].astype(object).where(controlled[cf].notna(), other="Unknown")
        controlled[cf] = controlled[cf].apply(lambda x: str(x).strip() if x is not None else "Unknown")
        controlled[cf] = controlled[cf].replace({'nan':'Unknown','None':'Unknown'})

# re-evaluate numeric/categorical lists (after coercion)
numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(controlled[c])]
categorical_features = [c for c in features if c not in numeric_features]
logger.info("Numeric features: %s", numeric_features)
logger.info("Categorical features: %s", categorical_features)

# Preprocessor
numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
ohe_kwargs = {'handle_unknown': 'ignore'}
try:
    ohe_kwargs['sparse_output'] = False
except Exception:
    try: ohe_kwargs['sparse'] = False
    except Exception: pass
categorical_transformer = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), ('onehot', OneHotEncoder(**ohe_kwargs))])
transformers = []
if numeric_features: transformers.append(('num', numeric_transformer, numeric_features))
if categorical_features: transformers.append(('cat', categorical_transformer, categorical_features))
preprocessor = ColumnTransformer(transformers, remainder='drop')

# Select rows in allowed classes
train_df = controlled[controlled['health_status'].isin(ALLOWED_CLASSES)].copy()
for cls in ALLOWED_CLASSES:
    cnt = train_df['health_status'].value_counts().get(cls, 0)
    if cnt < min_allowed:
        logger.warning("Class %s has only %d rows (< min_per_class=%d).", cls, cnt, min_allowed)

X_raw = train_df[features].copy()
y_raw = train_df['health_status'].copy()

# Fit preprocessor (now types are safe)
preprocessor.fit(X_raw)
X_proc = preprocessor.transform(X_raw)
if hasattr(X_proc, "toarray"):
    try: X_proc = X_proc.toarray()
    except: X_proc = np.asarray(X_proc)
else:
    X_proc = np.asarray(X_proc)

le = LabelEncoder()
le.fit(ALLOWED_CLASSES)
y_enc = le.transform(y_raw.apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown').values)

# Upsample: SMOTE preferred; otherwise bootstrap
final_target = args.target_per_class
logger.info("Balancing up to final_target_per_class = %d", final_target)

curr_counts = dict(pd.Series(y_enc).value_counts().to_dict())
logger.info("Counts before upsampling: %s", {ALLOWED_CLASSES[k]: int(v) for k,v in curr_counts.items()})

if IMBLEARN_AVAILABLE:
    logger.info("Using SMOTE to upsample minority classes.")
    sampling_strategy = {}
    for cls_idx, cls_name in enumerate(ALLOWED_CLASSES):
        cnt = curr_counts.get(cls_idx, 0)
        if cnt < final_target:
            sampling_strategy[cls_idx] = final_target
    if sampling_strategy:
        try:
            sm = SMOTE(random_state=args.seed, sampling_strategy=sampling_strategy, n_jobs=-1)
            X_bal, y_bal = sm.fit_resample(X_proc, y_enc)
        except Exception as e:
            logger.warning("SMOTE failed (%s). Falling back to bootstrap upsampling.", e)
            X_bal, y_bal = None, None
    else:
        X_bal, y_bal = X_proc.copy(), y_enc.copy()
else:
    X_bal, y_bal = None, None

if X_bal is None:
    logger.info("Using bootstrap upsampling to reach %d per class.", final_target)
    Xdf = pd.DataFrame(X_proc)
    Xdf['__y__'] = y_enc
    parts = []
    for cls, grp in Xdf.groupby('__y__'):
        if len(grp) < final_target:
            extra = grp.sample(n=final_target - len(grp), replace=True, random_state=args.seed)
            grp = pd.concat([grp, extra], ignore_index=True)
        else:
            if len(grp) > final_target:
                grp = grp.sample(n=final_target, random_state=args.seed)
        parts.append(grp)
    updf = pd.concat(parts, ignore_index=True)
    y_bal = updf['__y__'].astype(int).values
    X_bal = updf.drop(columns='__y__').values

logger.info("Final class counts after balancing: %s", {ALLOWED_CLASSES[k]: int(v) for k,v in pd.Series(y_bal).value_counts().to_dict().items()})

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.2, random_state=args.seed, stratify=y_bal)
logger.info("Train/test shapes: %s / %s", X_train.shape, X_test.shape)

# create models2 dir
os.makedirs("models2", exist_ok=True)

# Train sklearn models
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier
models = {}
logger.info("Training ExtraTrees...")
et = ExtraTreesClassifier(n_estimators=300, random_state=args.seed, n_jobs=-1).fit(X_train, y_train); models['ExtraTrees'] = et
logger.info("Training RandomForest...")
rf = RandomForestClassifier(n_estimators=300, random_state=args.seed, n_jobs=-1).fit(X_train, y_train); models['RandomForest'] = rf
logger.info("Training GradientBoosting...")
gb = GradientBoostingClassifier(n_estimators=300, random_state=args.seed).fit(X_train, y_train); models['GradientBoosting'] = gb
logger.info("Training AdaBoost...")
adb = AdaBoostClassifier(n_estimators=200, random_state=args.seed).fit(X_train, y_train); models['AdaBoost'] = adb

logger.info("Training sklearn MLP (neural-net fallback)...")
mlp = MLPClassifier(hidden_layer_sizes=(512,256,128), activation='relu', alpha=1e-4, batch_size=128, max_iter=200, random_state=args.seed)
mlp.fit(X_train, y_train)
models['SklearnMLP'] = mlp

# Voting ensemble
voters = [('et', et), ('rf', rf), ('mlp', mlp)]
vc = VotingClassifier(estimators=voters, voting='soft', n_jobs=-1)
vc.fit(X_train, y_train)
models['Voting'] = vc

# Optional Keras training
if TF_AVAILABLE:
    logger.info("Training Keras models (Big MLP and CNN).")
    input_dim = X_train.shape[1]
    n_classes = len(ALLOWED_CLASSES)
    def build_big_mlp(input_dim, n_classes):
        inp = keras.Input(shape=(input_dim,))
        x = layers.Dense(512, activation='relu')(inp)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        out = layers.Dense(n_classes, activation='softmax')(x)
        m = keras.Model(inp, out)
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return m

    keras_mlp = build_big_mlp(input_dim, n_classes)
    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    keras_mlp.fit(X_train, y_train, validation_split=0.15, epochs=args.epochs_keras, batch_size=128, callbacks=[es], verbose=2)
    models['KerasBigMLP'] = keras_mlp

    X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    def build_cnn(input_dim, n_classes):
        inp = keras.Input(shape=(input_dim,1))
        x = layers.Conv1D(128,3,activation='relu',padding='same')(inp)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(64,3,activation='relu',padding='same')(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(64,activation='relu')(x)
        out = layers.Dense(n_classes,activation='softmax')(x)
        m = keras.Model(inp, out)
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return m

    cnn = build_cnn(X_train.shape[1], n_classes)
    es2 = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    cnn.fit(X_train_cnn, y_train, validation_split=0.15, epochs=40, batch_size=128, callbacks=[es2], verbose=2)
    models['KerasCNN'] = cnn

# Evaluate & persist
results = {}
for name, mdl in models.items():
    try:
        if hasattr(mdl, "predict_proba"):
            probs = mdl.predict_proba(X_test)
            preds = probs.argmax(axis=1)
        elif TF_AVAILABLE and isinstance(mdl, keras.Model):
            if name == 'KerasCNN':
                probs = mdl.predict(X_test.reshape((X_test.shape[0], X_test.shape[1], 1)), verbose=0)
            else:
                probs = mdl.predict(X_test, verbose=0)
            preds = probs.argmax(axis=1)
        else:
            preds = mdl.predict(X_test)
            probs = None
        acc = accuracy_score(y_test, preds)
        _, _, f1_macro, _ = precision_recall_fscore_support(y_test, preds, average='macro', zero_division=0)
        results[name] = {"accuracy": float(acc), "f1_macro": float(f1_macro)}
        logger.info("Model %s -> accuracy: %.4f, f1_macro: %.4f", name, acc, f1_macro)
    except Exception:
        logger.exception("Evaluation error for %s", name)

# Save models & artifacts
for name, mdl in models.items():
    safe = name.lower().replace(" ", "_")
    path = os.path.join("models2", safe)
    try:
        if TF_AVAILABLE and isinstance(mdl, keras.Model):
            mdl.save(path + ".keras", include_optimizer=False)
        else:
            joblib.dump(mdl, path + ".joblib")
        logger.info("Saved %s -> %s", name, path)
    except Exception:
        logger.exception("Failed to save %s", name)

joblib.dump(preprocessor, "models2/preprocessor.joblib")
joblib.dump(le, "models2/label_encoder.joblib")
joblib.dump({'features':features,'numeric_features':numeric_features,'categorical_features':categorical_features}, "models2/feature_info.joblib")
joblib.dump(results, "models2/results_summary.joblib")
logger.info("Saved preprocessing artifacts and results into models2/")

# Print key inputs
print("\n=== Key input features used ===")
for i,f in enumerate(features, 1):
    print(f"{i:03d}. {f}")

# Run sample profiles
sample_profiles = [
    {"age":25, "bmi":22.0, "exercise":"high", "smoker":"no", "alcohol":"no", "sleep_hours":7, "diet_quality":"good"},
    {"age":48, "bmi":31.2, "exercise":"low", "smoker":"yes", "alcohol":"moderate", "sleep_hours":6, "diet_quality":"poor"},
    {"age":62, "bmi":28.0, "glucose":180, "hba1c":8.0, "exercise":"low", "smoker":"no", "alcohol":"no"},
    {"age":35, "bmi":26.5, "alcohol":"heavy", "exercise":"moderate", "smoker":"no", "sleep_hours":5}
]
ex_df = pd.DataFrame(sample_profiles)
for col in features:
    if col not in ex_df.columns:
        ex_df[col] = np.nan
ex_df = ex_df[features].copy()
for nf in numeric_features:
    if nf in ex_df.columns:
        ex_df[nf] = pd.to_numeric(ex_df[nf], errors='coerce')
for cf in categorical_features:
    if cf in ex_df.columns:
        ex_df[cf] = ex_df[cf].astype(object).where(ex_df[cf].notna(), other="Unknown")
        ex_df[cf] = ex_df[cf].apply(lambda x: str(x).strip() if x is not None else "Unknown")
for col in ex_df.columns:
    if ex_df[col].dtype == object:
        ex_df[col] = ex_df[col].fillna("Unknown").astype(str)

X_ex = preprocessor.transform(ex_df)
if hasattr(X_ex, "toarray"):
    try: X_ex = X_ex.toarray()
    except: X_ex = np.asarray(X_ex)
else:
    X_ex = np.asarray(X_ex)

def fmt_probs_row(probs_row):
    return sorted([(ALLOWED_CLASSES[i], float(probs_row[i])) for i in range(len(ALLOWED_CLASSES))], key=lambda x: x[1], reverse=True)

print("\n=== Example predictions (top models) ===")
top_models = sorted(results.items(), key=lambda kv: kv[1]['accuracy'], reverse=True)[:5]
for name,info in top_models:
    model_file = os.path.join("models2", name.lower().replace(" ", "_") + (".keras" if (TF_AVAILABLE and name.startswith("Keras")) else ".joblib"))
    if not os.path.exists(model_file):
        print("Missing saved model for", name, ":", model_file)
        continue
    print("\n----", name, " (acc %.4f) ----" % info['accuracy'])
    try:
        if TF_AVAILABLE and name.startswith("Keras"):
            mdl = keras.models.load_model(model_file)
            if name == 'KerasCNN':
                probs = mdl.predict(X_ex.reshape((X_ex.shape[0], X_ex.shape[1], 1)), verbose=0)
            else:
                probs = mdl.predict(X_ex, verbose=0)
            preds = probs.argmax(axis=1)
        else:
            mdl = joblib.load(model_file)
            if hasattr(mdl, "predict_proba"):
                probs = mdl.predict_proba(X_ex)
                preds = probs.argmax(axis=1)
            else:
                preds = mdl.predict(X_ex)
                probs = None
        for i in range(X_ex.shape[0]):
            print("Example #", i+1, "input:", sample_profiles[i])
            print(" Predicted:", ALLOWED_CLASSES[int(preds[i])])
            if probs is not None:
                for lab,p in fmt_probs_row(probs[i])[:5]:
                    print("   %s: %.2f%%" % (lab, p*100))
    except Exception:
        traceback.print_exc()

print("\nPipeline finished. Models and artifacts saved in ./models2/")
