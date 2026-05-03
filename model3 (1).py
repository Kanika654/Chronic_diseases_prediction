#!/usr/bin/env python3
"""
train_models_model3.py

Balanced, robust training pipeline tailored to user's uploaded datasets.
- Controlled downsample of huge classes (Healthy, Diabetes, Liver) -> target_per_class
- Upsample minority classes (Cardio, Obesity) via SMOTE (if available) or bootstrap fallback
- Trains multiple sklearn models + optional Keras models (with class weights)
- Prints accuracy, macro-F1, full classification report and confusion matrix for every model
- Saves artifacts to models3/
- Runs sample profiles against top models

Usage:
    python train_models_model3.py --force-cpu --target-per-class 20000

"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse, runpy, logging, traceback, math
parser = argparse.ArgumentParser()
parser.add_argument("--force-cpu", action="store_true", help="force CPU for TF (set CUDA_VISIBLE_DEVICES='')")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--target-per-class", type=int, default=20000, help="target number of samples per class after balancing")
parser.add_argument("--epochs-keras", type=int, default=60)
args = parser.parse_args()
if args.force_cpu:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

SEED = args.seed

import numpy as np, pandas as pd, random
np.random.seed(SEED); random.seed(SEED)

# Try to reuse helpers from model.py if present
MODEL_HELPER = None
try:
    helper = runpy.run_path("model.py")
    MODEL_HELPER = helper
except Exception:
    MODEL_HELPER = None

# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_models_model3")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import joblib

# classifiers
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# optional imblearn
IMBLEARN_AVAILABLE = False
SMOTE = None
try:
    from imblearn.over_sampling import SMOTE, BorderlineSMOTE
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

# optional TF/Keras
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except Exception:
    tf = None; keras = None; layers = None; TF_AVAILABLE = False

# canonical classes
ALLOWED_CLASSES = MODEL_HELPER.get("ALLOWED_CLASSES") if MODEL_HELPER and "ALLOWED_CLASSES" in MODEL_HELPER else ["Cardio","Diabetes","Obesity","Liver","Healthy"]

def try_read_csv(path):
    for enc in ("utf-8","latin-1","ISO-8859-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception:
            continue
    raise IOError(f"Could not read CSV: {path}")

# discover csv files
csvs = sorted([f for f in os.listdir(os.getcwd()) if f.lower().endswith(".csv")])
if not csvs:
    logger.error("No CSV files found in current directory. Put CSV files and re-run.")
    raise SystemExit(1)
logger.info("Found CSV files: %s", csvs)

# load & harmonize using helper if possible
dfs = []
for f in csvs:
    try:
        df = try_read_csv(f)
        if MODEL_HELPER and "map_columns" in MODEL_HELPER:
            df = MODEL_HELPER["map_columns"](df)
        # detect target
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
            # guess from filename
            fn = f.lower()
            guess = None
            if "liver" in fn or "hepatic" in fn: guess = "Liver"
            elif "diab" in fn or "diabetes" in fn: guess = "Diabetes"
            elif "obes" in fn or "obesity" in fn: guess = "Obesity"
            elif "cvd" in fn or "cardio" in fn: guess = "Cardio"
            df['health_status'] = guess if guess else "Unknown"
        dfs.append(df)
        logger.info("Loaded %s shape=%s classes=%s", f, df.shape, df['health_status'].value_counts().to_dict())
    except Exception as e:
        logger.warning("Failed to load %s: %s", f, e)

# merge
merged = pd.concat(dfs, ignore_index=True, sort=False)
logger.info("Merged dataset shape: %s", merged.shape)

# coerce common numeric columns, safe list
common_num = ['age','bmi','weight','height','glucose','hba1c','systolic_bp','diastolic_bp']
for nm in common_num:
    if nm in merged.columns:
        merged[nm] = pd.to_numeric(merged[nm], errors='coerce')

# canonicalize labels
merged['health_status'] = merged['health_status'].astype(str).apply(lambda x: x.title() if pd.notna(x) else "Unknown")
merged['health_status'] = merged['health_status'].apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')
logger.info("Class counts after initial mapping: %s", merged['health_status'].value_counts().to_dict())

# We will NOT generate bulk synthetic Healthy rows. Instead perform controlled downsample of huge classes
target = int(args.target_per_class)
logger.info("Configured target_per_class = %d", target)

# Controlled downsample large classes (only classes > target)
downsamp_frames = []
for cls, grp in merged.groupby('health_status'):
    if cls not in ALLOWED_CLASSES:
        continue
    n = len(grp)
    if n > target:
        grp2 = grp.sample(n=target, random_state=SEED)
        logger.info("Downsampled %s: %d -> %d", cls, n, target)
    else:
        grp2 = grp.copy()
    downsamp_frames.append(grp2)
controlled = pd.concat(downsamp_frames, ignore_index=True, sort=False)
logger.info("After controlled downsample counts: %s", controlled['health_status'].value_counts().to_dict())

# choose features (drop obvious free-text/index columns)
drop_like = [c for c in controlled.columns if ('text' in c or 'note' in c or 'comment' in c or c.lower().startswith('id'))]
features = [c for c in controlled.columns if c != 'health_status' and c not in drop_like]
# drop very-high-cardinality string columns (likely IDs or names)
features = [c for c in features if not (controlled[c].dtype == object and controlled[c].nunique() > 0.6*len(controlled))]
if not features:
    logger.error("No usable features detected after filtering. Aborting.")
    raise SystemExit(1)

# determine numeric / categorical and coerce types
numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(controlled[c])]
categorical_features = [c for c in features if c not in numeric_features]

# attempt to convert numeric-like categorical strings into numeric
import re
for c in list(categorical_features):
    non_null = controlled[c].dropna()
    if non_null.shape[0] > 0:
        sample = non_null.astype(str).sample(min(50, non_null.shape[0]), random_state=SEED)
        if all(re.match(r"^-?\d+(\.\d+)?$", s.strip()) for s in sample):
            controlled[c] = pd.to_numeric(controlled[c], errors='coerce')
            numeric_features.append(c)
            categorical_features.remove(c)

# Force correct types BEFORE preprocessor: numeric -> numeric, categorical -> str filled
for nf in numeric_features:
    if nf in controlled.columns:
        controlled[nf] = pd.to_numeric(controlled[nf], errors='coerce')
for cf in categorical_features:
    if cf in controlled.columns:
        controlled[cf] = controlled[cf].astype(object).where(controlled[cf].notna(), other="Unknown")
        controlled[cf] = controlled[cf].apply(lambda x: str(x).strip() if x is not None else "Unknown")
        controlled[cf] = controlled[cf].replace({'nan':'Unknown','None':'Unknown'})

# re-evaluate lists
numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(controlled[c])]
categorical_features = [c for c in features if c not in numeric_features]
logger.info("Final numeric_features=%s", numeric_features)
logger.info("Final categorical_features=%s", categorical_features)

# Preprocessing pipeline
numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
ohe_kwargs = {'handle_unknown': 'ignore'}
try:
    ohe_kwargs['sparse_output'] = False
except Exception:
    try:
        ohe_kwargs['sparse'] = False
    except Exception:
        pass
categorical_transformer = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), ('onehot', OneHotEncoder(**ohe_kwargs))])
transformers = []
if numeric_features: transformers.append(('num', numeric_transformer, numeric_features))
if categorical_features: transformers.append(('cat', categorical_transformer, categorical_features))
preprocessor = ColumnTransformer(transformers, remainder='drop')

# Select rows for allowed classes only
train_df = controlled[controlled['health_status'].isin(ALLOWED_CLASSES)].copy()
# Warn if any allowed class is empty
for cls in ALLOWED_CLASSES:
    if train_df['health_status'].value_counts().get(cls, 0) == 0:
        logger.warning("Class %s has 0 rows after controlled downsample. This class will be ignored.", cls)

X_raw = train_df[features].copy()
y_raw = train_df['health_status'].copy()

# Fit preprocessor and transform
preprocessor.fit(X_raw)
X_proc = preprocessor.transform(X_raw)
if hasattr(X_proc, "toarray"):
    try:
        X_proc = X_proc.toarray()
    except Exception:
        X_proc = np.asarray(X_proc)
else:
    X_proc = np.asarray(X_proc)

# Label encode classes to integers using ALLOWED_CLASSES order
le = LabelEncoder()
le.fit(ALLOWED_CLASSES)
y_enc = le.transform(y_raw.apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown').values)

# Now upsample minority classes to `target` using SMOTE (if available) else bootstrap
from collections import Counter
counts_before = Counter(y_enc)
logger.info("Counts before upsampling: %s", {ALLOWED_CLASSES[k]: int(v) for k,v in counts_before.items()})

# define sampling_strategy: only classes with count < target will be increased to target
sampling_strategy = {cls_idx: target for cls_idx, cls_name in enumerate(ALLOWED_CLASSES) if counts_before.get(cls_idx,0) < target}

X_bal, y_bal = None, None

if IMBLEARN_AVAILABLE and sampling_strategy:
    logger.info("SMOTE available. Using BorderlineSMOTE for minority upsampling (safer than vanilla SMOTE).")
    try:
        # BorderlineSMOTE often gives safer synthetics near class boundaries
        sm = BorderlineSMOTE(random_state=SEED, sampling_strategy=sampling_strategy, n_jobs=-1)
        X_bal, y_bal = sm.fit_resample(X_proc, y_enc)
        counts_after = Counter(y_bal)
        logger.info("Counts after SMOTE upsampling: %s", {ALLOWED_CLASSES[k]: int(v) for k,v in counts_after.items()})
    except Exception as e:
        logger.warning("BorderlineSMOTE failed: %s. Falling back to plain SMOTE or bootstrap.", e)
        try:
            sm2 = SMOTE(random_state=SEED, sampling_strategy=sampling_strategy, n_jobs=-1)
            X_bal, y_bal = sm2.fit_resample(X_proc, y_enc)
            counts_after = Counter(y_bal)
            logger.info("Counts after SMOTE upsampling: %s", {ALLOWED_CLASSES[k]: int(v) for k,v in counts_after.items()})
        except Exception as e2:
            logger.warning("SMOTE also failed: %s. Falling back to bootstrap upsampling.", e2)
            X_bal = None

if X_bal is None:
    logger.info("Using bootstrap upsampling fallback to reach target per class.")
    Xdf = pd.DataFrame(X_proc)
    Xdf['__y__'] = y_enc
    parts = []
    for cls_idx, grp in Xdf.groupby('__y__'):
        n = len(grp)
        if n < target:
            extra = grp.sample(n=target - n, replace=True, random_state=SEED)
            grp2 = pd.concat([grp, extra], ignore_index=True)
            logger.info("Bootstrap upsampled %s: %d -> %d", ALLOWED_CLASSES[int(cls_idx)], n, target)
        else:
            if n > target:
                grp2 = grp.sample(n=target, random_state=SEED)
                logger.info("Bootstrap downsampled %s: %d -> %d", ALLOWED_CLASSES[int(cls_idx)], n, target)
            else:
                grp2 = grp.copy()
        parts.append(grp2)
    updf = pd.concat(parts, ignore_index=True)
    y_bal = updf['__y__'].astype(int).values
    X_bal = updf.drop(columns='__y__').values
    counts_after = Counter(y_bal)
    logger.info("Counts after bootstrap balancing: %s", {ALLOWED_CLASSES[k]: int(v) for k,v in counts_after.items()})

# final check: ensure all ALLOWED_CLASSES present
final_counts = Counter(y_bal)
for idx, name in enumerate(ALLOWED_CLASSES):
    if final_counts.get(idx,0) == 0:
        logger.warning("Class %s ended up with 0 rows after balancing; this may cause issues.", name)
logger.info("Final distribution after balancing: %s", {ALLOWED_CLASSES[k]: int(v) for k,v in final_counts.items()})

# train/test split
X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.2, random_state=SEED, stratify=y_bal)
logger.info("Train shape: %s, Test shape: %s", X_train.shape, X_test.shape)

# create models3 dir
os.makedirs("models3", exist_ok=True)

# prepare class weights for keras and for models that support it
# compute class weights inversely proportional to class frequency
from sklearn.utils.class_weight import compute_class_weight
unique_classes = np.unique(y_train)
class_weights = dict(zip(unique_classes, compute_class_weight(class_weight='balanced', classes=unique_classes, y=y_train)))
logger.info("Computed class_weights for training: %s", class_weights)

# training sklearn models (with class_weight where relevant)
models = {}
results = {}

# ExtraTrees
logger.info("Training ExtraTrees...")
et = ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
et.fit(X_train, y_train)
models['ExtraTrees'] = et

# RandomForest with balanced_subsample
logger.info("Training RandomForest (class_weight='balanced_subsample')...")
rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight='balanced_subsample')
rf.fit(X_train, y_train)
models['RandomForest'] = rf

# GradientBoosting (no class_weight param in classic GB; use sample_weight during fit if desired)
logger.info("Training GradientBoosting...")
gb = GradientBoostingClassifier(n_estimators=300, random_state=SEED)
gb.fit(X_train, y_train)
models['GradientBoosting'] = gb

# AdaBoost
logger.info("Training AdaBoost...")
adb = AdaBoostClassifier(n_estimators=200, random_state=SEED)
adb.fit(X_train, y_train)
models['AdaBoost'] = adb

# sklearn MLP with class_weight not directly supported -> use sample_weight computed from class_weights
logger.info("Training Sklearn MLP...")
mlp = MLPClassifier(hidden_layer_sizes=(512,256,128), activation='relu', alpha=1e-4, batch_size=128, max_iter=200, random_state=SEED)
# compute sample weights for training
sample_weights = np.array([class_weights.get(y,1.0) for y in y_train])
mlp.fit(X_train, y_train, sample_weight=sample_weights)
models['SklearnMLP'] = mlp

# Voting classifier (soft) combining strong learners
logger.info("Training Voting (soft) ensemble...")
voters = [('et', et), ('rf', rf), ('mlp', mlp)]
vc = VotingClassifier(estimators=voters, voting='soft', n_jobs=-1)
vc.fit(X_train, y_train)
models['Voting'] = vc

# Optional: BalancedRandomForest (imblearn) if available
if IMBLEARN_AVAILABLE:
    try:
        from imblearn.ensemble import BalancedRandomForestClassifier
        logger.info("Training BalancedRandomForest (imblearn)...")
        brf = BalancedRandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        brf.fit(X_train, y_train)
        models['BalancedRandomForest'] = brf
    except Exception as e:
        logger.warning("BalancedRandomForest training skipped/failed: %s", e)

# Optional Keras models (Big MLP + CNN) with class weights
if TF_AVAILABLE:
    logger.info("Training Keras models (Big MLP, CNN) with early stopping & class weights.")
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
    # convert class_weights dict keys to string->int mapping expected by keras
    keras_class_weights = {int(k): float(v) for k,v in class_weights.items()}
    keras_mlp.fit(X_train, y_train, validation_split=0.15, epochs=args.epochs_keras, batch_size=128, callbacks=[es], class_weight=keras_class_weights, verbose=2)
    models['KerasBigMLP'] = keras_mlp

    # 1D-CNN
    X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test_cnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    def build_cnn(input_dim, n_classes):
        inp = keras.Input(shape=(input_dim,1))
        x = layers.Conv1D(128, 3, activation='relu', padding='same')(inp)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(64, 3, activation='relu', padding='same')(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(64, activation='relu')(x)
        out = layers.Dense(n_classes, activation='softmax')(x)
        m = keras.Model(inp, out)
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return m

    cnn = build_cnn(X_train.shape[1], n_classes)
    es2 = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    cnn.fit(X_train_cnn, y_train, validation_split=0.15, epochs=40, batch_size=128, callbacks=[es2], class_weight=keras_class_weights, verbose=2)
    models['KerasCNN'] = cnn

# Evaluate all models: print accuracy, macro-F1, classification report & confusion matrix (per-model)
logger.info("Evaluating models and printing detailed reports...")
for name, mdl in models.items():
    try:
        if TF_AVAILABLE and isinstance(mdl, keras.Model):
            if name == 'KerasCNN':
                probs = mdl.predict(X_test.reshape((X_test.shape[0], X_test.shape[1], 1)), verbose=0)
            else:
                probs = mdl.predict(X_test, verbose=0)
            preds = probs.argmax(axis=1)
        else:
            if hasattr(mdl, "predict_proba"):
                probs = mdl.predict_proba(X_test)
                preds = probs.argmax(axis=1)
            else:
                preds = mdl.predict(X_test)
                probs = None

        acc = accuracy_score(y_test, preds)
        _, _, f1_macro, _ = precision_recall_fscore_support(y_test, preds, average='macro', zero_division=0)
        results[name] = {"accuracy": float(acc), "f1_macro": float(f1_macro)}
        logger.info("Model %s -> accuracy: %.4f, f1_macro: %.4f", name, acc, f1_macro)

        # Print classification report & confusion matrix
        try:
            print("\n" + "="*80)
            print(f"Model: {name}")
            print(f"Accuracy: {acc:.4f}   Macro-F1: {f1_macro:.4f}")
            print("Classification report:")
            print(classification_report(y_test, preds, target_names=ALLOWED_CLASSES, zero_division=0))
            print("Confusion matrix:")
            print(confusion_matrix(y_test, preds))
            print("="*80 + "\n")
        except Exception as e:
            logger.warning("Could not print full report for %s: %s", name, e)

    except Exception:
        logger.exception("Evaluation failed for %s", name)

# Save models & artifacts to models3/
logger.info("Saving models & artifacts to ./models3/")
for name, mdl in models.items():
    safe_name = name.lower().replace(" ", "_")
    path = os.path.join("models3", safe_name)
    try:
        if TF_AVAILABLE and isinstance(mdl, keras.Model):
            mdl.save(path + ".keras", include_optimizer=False)
        else:
            joblib.dump(mdl, path + ".joblib")
        logger.info("Saved %s -> %s", name, path)
    except Exception:
        logger.exception("Failed to save model %s", name)

joblib.dump(preprocessor, "models3/preprocessor.joblib")
joblib.dump(le, "models3/label_encoder.joblib")
joblib.dump({'features': features, 'numeric_features': numeric_features, 'categorical_features': categorical_features}, "models3/feature_info.joblib")
joblib.dump(results, "models3/results_summary.joblib")
logger.info("Saved preprocessing artifacts and results into models3/")

# Print key input features used
print("\n=== Key input features used ===")
for i,f in enumerate(features, 1):
    print(f"{i:03d}. {f}")

# Run sample profiles through top models
sample_profiles = [
    {"age":25, "bmi":22.0, "exercise":"high", "smoker":"no", "alcohol":"no", "sleep_hours":7, "diet_quality":"good"},
    {"age":48, "bmi":31.2, "exercise":"low", "smoker":"yes", "alcohol":"moderate", "sleep_hours":6, "diet_quality":"poor"},
    {"age":62, "bmi":28.0, "glucose":180, "hba1c":8.0, "exercise":"low", "smoker":"no", "alcohol":"no"},
    {"age":35, "bmi":26.5, "alcohol":"heavy", "exercise":"moderate", "smoker":"no", "sleep_hours":5}
]

# Build ex_df with required features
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

# transform
X_ex = preprocessor.transform(ex_df)
if hasattr(X_ex, "toarray"):
    try: X_ex = X_ex.toarray()
    except: X_ex = np.asarray(X_ex)
else:
    X_ex = np.asarray(X_ex)

# choose top models by accuracy
top_models = sorted(results.items(), key=lambda kv: kv[1]['accuracy'], reverse=True)[:6]
print("\n=== Example predictions (top models) ===")
for name, info in top_models:
    model_file = os.path.join("models3", name.lower().replace(" ", "_") + (".keras" if (TF_AVAILABLE and name.startswith("Keras")) else ".joblib"))
    if not os.path.exists(model_file):
        print("Missing saved model for", name, ":", model_file)
        continue
    print("\n----", name, "(acc %.4f) ----" % info['accuracy'])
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
            print("Example #", i+1, " input:", sample_profiles[i])
            print(" Predicted:", ALLOWED_CLASSES[int(preds[i])])
            if probs is not None:
                pairs = sorted([(ALLOWED_CLASSES[j], float(probs[i][j])) for j in range(len(ALLOWED_CLASSES))], key=lambda x: x[1], reverse=True)
                for lab,p in pairs[:5]:
                    print("   %s: %.2f%%" % (lab, p*100))
    except Exception:
        traceback.print_exc()

print("\nPipeline complete. Models & artifacts saved to ./models3/")
