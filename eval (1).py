#!/usr/bin/env python3
"""
evaluate_saved_models.py

Usage:
    python evaluate_saved_models.py --models-dir models --test-csv test.csv
    python evaluate_saved_models.py --models-dir models          # will try to build a test set from CSVs in cwd

This script:
 - loads preprocessing artifacts: preprocessor.joblib, label_encoder.joblib, feature_info.joblib
 - loads all supported models found in models-dir:
     * sklearn joblib files (random_forest.joblib, logistic_regression.joblib, ...)
     * keras saved models (.keras or folder)
 - prepares X_test, y_test from either provided test CSV or by harmonizing CSVs in cwd
 - evaluates each model (accuracy, macro-F1, classification report, confusion matrix)
 - prints results and writes a CSV summary to models-dir/evaluation_results.csv
"""
import os
import sys
import glob
import argparse
import traceback
import re
import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import joblib

# Keras import guarded
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except Exception:
    tf = None
    keras = None
    TF_AVAILABLE = False

# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_saved_models")

RANDOM_STATE = 42
ALLOWED_CLASSES = ["Cardio", "Diabetes", "Obesity", "Liver", "Healthy"]

# Minimal harmonization helpers (adapted from your training script)
def normalize_colname(col):
    col = str(col).lower().strip()
    col = re.sub(r"[^\w]+", "_", col)
    col = re.sub(r"__+", "_", col)
    return col.strip("_")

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
            logger.debug(f"read failed {path} {enc}: {e}")
    raise IOError(f"Could not read CSV {path} with fallback encodings")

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

def detect_health_label_from_file(filename):
    fn = filename.lower()
    if "liver" in fn or "hepatic" in fn: return "Liver"
    if "diabetes" in fn or "diabetic" in fn: return "Diabetes"
    if "obesity" in fn or "obese" in fn or "bmi" in fn: return "Obesity"
    if "cardio" in fn or "cvd" in fn or "cardiovascular" in fn: return "Cardio"
    if "hypertension" in fn or "blood_pressure" in fn or "bp" in fn: return "Cardio"
    if "healthy" in fn or "control" in fn or "normal" in fn: return "Healthy"
    return None

def map_target_value_to_allowed(s, source_filename=None):
    if pd.isna(s):
        return "Unknown"
    st = str(s).strip().lower()
    if source_filename:
        fn = str(source_filename).lower()
        if "liver" in fn or "hepatic" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Liver"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"
        if "diab" in fn or "diabetes" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Diabetes"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"
        if "obes" in fn or "obesity" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Obesity"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"
        if "cvd" in fn or "cardio" in fn or "cardiovascular" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Cardio"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"
    if st in ("0", "0.0", "no", "negative", "neg", "healthy", "normal", "control", "2", "2.0"):
        return "Healthy"
    if "diab" in st or st in ("1", "1.0", "yes", "positive"):
        return "Diabetes"
    if "liver" in st or "hepatic" in st:
        return "Liver"
    if "obes" in st or "obese" in st:
        return "Obesity"
    if "cardio" in st or "cvd" in st or "heart" in st or "hypert" in st:
        return "Cardio"
    for allowed in ALLOWED_CLASSES:
        if allowed.lower() in st:
            return allowed
    return "Unknown"

def detect_target_column(df):
    cand = [c for c in df.columns if c in ("health_status","health","target","label","diagnosis","disease","class")]
    if cand:
        return cand[0]
    for c in df.columns:
        vals = df[c].dropna().unique()[:10]
        if len(vals)==0: continue
        try:
            vv = []
            for x in vals:
                sx = str(x).strip()
                if sx in ("","nan"): continue
                vv.append(float(sx))
            if len(set(vv)) <= 3 and len(vv) > 0:
                return c
        except Exception:
            pass
    return None

# model detection helpers
def is_keras_model(obj):
    return TF_AVAILABLE and (tf is not None) and isinstance(obj, tf.keras.Model)

def evaluate_preds(y_true, y_pred, labels=None):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    report = classification_report(y_true, y_pred, target_names=labels, zero_division=0) if labels is not None else classification_report(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {"accuracy": acc, "macro_f1": f1_macro, "precision": precision, "recall": recall, "report": report, "cm": cm}

def load_models_from_dir(models_dir):
    models = {}
    # joblib models
    jp = glob.glob(os.path.join(models_dir, "*.joblib"))
    for p in jp:
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            models[name] = joblib.load(p)
            logger.info(f"Loaded joblib model: {name}")
        except Exception as e:
            logger.warning(f"Failed to load joblib {p}: {e}")
    # keras models - look for .keras files or folders with keras models
    if TF_AVAILABLE:
        # .keras files
        klist = glob.glob(os.path.join(models_dir, "*.keras")) + glob.glob(os.path.join(models_dir, "*.h5"))
        for p in klist:
            name = os.path.splitext(os.path.basename(p))[0]
            try:
                models[name] = keras.models.load_model(p)
                logger.info(f"Loaded keras model: {name}")
            except Exception as e:
                logger.warning(f"Failed to load keras model {p}: {e}")
        # folders that might be saved model dirs
        for d in glob.glob(os.path.join(models_dir, "*")):
            if os.path.isdir(d):
                # quick heuristic: contains assets, saved_model.pb or variables
                if any(os.path.exists(os.path.join(d, x)) for x in ("saved_model.pb", "assets", "variables")):
                    name = os.path.basename(d)
                    try:
                        models[name] = keras.models.load_model(d)
                        logger.info(f"Loaded keras model dir: {name}")
                    except Exception as e:
                        logger.warning(f"Failed to load keras dir {d}: {e}")
    else:
        logger.info("TensorFlow not available; skipping keras model loading.")
    return models

def prepare_test_data(test_csv, models_dir):
    # load artifacts
    preprocessor_path = os.path.join(models_dir, 'preprocessor.joblib')
    labelenc_path = os.path.join(models_dir, 'label_encoder.joblib')
    featureinfo_path = os.path.join(models_dir, 'feature_info.joblib')

    if not (os.path.exists(preprocessor_path) and os.path.exists(labelenc_path) and os.path.exists(featureinfo_path)):
        raise FileNotFoundError("Missing one of preprocessor.joblib / label_encoder.joblib / feature_info.joblib in models dir.")

    preprocessor = joblib.load(preprocessor_path)
    le = joblib.load(labelenc_path)
    feature_info = joblib.load(featureinfo_path)

    features = feature_info.get('features', [])
    numeric_features = feature_info.get('numeric_features', []) or []
    categorical_features = feature_info.get('categorical_features', []) or []

    # Build DataFrame for test set ----------------
    if test_csv:
        df = try_read_csv(test_csv)
        df = map_columns(df)
        # detect target col
        target_col = detect_target_column(df)
        if target_col:
            df['health_status'] = df[target_col].apply(lambda s: map_target_value_to_allowed(s, source_filename=test_csv))
        else:
            guessed = detect_health_label_from_file(os.path.basename(test_csv))
            df['health_status'] = guessed if guessed else 'Unknown'
        logger.info(f"Test file detected target column {target_col}; class counts: {df['health_status'].value_counts().to_dict()}")
    else:
        # try to load all CSVs in cwd and create a holdout test split
        csvs = sorted([f for f in glob.glob(os.path.join(os.getcwd(),"*.csv")) if os.path.isfile(f)])
        if not csvs:
            raise FileNotFoundError("No test CSV provided and no CSVs in current directory to build a test set from.")
        parts = []
        for f in csvs:
            try:
                tmp = try_read_csv(f)
                tmp = map_columns(tmp)
                target_col = detect_target_column(tmp)
                if target_col:
                    tmp['health_status'] = tmp[target_col].apply(lambda s: map_target_value_to_allowed(s, source_filename=f))
                else:
                    tmp['health_status'] = detect_health_label_from_file(os.path.basename(f)) or 'Unknown'
                parts.append(tmp)
            except Exception as e:
                logger.warning(f"Skipping CSV {f}: {e}")
        if not parts:
            raise FileNotFoundError("No usable CSVs found in cwd.")
        df = pd.concat(parts, ignore_index=True, sort=False)
        logger.info(f"Built dataset from CSVs; shape={df.shape}; class counts: {df['health_status'].value_counts().to_dict()}")

    # clean/test frame columns
    # ensure features exist
    for col in features:
        if col not in df.columns:
            df[col] = np.nan

    # coerce numeric features
    for nf in numeric_features:
        if nf in df.columns:
            df[nf] = pd.to_numeric(df[nf], errors='coerce')

    # categorical fill
    for cf in categorical_features:
        if cf in df.columns:
            df[cf] = df[cf].astype(str).where(df[cf].notna(), other="Unknown")

    # prepare X and y
    y = df['health_status'].astype(str).apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown').values
    # if label encoder classes don't match, warn
    logger.info(f"Label encoder classes: {list(le.classes_)}")
    # If y contains Unknown or classes not in le -> drop those rows
    valid_mask = [x in list(le.classes_) for x in y]
    if not any(valid_mask):
        raise ValueError("No rows in test set match the label_encoder classes.")
    df_valid = df.loc[valid_mask].copy()
    y_valid = df_valid['health_status'].values
    X_raw = df_valid[features].copy()
    try:
        X_proc = preprocessor.transform(X_raw)
        if hasattr(X_proc, "toarray"):
            X_proc = X_proc.toarray()
        else:
            X_proc = np.asarray(X_proc)
    except Exception as e:
        logger.error(f"Preprocessor.transform failed: {e}\n{traceback.format_exc()}")
        raise

    # map y via label encoder
    y_enc = le.transform([s if s in le.classes_ else 'Unknown' for s in y_valid])
    return X_proc, y_enc, le, features

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models-dir', default='models', help='directory with models and artifacts')
    parser.add_argument('--test-csv', default=None, help='optional path to a test CSV to evaluate on')
    args = parser.parse_args()

    models_dir = args.models_dir
    test_csv = args.test_csv

    if not os.path.exists(models_dir):
        logger.error(f"Models dir not found: {models_dir}")
        sys.exit(1)

    # prepare test data
    try:
        X_test, y_test, le, features = prepare_test_data(test_csv, models_dir)
        logger.info(f"Prepared test data: X_test shape {X_test.shape}, y_test length {len(y_test)}")
    except Exception as e:
        logger.error(f"Failed to prepare test data: {e}")
        sys.exit(1)

    # load models
    models = load_models_from_dir(models_dir)
    if not models:
        logger.error("No models found in models dir.")
        sys.exit(1)

    results = []
    # evaluate each model
    for name, mdl in models.items():
        logger.info(f"Evaluating model: {name}")
        try:
            # Keras models need special handling for shape
            if TF_AVAILABLE and isinstance(mdl, keras.Model):
                # if model input expects 3D (CNN/LSTM) and X_test is 2D -> reshape
                input_shape = mdl.input_shape
                X_in = X_test
                if len(input_shape) == 3 and X_test.ndim == 2:
                    X_in = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
                # predict probabilities if possible
                probs = mdl.predict(X_in, verbose=0)
                # probs -> may already be class indices if model used argmax layer; handle both
                if probs.ndim == 1 or probs.shape[1] == 1:
                    # single-dim output -> convert to discrete class predictions
                    y_pred = (probs > 0.5).astype(int).reshape(-1)
                else:
                    y_pred = np.argmax(probs, axis=1)
            else:
                # sklearn-like model
                if hasattr(mdl, "predict_proba"):
                    probs = mdl.predict_proba(X_test)
                    y_pred = np.argmax(probs, axis=1)
                else:
                    probs = None
                    y_pred = mdl.predict(X_test)
                    y_pred = np.asarray(y_pred).astype(int).reshape(-1)
            metrics = evaluate_preds(y_test, y_pred, labels=list(le.classes_))
            logger.info(f"Model {name} -> Accuracy: {metrics['accuracy']:.4f}, Macro-F1: {metrics['macro_f1']:.4f}")
            logger.info("Classification report:\n" + metrics['report'])
            logger.info("Confusion matrix:\n" + str(metrics['cm']))
            results.append({
                "model": name,
                "accuracy": metrics['accuracy'],
                "macro_f1": metrics['macro_f1'],
                "precision_macro": metrics['precision'],
                "recall_macro": metrics['recall'],
                "report": metrics['report']
            })
        except Exception as e:
            logger.error(f"Evaluation failed for model {name}: {e}\n{traceback.format_exc()}")
            results.append({"model": name, "error": str(e)})

    # save summary CSV
    out_df = pd.DataFrame(results)
    out_path = os.path.join(models_dir, "evaluation_results.csv")
    out_df.to_csv(out_path, index=False)
    logger.info(f"Wrote summary to {out_path}")

if __name__ == "__main__":
    main()
