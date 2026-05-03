


#!/usr/bin/env python3
"""
medical_multi_train_all_models.py

An enhanced, VSCode-friendly single-file pipeline that:
- Loads multiple CSVs from current directory and harmonizes columns
- Creates synthetic 'Healthy' rows to balance datasets
- Preprocesses features (imputation, scaling, one-hot)
- Trains multiple models:
    1) RandomForest (sklearn)
    2) LogisticRegression (sklearn)
    3) MLP (Keras)
    4) 1D-CNN on reshaped tabular features (Keras)
    5) LSTM (Keras)
- Evaluates each model on a hold-out test split with multiple metrics:
    * accuracy
    * macro/weighted precision, recall, F1
    * balanced accuracy
    * Cohen's kappa
    * Matthews correlation coefficient (MCC)
    * Hamming loss
    * macro Jaccard index
    * log loss
    * ROC-AUC (OVR, weighted; if probabilities are available)
- Prints a detailed classification report and confusion matrix
- Prints detailed mathematical equations for:
    * all evaluation metrics
    * each model family (RandomForest, LogisticRegression, MLP, CNN_1D, LSTM)
- Saves sklearn models with joblib and Keras models with model.save()
- Saves all metrics + equations to JSON file: models/model_metrics_and_equations.json
- Contains built-in sample profiles and runs saved models on them

Usage:
    python medical_multi_train_all_models.py --force-cpu
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Force CPU-only to avoid CUDA crashes on machines without GPUs
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")

import sys
import glob
import logging
import traceback
import re
import argparse
import json
from collections import Counter

# core packages
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    log_loss,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    hamming_loss,
    jaccard_score,
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import joblib

# optional imblearn
try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

# tensorflow / keras
TF_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except Exception as e:
    tf = None
    keras = None
    layers = None
    TF_AVAILABLE = False

# logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("medical_multi_models")
logger.setLevel(logging.INFO)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
import random
random.seed(RANDOM_STATE)
if TF_AVAILABLE:
    try:
        tf.random.set_seed(RANDOM_STATE)
    except Exception:
        pass

ALLOWED_CLASSES = ["Cardio", "Diabetes", "Obesity", "Liver", "Healthy"]

# ======================================================================
# Mathematical equations (metrics + model families)
# ======================================================================

METRIC_EQUATIONS = {
    "accuracy": (
        "Accuracy = (1/N) * Σ_{i=1}^N 𝟙(ŷ_i = y_i) = (TP + TN) / (TP + TN + FP + FN), "
        "where N is the number of samples and 𝟙(·) is the indicator function."
    ),
    "macro_precision": (
        "Macro Precision = (1/K) * Σ_{k=1}^K Precision_k, where "
        "Precision_k = TP_k / (TP_k + FP_k + ε), K is number of classes, "
        "TP_k and FP_k are true and false positives for class k."
    ),
    "macro_recall": (
        "Macro Recall = (1/K) * Σ_{k=1}^K Recall_k, where "
        "Recall_k = TP_k / (TP_k + FN_k + ε)."
    ),
    "macro_f1": (
        "Macro F1 = (1/K) * Σ_{k=1}^K F1_k, where "
        "F1_k = 2 * Precision_k * Recall_k / (Precision_k + Recall_k + ε)."
    ),
    "weighted_precision": (
        "Weighted Precision = Σ_{k=1}^K (n_k / N) * Precision_k, "
        "where n_k is the number of true samples of class k."
    ),
    "weighted_recall": (
        "Weighted Recall = Σ_{k=1}^K (n_k / N) * Recall_k."
    ),
    "weighted_f1": (
        "Weighted F1 = Σ_{k=1}^K (n_k / N) * F1_k."
    ),
    "balanced_accuracy": (
        "Balanced Accuracy = (1/K) * Σ_{k=1}^K TPR_k, where "
        "TPR_k = TP_k / (TP_k + FN_k + ε) (same as macro recall)."
    ),
    "cohen_kappa": (
        "Cohen's κ = (p_o - p_e) / (1 - p_e), where "
        "p_o is observed agreement and p_e is expected agreement by chance."
    ),
    "mcc": (
        "Matthews Correlation Coefficient (multiclass extension) = "
        "MCC = (Σ_{k} Σ_{l} Σ_{m} C_{kk} C_{lm} - C_{kl} C_{mk}) / "
        "sqrt((Σ_{k} t_k p_k) (Σ_{k} t_k n_k) (Σ_{k} p_k n_k) (Σ_{k} t_k p_k)), "
        "where C is confusion matrix, t_k is row sum, p_k is column sum, n_k = N - t_k."
    ),
    "hamming_loss": (
        "Hamming Loss = (1/N) * Σ_{i=1}^N 𝟙(ŷ_i ≠ y_i). "
        "For multiclass single-label, this is simply 1 - accuracy."
    ),
    "macro_jaccard": (
        "Macro Jaccard Index = (1/K) * Σ_{k=1}^K Jaccard_k, where "
        "Jaccard_k = TP_k / (TP_k + FP_k + FN_k + ε)."
    ),
    "log_loss": (
        "Log Loss = -(1/N) * Σ_{i=1}^N Σ_{k=1}^K 𝟙(y_i = k) * log(p_{i,k} + ε), "
        "where p_{i,k} is predicted probability for class k for sample i."
    ),
    "roc_auc_ovr_weighted": (
        "ROC-AUC (One-vs-Rest, Weighted) = Σ_{k=1}^K (n_k / N) * AUC_k, "
        "where AUC_k is the area under the ROC curve for class k treated as 'positive' vs rest."
    ),
}

MODEL_EQUATIONS = {
    "RandomForest": {
        "decision_tree": (
            "Each decision tree h_t(x) recursively splits input space using feature thresholds: "
            "at each node choose feature j and threshold θ to maximize impurity decrease "
            "(e.g., Gini: G = 1 - Σ_c p_c^2)."
        ),
        "random_forest": (
            "Random Forest prediction for classification:\n"
            "   ŷ = argmax_c (1/T) * Σ_{t=1}^T 𝟙(h_t(x) = c)\n"
            "where T is number of trees and h_t(x) is prediction of tree t."
        ),
    },
    "LogisticRegression": {
        "linear_scores": (
            "For multiclass logistic regression (softmax): z_k = w_k^T x + b_k for each class k."
        ),
        "softmax_probabilities": (
            "P(y = k | x) = exp(z_k) / Σ_{j=1}^K exp(z_j).\n"
            "Prediction: ŷ = argmax_k P(y = k | x)."
        ),
        "training_objective": (
            "Parameters {w_k, b_k} are learned by minimizing negative log-likelihood:\n"
            "   L = -(1/N) * Σ_{i=1}^N log P(y_i | x_i) + λ * ||w||^2  (with L2 regularization)."
        ),
    },
    "MLP": {
        "layer_transforms": (
            "Given input x, a feed-forward MLP with L hidden layers computes:\n"
            "   h^{(1)} = σ(W^{(1)} x + b^{(1)})\n"
            "   h^{(l)} = σ(W^{(l)} h^{(l-1)} + b^{(l)}) for l = 2..L\n"
            "   z = W^{(out)} h^{(L)} + b^{(out)}\n"
            "   P(y = k | x) = softmax_k(z)."
        ),
        "training": (
            "Weights are optimized by gradient descent / Adam to minimize cross-entropy loss:\n"
            "   L = -(1/N) * Σ_{i=1}^N log P(y_i | x_i)."
        ),
    },
    "CNN_1D": {
        "convolution": (
            "For 1D convolution with kernel size K and C_in→C_out channels:\n"
            "   y_{t,c_out} = σ( Σ_{c_in} Σ_{k=0}^{K-1} W_{c_out,c_in,k} * x_{t+k,c_in} + b_{c_out} )."
        ),
        "pooling": (
            "MaxPooling over time reduces dimensionality:\n"
            "   y_t = max_{τ ∈ window(t)} x_τ."
        ),
        "classifier_head": (
            "After convolutions + pooling, features are flattened / pooled then fed to dense layers:\n"
            "   h = σ(W_h * features + b_h),  z = W_out * h + b_out,  P(y|x) = softmax(z)."
        ),
    },
    "LSTM": {
        "gates": (
            "Standard LSTM cell at time t with input x_t and previous hidden state h_{t-1}, cell c_{t-1}:\n"
            "   i_t = σ(W_i x_t + U_i h_{t-1} + b_i)   (input gate)\n"
            "   f_t = σ(W_f x_t + U_f h_{t-1} + b_f)   (forget gate)\n"
            "   o_t = σ(W_o x_t + U_o h_{t-1} + b_o)   (output gate)\n"
            "   g_t = tanh(W_g x_t + U_g h_{t-1} + b_g) (candidate)\n"
            "   c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t\n"
            "   h_t = o_t ⊙ tanh(c_t)."
        ),
        "output": (
            "For sequence classification, final hidden state h_T is passed to dense + softmax:\n"
            "   z = W_out h_T + b_out,  P(y|x_{1:T}) = softmax(z)."
        ),
    },
}

# --- helpers for CSV reading and harmonization ---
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
            logger.debug(f"read failed {path} {enc}: {e}")
    logger.error(f"Could not read {path} with fallback encodings")
    return None


def map_columns(df):
    old_to_new = {}
    for c in df.columns:
        nc = normalize_colname(c)
        mapped = REVERSE_MAP.get(nc, nc)
        old_to_new[c] = mapped
    df = df.rename(columns=old_to_new)
    # normalize all columns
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
    """
    Map many possible label strings to the canonical ALLOWED_CLASSES.
    If source_filename is provided, interpret numeric flags (1/0/2 etc.) sensibly
    depending on dataset name (e.g. liver datasets often use 1/2).
    """
    if pd.isna(s):
        return "Unknown"
    st = str(s).strip().lower()

    # If filename explicitly indicates the dataset is liver/diabetes/obesity/CVD, interpret numeric flags.
    if source_filename:
        fn = str(source_filename).lower()
        # handle liver datasets that sometimes encode positive=1, negative=2 (or 0)
        if "liver" in fn or "hepatic" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Liver"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"

        # diabetes datasets: 1 -> Diabetes, 0/2 -> Healthy (some splits use 0/1, others 1/2)
        if "diab" in fn or "diabetes" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Diabetes"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"

        # obesity datasets
        if "obes" in fn or "obesity" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Obesity"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"

        # cardio/cvd datasets
        if "cvd" in fn or "cardio" in fn or "cardiovascular" in fn:
            if st in ("1", "1.0", "yes", "positive", "y", "true"):
                return "Cardio"
            if st in ("0", "0.0", "no", "negative", "n", "false", "2", "2.0"):
                return "Healthy"

    # general fallbacks:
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

# --- load & harmonize all CSVs in cwd ---

def find_csv_files():
    files = sorted([f for f in glob.glob(os.path.join(os.getcwd(),"*.csv")) if os.path.isfile(f)])
    if not files:
        logger.info("No CSV files found in current directory")
    else:
        logger.info(f"Found CSVs: {', '.join(os.path.basename(f) for f in files)}")
    return files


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

            if target_col:
                # show a small sample of unique values before mapping to help debug
                try:
                    sample_vals = df[target_col].dropna().unique()[:20].tolist()
                    logger.info(f"File {os.path.basename(f)}: sample unique values in '{target_col}': {sample_vals}")
                except Exception:
                    logger.debug(f"Could not sample values for {f} column {target_col}")

                try:
                    # IMPORTANT: pass source filename so mapping can interpret 0/1/2 correctly per dataset
                    df['health_status'] = df[target_col].apply(lambda s: map_target_value_to_allowed(s, source_filename=f))
                    if target_col in df.columns:
                        df = df.drop(columns=[target_col])
                except Exception:
                    logger.exception(f"Mapping target -> health_status failed for {f}; marking as Unknown")
                    df['health_status'] = 'Unknown'
            else:
                guessed = detect_health_label_from_file(os.path.basename(f))
                df['health_status'] = guessed if guessed else 'Unknown'

            datasets.append((f, df))
            logger.info(f"Harmonized {f} -> {df.shape}, class counts: {df['health_status'].value_counts().to_dict()}")
        except Exception as e:
            logger.error(f"Failed to load {f}: {e}\n{traceback.format_exc()}")
    return datasets

# --- evaluation helpers ---

def is_keras_model(obj):
    return TF_AVAILABLE and (tf is not None) and isinstance(obj, tf.keras.Model)


def evaluate_model(name, model, X_test, y_test, labels=None):
    """
    Compute predictions, many evaluation metrics, and return a rich result dict.
    Also logs accuracy and macro F1, classification report, and confusion matrix.
    """
    try:
        if is_keras_model(model):
            y_proba = model.predict(X_test, verbose=0)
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

    y_true = y_test

    # Basic metrics
    acc = accuracy_score(y_true, y_pred)

    # Macro and weighted precision/recall/F1
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    # Other metrics
    try:
        bal_acc = balanced_accuracy_score(y_true, y_pred)
    except Exception:
        bal_acc = None

    try:
        kappa = cohen_kappa_score(y_true, y_pred)
    except Exception:
        kappa = None

    try:
        mcc = matthews_corrcoef(y_true, y_pred)
    except Exception:
        mcc = None

    try:
        hamming = hamming_loss(y_true, y_pred)
    except Exception:
        hamming = None

    try:
        macro_jaccard = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
    except Exception:
        macro_jaccard = None

    # Log loss & ROC-AUC (only if probabilities available)
    roc_auc_ovr_weighted = None
    ll = None
    if y_proba is not None:
        try:
            # For multiclass, label indices are 0..(num_classes-1)
            unique_classes = np.unique(y_true)
            roc_auc_ovr_weighted = roc_auc_score(
                y_true,
                y_proba,
                multi_class='ovr',
                average='weighted',
                labels=unique_classes
            )
        except Exception:
            roc_auc_ovr_weighted = None
        try:
            ll = log_loss(y_true, y_proba, labels=unique_classes)
        except Exception:
            ll = None

    report = classification_report(
        y_true,
        y_pred,
        target_names=labels if labels is not None else None,
        zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    logger.info(f"=== {name} === Accuracy: {acc:.4f}, Macro F1: {f1_macro:.4f}")
    logger.info("Classification report:\n" + report)
    logger.info("Confusion matrix:\n" + str(cm))

    def _sf(x):
        return float(x) if x is not None else None

    metrics = {
        "accuracy": _sf(acc),
        "macro_precision": _sf(prec_macro),
        "macro_recall": _sf(rec_macro),
        "macro_f1": _sf(f1_macro),
        "weighted_precision": _sf(prec_weighted),
        "weighted_recall": _sf(rec_weighted),
        "weighted_f1": _sf(f1_weighted),
        "balanced_accuracy": _sf(bal_acc),
        "cohen_kappa": _sf(kappa),
        "mcc": _sf(mcc),
        "hamming_loss": _sf(hamming),
        "macro_jaccard": _sf(macro_jaccard),
        "log_loss": _sf(ll),
        "roc_auc_ovr_weighted": _sf(roc_auc_ovr_weighted),
    }

    return {
        "name": name,
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": cm,
    }

# --- model builders (Keras) ---

def build_mlp(input_dim, n_classes):
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(256, activation='relu')(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    m = keras.Model(inp, out)
    m.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return m


def build_cnn_1d(input_dim, n_classes):
    # reshape to (timesteps=input_dim, channels=1) for Conv1D
    inp = keras.Input(shape=(input_dim,1))
    x = layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inp)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    m = keras.Model(inp, out)
    m.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return m


def build_lstm(input_dim, n_classes):
    inp = keras.Input(shape=(input_dim,1))
    x = layers.LSTM(64, return_sequences=False)(inp)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    m = keras.Model(inp, out)
    m.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return m

# ======================================================================
# Saving metrics + equations
# ======================================================================

def save_metrics_and_equations(results, output_dir='models'):
    """
    Save per-model metrics + confusion matrices + equations to JSON.
    """
    os.makedirs(output_dir, exist_ok=True)

    models_block = {}
    for mname, res in results.items():
        cm = res.get("confusion_matrix", None)
        cm_list = cm.tolist() if hasattr(cm, "tolist") else None
        models_block[mname] = {
            "metrics": res.get("metrics", {}),
            "classification_report": res.get("classification_report", ""),
            "confusion_matrix": cm_list,
            "metric_equations": METRIC_EQUATIONS,
            "model_equations": MODEL_EQUATIONS.get(mname, {}),
        }

    summary = {
        "allowed_classes": ALLOWED_CLASSES,
        "models": models_block,
    }

    out_path = os.path.join(output_dir, "model_metrics_and_equations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved metrics + equations JSON -> {out_path}")


def log_all_equations_for_trained_models(results):
    """
    Log metric equations (shared) and model equations (per model) to console.
    """
    logger.info("="*80)
    logger.info("Mathematical equations for evaluation metrics (shared by all models):")
    logger.info("="*80)
    for mname, eq in METRIC_EQUATIONS.items():
        logger.info(f"[Metric: {mname}] {eq}")

    logger.info("="*80)
    logger.info("Mathematical equations for each trained model:")
    logger.info("="*80)
    for model_name in results.keys():
        logger.info(f"--- Model: {model_name} ---")
        meq = MODEL_EQUATIONS.get(model_name, {})
        if not meq:
            logger.info("No specific model equations defined for this model.")
            continue
        for title, text in meq.items():
            logger.info(f"[{title}] {text}")

# --- main training pipeline ---

def main(args):
    global IMBLEARN_AVAILABLE
    logger.info("Starting pipeline...")
    csv_files = find_csv_files()
    if not csv_files:
        logger.error("No CSVs present. The script will still attempt to run saved-model predictions if any artifacts exist.")

    datasets = load_and_harmonize(csv_files) if csv_files else []
    if not datasets and not os.path.exists('models'):
        logger.error('No datasets and no preexisting models -> nothing to do. Place CSVs in current folder and rerun.')
        return

    # merge all datasets
    if datasets:
        merged = pd.concat([df for _, df in datasets], ignore_index=True, sort=False)
    else:
        # if no datasets present but models exist, just run example predictions later
        merged = pd.DataFrame()

    # drop unneeded index-like cols
    for c in ['unnamed_0','unnamed','index']:
        if c in merged.columns:
            merged = merged.drop(columns=[c], errors='ignore')

    # coerce common numeric columns
    common_num = ['age','bmi','weight','height','glucose','hba1c','systolic_bp','diastolic_bp']
    for nm in common_num:
        if nm in merged.columns and not pd.api.types.is_numeric_dtype(merged[nm]):
            merged[nm] = pd.to_numeric(merged[nm], errors='coerce')

    # ensure health_status present
    if 'health_status' not in merged.columns:
        merged['health_status'] = 'Unknown'

    merged['health_status'] = merged['health_status'].astype(str).apply(lambda x: x.title() if pd.notna(x) else 'Unknown')
    merged['health_status'] = merged['health_status'].apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')

    # generate synthetic healthy rows to mitigate imbalance
    if not merged.empty:
        counts = merged['health_status'].value_counts().to_dict()
        logger.info('Class counts before synth: ' + str(counts))
        non_healthy_counts = [v for k,v in counts.items() if k in ALLOWED_CLASSES and k!='Healthy']
        median_count = int(np.median(non_healthy_counts)) if non_healthy_counts else 300
        synth_count = max(300, median_count)
    else:
        synth_count = 300

    # create numeric stats
    numeric_cols = merged.select_dtypes(include=[np.number]).columns.tolist() if not merged.empty else []
    numeric_stats = {}
    for col in numeric_cols:
        s = merged[col].dropna().astype(float)
        numeric_stats[col] = {
            'mean': float(s.mean()) if len(s)>0 else 0.0,
            'std': float(s.std(ddof=0)) if len(s)>0 else 1.0,
        }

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
        logger.info('After adding synthetic Healthy rows: ' + str(merged['health_status'].value_counts().to_dict()))

    # select features: drop free-text columns
    drop_like = [c for c in merged.columns if ('text' in c or 'note' in c or 'comment' in c)]
    features = [c for c in merged.columns if c != 'health_status' and c not in drop_like]
    if not features:
        logger.error('No features detected after filtering. Exiting.')
        return

    # detect numeric/categorical features
    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(merged[c])]
    categorical_features = [c for c in features if c not in numeric_features]

    # attempt to convert numeric-looking categorical strings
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

    # preprocessing pipelines
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    ohe_kwargs = {'handle_unknown': 'ignore'}
    try:
        ohe_kwargs['sparse_output'] = False
    except Exception:
        try:
            ohe_kwargs['sparse'] = False
        except Exception:
            pass
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(**ohe_kwargs)),
    ])

    transformers = []
    if numeric_features:
        transformers.append(('num', numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(('cat', categorical_transformer, categorical_features))
    preprocessor = ColumnTransformer(transformers, remainder='drop', sparse_threshold=0)

    # prepare data for modeling
    train_df = merged[merged['health_status'].isin(ALLOWED_CLASSES)].copy()
    if train_df.shape[0] == 0:
        logger.error('No rows for allowed classes found after harmonization. Cannot train.')
        return

    # downsample large classes to balanced target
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

    # fit preprocessor
    preprocessor.fit(X_raw)
    X_proc = preprocessor.transform(X_raw)
    if hasattr(X_proc, 'toarray'):
        try:
            X_proc = X_proc.toarray()
        except Exception:
            X_proc = np.asarray(X_proc)
    else:
        X_proc = np.asarray(X_proc)

    # label encoding
    le = LabelEncoder()
    le.fit(ALLOWED_CLASSES)
    y_mapped = y_raw.apply(lambda s: s if s in ALLOWED_CLASSES else 'Unknown')
    y_enc = le.transform(y_mapped.values)

    # balancing with SMOTE or bootstrap
    X_bal, y_bal = None, None
    if IMBLEARN_AVAILABLE:
        try:
            counts_enc = Counter(y_enc)
            up_target = max(target_n, max(counts_enc.values()))
            sampling_strategy = {
                cls: up_target for cls, cnt in counts_enc.items() if cnt < up_target
            }
            if sampling_strategy:
                sm = SMOTE(random_state=RANDOM_STATE, sampling_strategy=sampling_strategy)
                X_bal, y_bal = sm.fit_resample(X_proc, y_enc)
            else:
                X_bal, y_bal = X_proc.copy(), y_enc.copy()
        except Exception as e:
            logger.warning(f'SMOTE failed: {e}')
            IMBLEARN_AVAILABLE = False

    if not IMBLEARN_AVAILABLE:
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

    logger.info(
        'Final class counts after balancing: ' +
        str({ALLOWED_CLASSES[k]: int(v) for k,v in Counter(y_bal).items()})
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_bal,
        y_bal,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_bal,
    )
    logger.info(f'Train shape: {X_train.shape}, Test shape: {X_test.shape}')

    os.makedirs('models', exist_ok=True)

    results = {}

    # --- SKLEARN MODELS ---
    try:
        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        results['RandomForest'] = evaluate_model(
            'RandomForest', rf, X_test, y_test, labels=ALLOWED_CLASSES
        )
        joblib.dump(rf, 'models/random_forest.joblib')
        logger.info('Saved RandomForest -> models/random_forest.joblib')
    except Exception as e:
        logger.error(f'RF train failed: {e}')

    try:
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X_train, y_train)
        results['LogisticRegression'] = evaluate_model(
            'LogisticRegression', lr, X_test, y_test, labels=ALLOWED_CLASSES
        )
        joblib.dump(lr, 'models/logistic_regression.joblib')
        logger.info('Saved LogisticRegression -> models/logistic_regression.joblib')
    except Exception as e:
        logger.error(f'LogisticRegression failed: {e}')

    # --- KERAS MODELS (MLP, CNN, LSTM) ---
    if TF_AVAILABLE:
        try:
            n_classes = len(ALLOWED_CLASSES)
            input_dim = X_train.shape[1]

            # MLP
            mlp = build_mlp(input_dim, n_classes)
            mlp.fit(
                X_train, y_train,
                validation_split=0.15,
                epochs=12,
                batch_size=64,
                verbose=2,
            )
            results['MLP'] = evaluate_model(
                'MLP', mlp, X_test, y_test, labels=ALLOWED_CLASSES
            )
            mlp.save('models/keras_mlp.keras', include_optimizer=False)
            logger.info('Saved Keras MLP -> models/keras_mlp.keras')

            # CNN 1D: reshape data
            X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            X_test_cnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
            cnn = build_cnn_1d(input_dim, n_classes)
            cnn.fit(
                X_train_cnn, y_train,
                validation_split=0.15,
                epochs=10,
                batch_size=64,
                verbose=2,
            )
            results['CNN_1D'] = evaluate_model(
                'CNN_1D', cnn, X_test_cnn, y_test, labels=ALLOWED_CLASSES
            )
            cnn.save('models/keras_cnn1d.keras', include_optimizer=False)
            logger.info('Saved Keras CNN1D -> models/keras_cnn1d.keras')

            # LSTM
            lstm = build_lstm(input_dim, n_classes)
            lstm.fit(
                X_train_cnn, y_train,
                validation_split=0.15,
                epochs=8,
                batch_size=64,
                verbose=2,
            )
            results['LSTM'] = evaluate_model(
                'LSTM', lstm, X_test_cnn, y_test, labels=ALLOWED_CLASSES
            )
            lstm.save('models/keras_lstm.keras', include_optimizer=False)
            logger.info('Saved Keras LSTM -> models/keras_lstm.keras')

        except Exception as e:
            logger.error(f'Keras section failed: {e}\n{traceback.format_exc()}')
    else:
        logger.warning('TensorFlow not available; Keras models skipped.')

    # Save preprocessing artifacts
    try:
        joblib.dump(preprocessor, 'models/preprocessor.joblib')
        joblib.dump(le, 'models/label_encoder.joblib')
        joblib.dump(
            {
                'features': features,
                'numeric_features': numeric_features,
                'categorical_features': categorical_features,
            },
            'models/feature_info.joblib'
        )
        logger.info('Saved preprocessing artifacts to models/')
    except Exception as e:
        logger.warning(f'Failed to save preprocess artifacts: {e}')

    # ------------------------------------------------------------------
    # Save metrics + equations to JSON and log equations
    # ------------------------------------------------------------------
    if results:
        save_metrics_and_equations(results, output_dir='models')
        log_all_equations_for_trained_models(results)
    else:
        logger.warning("No results recorded; metrics/equations JSON not created.")

    # --- run sample profiles through saved models ---
    sample_profiles = [
        {"age":25, "bmi":22.0, "exercise":"high", "smoker":"no", "alcohol":"no", "sleep_hours":7, "diet_quality":"good"},
        {"age":48, "bmi":31.2, "exercise":"low", "smoker":"yes", "alcohol":"moderate", "sleep_hours":6, "diet_quality":"poor"},
        {"age":62, "bmi":28.0, "glucose":180, "hba1c":8.0, "exercise":"low", "smoker":"no", "alcohol":"no"},
        {"age":35, "bmi":26.5, "alcohol":"heavy", "exercise":"moderate", "smoker":"no", "sleep_hours":5}
    ]
    
    def run_saved_models_on_examples(example_profiles, artifact_dir='models'):
        
        logger.info('Running saved models on sample profiles...')

        preprocessor_path = os.path.join(artifact_dir, 'preprocessor.joblib')
        labelenc_path = os.path.join(artifact_dir, 'label_encoder.joblib')
        featureinfo_path = os.path.join(artifact_dir, 'feature_info.joblib')

        rf_path = os.path.join(artifact_dir, 'random_forest.joblib')
        lr_path = os.path.join(artifact_dir, 'logistic_regression.joblib')
        mlp_path = os.path.join(artifact_dir, 'keras_mlp.keras')
        cnn_path = os.path.join(artifact_dir, 'keras_cnn1d.keras')
        lstm_path = os.path.join(artifact_dir, 'keras_lstm.keras')

        # check artifacts
        missing = []
        for p in (preprocessor_path, labelenc_path, featureinfo_path):
            if not os.path.exists(p):
                missing.append(os.path.basename(p))
        if missing:
            logger.error(f"Missing artifacts: {missing}. Cannot run example predictions reliably.")
            return

        preprocessor = joblib.load(preprocessor_path)
        le = joblib.load(labelenc_path)
        feature_info = joblib.load(featureinfo_path)
        features = feature_info.get('features', [])
        numeric_features = feature_info.get('numeric_features', []) or []
        categorical_features = feature_info.get('categorical_features', []) or []

        class_names = list(le.classes_)
        logger.info(f"Using label encoder classes: {class_names}")

        # load models that exist
        models = {}
        if os.path.exists(rf_path):
            try:
                models['RandomForest'] = joblib.load(rf_path)
                logger.info("Loaded RandomForest")
            except Exception as e:
                logger.warning(f"Failed to load RandomForest: {e}")
        if os.path.exists(lr_path):
            try:
                models['LogisticRegression'] = joblib.load(lr_path)
                logger.info("Loaded LogisticRegression")
            except Exception as e:
                logger.warning(f"Failed to load LogisticRegression: {e}")
        if TF_AVAILABLE:
            if os.path.exists(mlp_path):
                try:
                    models['MLP'] = keras.models.load_model(mlp_path)
                    logger.info("Loaded Keras MLP")
                except Exception as e:
                    logger.warning(f"Failed to load Keras MLP: {e}")
            if os.path.exists(cnn_path):
                try:
                    models['CNN_1D'] = keras.models.load_model(cnn_path)
                    logger.info("Loaded Keras CNN1D")
                except Exception as e:
                    logger.warning(f"Failed to load Keras CNN1D: {e}")
            if os.path.exists(lstm_path):
                try:
                    models['LSTM'] = keras.models.load_model(lstm_path)
                    logger.info("Loaded Keras LSTM")
                except Exception as e:
                    logger.warning(f"Failed to load Keras LSTM: {e}")

        if not models:
            logger.error("No models found to run. Exiting example runner.")
            return

        # prepare DataFrame of examples
        ex_df = pd.DataFrame(example_profiles).copy()
        # keep original expected column aside
        if 'expected' not in ex_df.columns:
            logger.warning("Examples do not include 'expected' label; proceeding without expected values.")
            ex_df['expected'] = None

        # ensure all feature columns exist
        for col in features:
            if col not in ex_df.columns:
                ex_df[col] = np.nan
        ex_df = ex_df[features + ['expected']] if 'expected' not in features else ex_df[features]

        # coerce numeric features
        for nf in numeric_features:
            if nf in ex_df.columns:
                ex_df[nf] = pd.to_numeric(ex_df[nf], errors='coerce')

        # categorical fill
        for cf in categorical_features:
            if cf in ex_df.columns:
                ex_df[cf] = ex_df[cf].astype(str).where(ex_df[cf].notna(), other="Unknown")

        # final object -> str fill
        for col in ex_df.columns:
            if ex_df[col].dtype == object:
                ex_df[col] = ex_df[col].fillna("Unknown").astype(str)

        # transform
        try:
            X_ex = preprocessor.transform(ex_df[features])
            if hasattr(X_ex, "toarray"):
                try:
                    X_ex = X_ex.toarray()
                except Exception:
                    X_ex = np.asarray(X_ex)
            else:
                X_ex = np.asarray(X_ex)
        except Exception as e:
            logger.error(f"Preprocessor.transform failed: {e}\n{traceback.format_exc()}")
            return

        # helper to format probs
        def format_probs(probs_row):
            probs = np.asarray(probs_row).reshape(-1)
            pairs = [(class_names[i], float(probs[i])) for i in range(len(probs))]
            pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
            return pairs_sorted

        # Run each model and print results
        for mname, mdl in models.items():
            print("\n" + "="*70)
            print(f"MODEL: {mname}")
            print("="*70)
            try:
                if is_keras_model(mdl):
                    # For keras, need to reshape for CNN/LSTM if required
                    if mname in ('CNN_1D','LSTM'):
                        inp = X_ex.reshape((X_ex.shape[0], X_ex.shape[1], 1))
                    else:
                        inp = X_ex
                    probs = mdl.predict(inp, verbose=0)
                    preds_idx = np.argmax(probs, axis=1)
                else:
                    if hasattr(mdl, "predict_proba"):
                        probs = mdl.predict_proba(X_ex)
                        preds_idx = np.argmax(probs, axis=1)
                    else:
                        probs = None
                        preds_idx = mdl.predict(X_ex)
                        preds_idx = np.asarray(preds_idx).astype(int).reshape(-1)

                # print each example
                for i in range(X_ex.shape[0]):
                    inp_dict = example_profiles[i].copy()
                    expected = inp_dict.pop('expected', None)
                    print(f"\nExample #{i+1}")
                    print("- Input (provided keys):")
                    # print relevant keys (limit wide prints)
                    display_items = {k:v for k,v in inp_dict.items() if k in features or k=='expected'}
                    for k,v in display_items.items():
                        print(f"   {k}: {v}")
                    pred_idx = int(preds_idx[i])
                    pred_label = class_names[pred_idx] if 0 <= pred_idx < len(class_names) else str(pred_idx)
                    print(f"   Expected label : {expected}")
                    print(f"   Predicted label: {pred_label}")
    
                    # probabilities
                    if probs is not None:
                        row_probs = probs[i]
                        formatted = format_probs(row_probs)
                        # show top 3 probs
                        topk = formatted[:min(5, len(formatted))]
                        print("   Probabilities (top -> bottom):")
                        for lab, p in topk:
                            print(f"      {lab:10s}: {p*100:6.2f}%")
                        top_lab, top_p = formatted[0]
                        conf = "very high" if top_p >= 0.9 else "high" if top_p >= 0.75 else "moderate" if top_p >= 0.5 else "low"
                        print(f"   Interpretation : Model thinks '{top_lab}' with {conf} confidence ({top_p*100:.1f}%).")
                    else:
                        print("   Probabilities not available for this model.")
            except Exception as e:
                logger.error(f"Prediction error for model {mname}: {e}\n{traceback.format_exc()}")

    run_saved_models_on_examples(sample_profiles, artifact_dir='models')

    logger.info('Pipeline finished.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--force-cpu', action='store_true', help='force CPU by setting CUDA_VISIBLE_DEVICES to empty')
    args = parser.parse_args()
    if args.force_cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    main(args)
