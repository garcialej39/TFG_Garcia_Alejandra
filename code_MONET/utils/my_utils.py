import os
import glob
import re
import random
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from tqdm import tqdm
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    f1_score,
)


def _norm_key(name):
    """MONET: normaliza nombres de archivo / IDs del Excel para poder compararlos.
    'APC193-COR-001-AC' y 'APC193-COR-001_AC.npy' -> 'APC193_COR_1_AC'"""
    s = unicodedata.normalize("NFKC", str(name)).strip()
    s = re.sub(r"\.npy$", "", s, flags=re.IGNORECASE).upper()
    s = re.sub(r"[\s\-_\.]+", "_", s).strip("_")
    s = re.sub(r"\d+", lambda m: str(int(m.group())), s)
    return s


def _build_npy_map(npy_folder):
    """MONET: {clave_normalizada: ruta .npy}.
    - Los '*.npy:Zone.Identifier' no terminan en .npy y no se leen.
    - Si un segmento tiene 'X.npy', 'X_1.npy' y 'X_2.npy', se usa solo 'X.npy'
      (los archivos con sufijo _1/_2 se ignoran)."""
    mapping = {}
    for fpath in sorted(glob.glob(os.path.join(npy_folder, "*.npy"))):
        key = _norm_key(os.path.basename(fpath))
        if re.search(r"_(RECTUM|AC|TC|DC|SC)_\d+$", key):
            continue
        if key in mapping:
            print(f"[WARN] Duplicate key {key}. Keeping first file.")
            continue
        mapping[key] = fpath
    return mapping


def _load_patient_labels(dataset_file):
    """MONET: etiquetas por paciente desde la hoja 'PACIENTE' (columnas 'R. HIST', 'R. ENDO')."""
    df = pd.read_excel(dataset_file, sheet_name="PACIENTE")
    df.columns = [str(c).strip() for c in df.columns]

    label_map = {}
    for _, row in df.iterrows():
        pat_id = str(row["PATIENT"]).strip()
        r_endos = row["R. ENDO"]
        r_hist = row["R. HIST"]

        if pd.isna(r_endos) or pd.isna(r_hist):
            print(f"[WARN] Missing label for patient {pat_id}. Skipping.")
            continue

        label_map[pat_id] = {
            "R_ENDOS": int(r_endos),
            "R_HIST" : int(r_hist),
        }

    return label_map


def load_data(
    dataset_file,
    target,
    endo_encoder,
    histo_encoder,
    folder,
    data_modality="histo_only",
    label_level="patient",
):
    """MONET-JPN: hoja 'MUESTRA' (una fila por segmento). El mismo 'ID' da nombre al
    .npy de endoscopia y de histología. Devuelve, como el original, una lista de
    (emb_endo, emb_histo, label, pat_id) por segmento.

    label_level="patient" (original): cada segmento lleva la etiqueta del paciente.
    label_level="segment": cada segmento lleva su propia etiqueta
        R_HIST  -> PHRI del segmento == 0 ;  R_ENDOS -> PICASSO del segmento < 4
        La etiqueta del paciente es el mínimo de sus segmentos (se comprueba abajo).
    """
    if label_level not in ["patient", "segment"]:
        raise ValueError(f"Unknown label_level: {label_level}")
    if target not in ["R_HIST", "R_ENDOS"]:
        raise ValueError(f"Unknown target: {target}")

    label_map = _load_patient_labels(dataset_file)
    print(f"[INFO] Loaded labels for {len(label_map)} patients.")

    dataframe = pd.read_excel(dataset_file, sheet_name="MUESTRA")
    dataframe.columns = [str(c).strip() for c in dataframe.columns]
    list_id = dataframe["ID"].values
    list_pat = dataframe["PATIENT"].values
    list_phri = dataframe["PHRI"].values
    list_picasso = dataframe["PICASSO"].values

    need_endo  = data_modality in ["endo_only", "fusion"]
    need_histo = data_modality in ["histo_only", "fusion"]

    endo_map = {}
    histo_map = {}

    if need_endo:
        endo_map = _build_npy_map(os.path.join(folder, "endoscopy", endo_encoder))
        print(f"[INFO] Endoscopy embeddings found: {len(endo_map)}")

    if need_histo:
        histo_map = _build_npy_map(os.path.join(folder, "histology", histo_encoder))
        print(f"[INFO] Histology embeddings found: {len(histo_map)}")

    data  = []
    skipped = 0

    for i, sample_id in enumerate(tqdm(list_id, desc="Loading embeddings")):
        pat_id = str(list_pat[i]).strip()

        if pat_id not in label_map:
            print(f"[WARN] Patient {pat_id} not found in label sheet.")
            skipped += 1
            continue

        label = label_map[pat_id][target]
        if label_level == "segment":
            label = int(list_phri[i] == 0) if target == "R_HIST" else int(list_picasso[i] < 4)
        key = _norm_key(sample_id)

        if need_endo:
            fn_endo = endo_map.get(key)
            if fn_endo is None:
                print(f"[WARN] Missing endoscopy file for {sample_id}")
                skipped += 1
                continue
        else:
            fn_endo = None

        if need_histo:
            fn_histo = histo_map.get(key)
            if fn_histo is None:
                print(f"[WARN] Missing histology file for {sample_id}")
                skipped += 1
                continue
        else:
            fn_histo = None

        emb_endo  = np.load(fn_endo)  if need_endo  else None
        emb_histo = np.load(fn_histo) if need_histo else None

        data.append((emb_endo, emb_histo, label, pat_id))

    labels = np.array([d[2] for d in data])

    if label_level == "segment":
        # comprobación: min(etiquetas de segmento) == etiqueta del paciente (hoja PACIENTE)
        seg_min = {}
        for d in data:
            seg_min[d[3]] = min(seg_min.get(d[3], 1), d[2])
        bad = [p for p, v in seg_min.items() if v != label_map[p][target]]
        if bad:
            print(f"[WARN] min(segment labels) != patient label for: {bad}")
        print(f"[INFO] Label level     : segment (patient label = min of its segments)")

    print(f"[INFO] Target          : {target}")
    print(f"[INFO] Loaded samples  : {len(data)}")
    print(f"[INFO] Skipped samples : {skipped}")
    print(f"[INFO] Patients        : {len(set(d[3] for d in data))}")
    print(f"[INFO] Class 0 active  : {(labels == 0).sum()}")
    print(f"[INFO] Class 1 remission: {(labels == 1).sum()}")

    return data


def aggregate_patient_predictions(predictions):
    """
    Agrega predicciones por paciente usando worst-segment rule:
    prob_class1 del paciente = min(prob recto, prob sigma).
    """
    df = pd.DataFrame(predictions)

    agg_dict = {
        "true_label" : ("true_label",  "min"),   # = etiqueta del paciente (también con label_level segment)
        "prob_class1": ("prob_class1", "min"),
        "n_segments" : ("prob_class1", "count"),
    }

    if "fold" in df.columns:
        agg_dict["folds"] = (
            "fold", lambda x: ",".join(map(str, sorted(set(x))))
        )

    patient_df = (
        df.groupby("pat_id")
        .agg(**agg_dict)
        .reset_index()
    )

    patient_df["pred_label"] = (patient_df["prob_class1"] >= 0.5).astype(int)

    return patient_df


def find_optimal_threshold(y_true, y_prob, tie="first"):
    """tie="first" (original): ante empates se queda el primer umbral (puede dar 0.01).
    tie="median": ante empates, el umbral central de los empatados (se usa con --inner_val)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    best_threshold = 0.5
    best_bal_acc   = -1.0
    all_t, all_bal = [], []

    for t in np.arange(0.01, 1.00, 0.01):
        y_pred = (y_prob >= t).astype(int)
        cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
        TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        sens = TP / max(TP + FN, 1)
        spec = TN / max(TN + FP, 1)
        bal  = (sens + spec) / 2
        all_t.append(round(float(t), 2))
        all_bal.append(bal)
        if bal > best_bal_acc:
            best_bal_acc   = bal
            best_threshold = round(float(t), 2)

    if tie == "median":
        tied = [t for t, b in zip(all_t, all_bal) if np.isclose(b, best_bal_acc)]
        best_threshold = tied[len(tied) // 2]

    return best_threshold, best_bal_acc


def compute_binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]

    accuracy = (TP + TN) / max(TP + TN + FP + FN, 1)
    sensitivity = TP / max(TP + FN, 1)
    specificity = TN / max(TN + FP, 1)
    bal_acc = (sensitivity + specificity) / 2
    precision = TP / max(TP + FP, 1)
    npv = TN / max(TN + FN, 1)

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")

    try:
        f1 = f1_score(y_true, y_pred, pos_label=1)
    except Exception:
        f1 = float("nan")

    return {
        "Accuracy" : round(float(accuracy),   4),
        "BAL_ACC" : round(float(bal_acc),     4),
        "Sensitivity" : round(float(sensitivity), 4),
        "Specificity" : round(float(specificity), 4),
        "Precision" : round(float(precision),   4),
        "NPV" : round(float(npv),         4),
        "F1" : round(float(f1),          4),
        "AUC" : round(float(auc),         4),
        "TP" : int(TP),
        "FN" : int(FN),
        "TN" : int(TN),
        "FP" : int(FP),
        "threshold" : round(float(threshold),   2),
        "confusion_matrix": cm,
    }


def compute_metrics_from_labels(y_true, y_prob, y_pred):
    """Como compute_binary_metrics, pero con las predicciones ya binarizadas
    (cada fold con su propio umbral). La AUC usa y_prob."""
    m = compute_binary_metrics(y_true, np.asarray(y_pred).astype(float), threshold=0.5)
    try:
        m["AUC"] = round(float(roc_auc_score(np.asarray(y_true).astype(int), np.asarray(y_prob).astype(float))), 4)
    except Exception:
        m["AUC"] = float("nan")
    m["threshold"] = float("nan")
    return m


def plot_figures(
    train_acc_epoch,
    val_acc_epoch,
    train_loss_epoch,
    val_loss_epoch,
    train_bal_acc_epoch,
    val_bal_acc_epoch,
    run_name,
):
    os.makedirs("./local_data/results", exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(train_loss_epoch, label="Train loss")
    plt.plot(val_loss_epoch,   label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"./local_data/results/loss_{run_name}.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(train_acc_epoch,     label="Train accuracy")
    plt.plot(val_acc_epoch,       label="Val accuracy")
    plt.plot(train_bal_acc_epoch, label="Train balanced accuracy")
    plt.plot(val_bal_acc_epoch,   label="Val balanced accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"./local_data/results/curves_{run_name}.png")
    plt.close()


def plot_confmx(conf_matrix, run_name, classes=(0, 1)):
    os.makedirs("./local_data/results", exist_ok=True)

    conf_matrix = np.asarray(conf_matrix)
    TP_diag     = np.diag(conf_matrix)
    FN_diag     = np.sum(conf_matrix, axis=1) - TP_diag

    with np.errstate(divide="ignore", invalid="ignore"):
        recalls = TP_diag / (TP_diag + FN_diag)
        recalls = np.nan_to_num(recalls)

    bal_acc = np.mean(recalls)

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        conf_matrix,
        annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"BAL_ACC = {bal_acc:.4f}")
    plt.tight_layout()
    plt.savefig(f"./local_data/results/cfmx_{run_name}.png")
    plt.close()


def set_random_seeds(seed_value=42):
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.manual_seed(seed_value)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False