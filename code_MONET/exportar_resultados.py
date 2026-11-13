"""
exportar_resultados.py — Recoge los resultados de los experimentos por semillas
(protocolo del TFG) de los logs y los guarda en un Excel, junto con una copia de los logs.

Uso (en el contenedor):
    python exportar_resultados.py
Crea /workspace/export_MONET_semillas/ con:
    resultados_MONET_semillas.xlsx   (hojas: Resumen, Por fold, KD vs baseline, Ablacion alpha)
    logs/code_MONET_2/*.log          (con Xavier)
    logs/code_MONET_noinit/*.log     (sin Xavier)
"""
import glob
import os
import re
import shutil

import numpy as np
import pandas as pd

BASE = os.environ.get("MONET_BASE", "/workspace")
FOLDERS = {"code_MONET_2": "Con Xavier", "code_MONET_noinit": "Sin Xavier"}
OUT = os.path.join(BASE, "export_MONET_semillas")
PATTERN = "tfg_*.log"


def parse_log(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    name = os.path.basename(path)
    run = re.search(r"^Run\s*:\s*(\S+)", txt, re.M)
    run = run.group(1) if run else ""

    if run.startswith("hinton_kd"):
        modelo = "KD (GastroNet + teacher CONCH)"
    elif run.startswith("histo_only"):
        modelo = "Histología CONCH"
    elif run.startswith("endo_only"):
        modelo = "Endoscopia GastroNet (baseline)"
    else:
        modelo = "?"

    seed = re.search(r"seed(\d+)", run)
    alpha = re.search(r"_a([\d.]+)_", run)
    temp = re.search(r"_T([\d.]+)_", run)

    row = {
        "log": name,
        "run_name": run,
        "modelo": modelo,
        "teacher": ("Xavier (de code_MONET_2)" if "teacherXavier" in name
                    else ("mismo que la carpeta" if modelo.startswith("KD") else "")),
        "semilla": int(seed.group(1)) if seed else None,
        "alpha": float(alpha.group(1)) if alpha else None,
        "T": float(temp.group(1)) if temp else None,
        "terminado": "[DONE]" in txt,
    }

    m = re.search(r"Mean AUC\s*:\s*([\d.]+)\s*±\s*([\d.]+)", txt)
    if m:
        row["AUC media folds"], row["AUC desv. folds"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"Mean BAL_ACC\s*:\s*([\d.]+)\s*±\s*([\d.]+)", txt)
    if m:
        row["BACC media folds"], row["BACC desv. folds"] = float(m.group(1)), float(m.group(2))

    folds = []
    best = re.findall(r"Best checkpoint: epoch=(\d+), val_AUC=([\d.]+)", txt)
    thr = re.findall(r"\[FOLD (\d)\] (?:Optimal threshold|Threshold from internal val)=([\d.]+)", txt)
    res = re.findall(r"\[FOLD (\d)\] (?:TEST )?BAL_ACC=([\d.]+) \| AUC=([\d.na]+) \| "
                     r"Sens=([\d.]+) \| Spec=([\d.]+)", txt)
    thr = dict(thr)
    for i, (f, bacc, auc, sens, spec) in enumerate(res):
        folds.append({
            "log": name, "modelo": modelo, "semilla": row["semilla"],
            "alpha": row["alpha"], "T": row["T"], "fold": int(f),
            "mejor época": int(best[i][0]) if i < len(best) else None,
            "AUC val (selección)": float(best[i][1]) if i < len(best) else None,
            "umbral": float(thr[f]) if f in thr else None,
            "AUC": float(auc) if auc != "nan" else None,
            "BACC": float(bacc), "Sens.": float(sens), "Esp.": float(spec),
        })
    # Sensibilidad y especificidad: media ± desviación de los folds (como en el TFG)
    for key, col in [("Sens.", "Sens."), ("Esp.", "Esp.")]:
        v = np.array([f[key] for f in folds], dtype=float)
        if len(v):
            row[f"{col} media folds"] = round(float(v.mean()), 4)
            row[f"{col} desv. folds"] = round(float(v.std()), 4)
    return row, folds


rows, fold_rows = [], []
os.makedirs(OUT, exist_ok=True)
for folder, init in FOLDERS.items():
    logs = sorted(glob.glob(os.path.join(BASE, folder, "logs", PATTERN)))
    dst = os.path.join(OUT, "logs", folder)
    os.makedirs(dst, exist_ok=True)
    for path in logs:
        shutil.copy2(path, dst)
        r, f = parse_log(path)
        r = {"carpeta": folder, "inicialización": init, **r}
        rows.append(r)
        fold_rows += [{"carpeta": folder, "inicialización": init, **x} for x in f]
    print(f"[{folder}] {len(logs)} logs copiados en {dst}")

res = pd.DataFrame(rows).sort_values(["inicialización", "modelo", "alpha", "T", "semilla"], na_position="first")
folds = pd.DataFrame(fold_rows)

# KD vs baseline: misma inicialización y semilla; KD con alpha=0.5, T=4 y el teacher de su carpeta
cmp_rows = []
for (init, folder) in [(v, k) for k, v in FOLDERS.items()]:
    sub = res[(res["inicialización"] == init) & res["terminado"]]
    for s in sorted(sub["semilla"].dropna().unique()):
        b = sub[(sub["modelo"].str.startswith("Endoscopia")) & (sub["semilla"] == s)]
        h = sub[(sub["modelo"].str.startswith("Histología")) & (sub["semilla"] == s)]
        k = sub[(sub["modelo"].str.startswith("KD")) & (sub["semilla"] == s) & (sub["alpha"] == 0.5)
                & (sub["T"] == 4.0) & (sub["teacher"] == "mismo que la carpeta")]
        if b.empty or k.empty:
            continue
        b, k = b.iloc[0], k.iloc[0]
        cmp_rows.append({
            "inicialización": init, "semilla": int(s),
            "Histología AUC media": h.iloc[0].get("AUC media folds") if not h.empty else None,
            "Histología BACC media": h.iloc[0].get("BACC media folds") if not h.empty else None,
            "Baseline AUC media": b["AUC media folds"], "Baseline BACC media": b["BACC media folds"],
            "KD AUC media": k["AUC media folds"], "KD BACC media": k["BACC media folds"],
            "Dif. AUC (KD - baseline)": round(k["AUC media folds"] - b["AUC media folds"], 4),
            "Dif. BACC (KD - baseline)": round(k["BACC media folds"] - b["BACC media folds"], 4),
        })
cmp = pd.DataFrame(cmp_rows)
summary_rows = []
for init, g in cmp.groupby("inicialización"):
    row = {"inicialización": init, "semilla": f"media ± desv. ({len(g)} semillas)"}
    for c in [c for c in cmp.columns if c not in ("inicialización", "semilla")]:
        v = pd.to_numeric(g[c], errors="coerce").dropna()
        row[c] = f"{v.mean():.3f} ± {v.std(ddof=0):.3f}" if len(v) else ""
    row["KD gana (AUC)"] = f"{int((g['Dif. AUC (KD - baseline)'] > 0).sum())}/{len(g)}"
    summary_rows.append(row)
cmp = pd.concat([cmp, pd.DataFrame(summary_rows)], ignore_index=True)

abl = res[res["modelo"].str.startswith("KD")][[
    "inicialización", "semilla", "alpha", "T", "teacher", "AUC media folds", "AUC desv. folds",
    "BACC media folds", "BACC desv. folds", "Sens. media folds", "Esp. media folds", "log"]]

notas = pd.DataFrame({"Nota": [
    "Protocolo del TFG: 5-fold StratifiedGroupKFold por paciente; checkpoint (mejor AUC) y umbral (máx. BACC) "
    "elegidos en el fold evaluado; etiqueta de paciente; regla del peor segmento; ABMIL; 50 épocas.",
    "Métrica principal: media ± desviación de los 5 folds (como en el TFG).",
    "Todas las métricas son la media (y la desviación) de los 5 folds, calculadas por paciente en cada fold.",
    "Con Xavier = code_MONET_2 (inicialización original); Sin Xavier = code_MONET_noinit (líneas nn.init comentadas).",
    "KD vs baseline compara, para cada semilla, el baseline con el KD (alpha = 0.5, T = 4) cuyo teacher es la "
    "histología de la misma carpeta y semilla.",
]})

xlsx = os.path.join(OUT, "resultados_MONET_semillas.xlsx")
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    cmp.to_excel(w, sheet_name="KD vs baseline", index=False)
    res.to_excel(w, sheet_name="Resumen", index=False)
    folds.to_excel(w, sheet_name="Por fold", index=False)
    abl.to_excel(w, sheet_name="Ablacion KD", index=False)
    notas.to_excel(w, sheet_name="Notas", index=False)
    for ws in w.book.worksheets:
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
        ws.freeze_panes = "A2"

print(f"\nExcel guardado en {xlsx}")
print(cmp.to_string(index=False))
