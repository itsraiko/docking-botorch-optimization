"""
BoTorch ile VinaCUDA Scoring Fonksiyonu Optimizasyonu
======================================================
Amaç: weight_gauss1, weight_gauss2, weight_repulsion,
      weight_hydrophobic, weight_hydrogen, weight_rot
      parametrelerini ROC AUC'u maximize edecek şekilde optimize et.

Döngü:
  1. N_INIT rastgele parametre kombinasyonu dockla → AUC hesapla
  2. GP modeli bu veriden öğren
  3. EI acquisition function ile en umut verici kombinasyonu seç
  4. O kombinasyonla dockla → AUC hesapla → modeli güncelle
  5. Tekrarla
"""

import os
import glob
import subprocess
import numpy as np
import torch
import json
from datetime import datetime
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import ExpectedImprovement
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine

# ─────────────────────────────────────────────
# AYARLAR
# ─────────────────────────────────────────────
RECEPTOR          = "/home/egealtun/alican/receptor.pdbqt"
ACTIVES_DIR       = "/home/egealtun/alican/actives_pdbqt"
INACTIVES_DIR     = "/home/egealtun/alican/inactives_pdbqt"
RESULTS_BASE      = "/home/egealtun/alican/bo_weights_results"
LOG_FILE          = "/home/egealtun/alican/bo_weights_log.json"

CENTER_X, CENTER_Y, CENTER_Z = 125.07, 103.21, -42.65
SIZE_X,   SIZE_Y,   SIZE_Z   = 20, 20, 20

N_INIT       = 10    # rastgele başlangıç
N_BO         = 90    # BO iterasyonu
N_TOTAL      = N_INIT + N_BO

# ─────────────────────────────────────────────
# PARAMETRE UZAYI
# Varsayılan değerlerin ±50% etrafında arama
# ─────────────────────────────────────────────
PARAM_NAMES = [
    "weight_gauss1",
    "weight_gauss2",
    "weight_repulsion",
    "weight_hydrophobic",
    "weight_hydrogen",
    "weight_rot",
]

# [min, max] — varsayılan etrafında makul aralıklar
PARAM_BOUNDS = torch.tensor([
    [-0.017790,    -0.053369  ],   # weight_gauss1      default: -0.035579
    [-0.002578,    -0.012890  ],   # weight_gauss2      default: -0.005156
    [-0.420123,    1.260368  ],   # weight_repulsion   default:  0.840245
    [-0.017535,    -0.052604  ],   # weight_hydrophobic default: -0.035069
    [-0.293720,    -0.881159  ],   # weight_hydrogen    default: -0.587439
    [0.006431,    0.087690  ],   # weight_rot         default:  0.058460
], dtype=torch.double).T   # shape: [2, 6]

os.makedirs(RESULTS_BASE, exist_ok=True)


# ─────────────────────────────────────────────
# YARDIMCI FONKSİYONLAR
# ─────────────────────────────────────────────

def params_from_unit(x):
    """[0,1]^6 birim küpünden gerçek parametre değerlerine çevir."""
    low  = PARAM_BOUNDS[0]
    high = PARAM_BOUNDS[1]
    return low + x * (high - low)


def run_screening(params, iteration_dir):
    """
    Verilen ağırlık parametreleriyle tüm kütüphaneyi dockla.
    Aktif ve inaktif ligandların affinity skorlarını döndür.
    """
    os.makedirs(iteration_dir, exist_ok=True)

    weight_args = []
    for name, val in zip(PARAM_NAMES, params):
        weight_args += [f"--{name}", f"{val:.8f}"]

    active_out_dir   = os.path.join(iteration_dir, "actives")
    inactive_out_dir = os.path.join(iteration_dir, "inactives")
    os.makedirs(active_out_dir,   exist_ok=True)
    os.makedirs(inactive_out_dir, exist_ok=True)

    scores_active   = _dock_directory(ACTIVES_DIR,   active_out_dir,   weight_args)
    scores_inactive = _dock_directory(INACTIVES_DIR, inactive_out_dir, weight_args)

    return scores_active, scores_inactive


def _dock_directory(ligand_dir, out_dir, weight_args):
    """Bir klasördeki tüm ligandları tek subprocess ile dockla, affinity listesi döndür."""
    cmd = [
        "udp",
        "--receptor",         RECEPTOR,
        "--ligand_dir", ligand_dir,
        "--dir",        out_dir,
        "--center_x", str(CENTER_X),
        "--center_y", str(CENTER_Y),
        "--center_z", str(CENTER_Z),
        "--size_x",   str(SIZE_X),
        "--size_y",   str(SIZE_Y),
        "--size_z",   str(SIZE_Z),
    ] + weight_args

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.stdout.strip():
        print(f"    [UDP stdout] {result.stdout.strip()[:400]}")
    if result.stderr.strip():
        print(f"    [UDP stderr] {result.stderr.strip()[:400]}")

    if result.returncode != 0:
        print(f"    [WARN] Batch docking failed (returncode={result.returncode}) for {ligand_dir}")
        return []

    out_files = sorted(glob.glob(os.path.join(out_dir, "*.pdbqt")))
    print(f"    [DEBUG] {out_dir}: {len(out_files)} output dosyası bulundu")

    scores = []
    for out_path in out_files:
        aff = _parse_affinity(out_path)
        if aff is not None:
            scores.append(aff)
    return scores


def _parse_affinity(out_path):
    """PDBQT çıktı dosyasından ilk affinity skorunu oku."""
    try:
        with open(out_path) as f:
            for line in f:
                parts = line.split()
                # REMARK VINA RESULT:    -7.100      0.000      0.000
                if len(parts) >= 4 and parts[0] == "REMARK" and parts[1] == "VINA" and parts[2] == "RESULT:":
                    return float(parts[3])
    except Exception as e:
        print(f"    [WARN] Parse error for {out_path}: {e}")
    return None


def compute_auc(scores_active, scores_inactive):
    """ROC AUC hesapla."""
    all_scores = scores_active + scores_inactive
    all_labels = [1] * len(scores_active) + [0] * len(scores_inactive)

    if len(set(all_labels)) < 2:
        return 0.5

    # Affinity negatif → daha negatif = daha iyi → ters çevir
    all_scores_neg = [-s for s in all_scores]
    return roc_auc_score(all_labels, all_scores_neg)


def fit_model(X_norm, Y):
    model = SingleTaskGP(X_norm, Y)
    mll   = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


def normalize_X(X, bounds):
    low  = bounds[0]
    high = bounds[1]
    return (X - low) / (high - low)


def save_plots(log_entries, best_scores_act, best_scores_inact, best_auc):
    """Mevcut durumla grafikleri çiz ve kaydet."""
    if not log_entries:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- Sol: ROC eğrisi (en iyi parametre seti) ---
    ax = axes[0]
    if best_scores_act and best_scores_inact:
        all_scores = best_scores_act + best_scores_inact
        all_labels = [1] * len(best_scores_act) + [0] * len(best_scores_inact)
        scores_neg = [-s for s in all_scores]
        fpr, tpr, _ = roc_curve(all_labels, scores_neg)
        ax.plot(fpr, tpr, color="steelblue", lw=2,
                label=f"En iyi model  (AUC = {best_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Rastgele (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Eğrisi — En İyi Parametre Seti")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # --- Sağ: AUC ilerlemesi ---
    ax2 = axes[1]
    iters = [e["iteration"] for e in log_entries]
    aucs  = [e["auc"]       for e in log_entries]
    colors = ["steelblue" if e["phase"] == "init" else "darkorange"
              for e in log_entries]
    ax2.scatter(iters, aucs, c=colors, zorder=3)
    ax2.plot(iters, aucs, color="gray", lw=1, zorder=2)
    best_running = [max(aucs[:k+1]) for k in range(len(aucs))]
    ax2.plot(iters, best_running, color="red", lw=2, linestyle="--",
             label="En iyi AUC")
    ax2.axvline(x=N_INIT + 0.5, color="black", lw=1, linestyle=":", alpha=0.6)
    ax2.text(N_INIT + 0.6, min(aucs) - 0.005, "BO başladı", fontsize=8, alpha=0.7)
    legend_els = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue",
               markersize=8, label="Random init"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="darkorange",
               markersize=8, label="BO iterasyonu"),
        Line2D([0], [0], color="red", lw=2, linestyle="--", label="En iyi AUC"),
    ]
    ax2.legend(handles=legend_els, loc="lower right")
    ax2.set_xlabel("İterasyon")
    ax2.set_ylabel("ROC AUC")
    ax2.set_title("AUC İlerlemesi")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_BASE, "bo_results.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  [Grafik güncellendi: {plot_path}]")


# ─────────────────────────────────────────────
# ANA DÖNGÜ
# ─────────────────────────────────────────────

print("=" * 65)
print("BoTorch ile VinaCUDA Parametre Optimizasyonu")
print(f"Toplam iterasyon: {N_TOTAL} ({N_INIT} random + {N_BO} BO)")
print("=" * 65)

train_X   = []   # parametre vektörleri [0,1]^6
train_Y   = []   # AUC skorları
best_auc  = -1
best_params = None
best_scores_act   = []
best_scores_inact = []
log_entries = []

# Varsayılan parametreleri de ilk noktalardan biri olarak ekle
default_params = torch.tensor([
    -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 0.058460
], dtype=torch.double)

# ─── AŞAMA 1: Random başlangıç (Sobol dizisi + varsayılan) ───

print(f"\n{'─'*65}")
print(f"AŞAMA 1: {N_INIT} rastgele parametre kombinasyonu")
print(f"{'─'*65}")

sobol = SobolEngine(dimension=6, scramble=True, seed=42)
sobol_points = sobol.draw(N_INIT - 1).double()  # N_INIT-1 Sobol + 1 varsayılan

# Varsayılan parametreyi [0,1] uzayına normalize et
default_unit = normalize_X(default_params, PARAM_BOUNDS)
init_points  = torch.cat([default_unit.unsqueeze(0), sobol_points], dim=0)

for i, x_unit in enumerate(init_points):
    params = params_from_unit(x_unit).tolist()
    iter_dir = os.path.join(RESULTS_BASE, f"iter_{i+1:02d}_init")

    print(f"\n[{i+1}/{N_INIT}] Parametreler:")
    for name, val in zip(PARAM_NAMES, params):
        print(f"  {name:<22}: {val:.6f}")

    t0 = datetime.now()
    scores_act, scores_inact = run_screening(params, iter_dir)
    elapsed = (datetime.now() - t0).seconds

    auc_val = compute_auc(scores_act, scores_inact)
    print(f"  → AUC: {auc_val:.4f}  |  Aktif: {len(scores_act)}  |  "
          f"İnaktif: {len(scores_inact)}  |  Süre: {elapsed}s")

    train_X.append(x_unit.tolist())
    train_Y.append(auc_val)

    if auc_val > best_auc:
        best_auc          = auc_val
        best_params       = params
        best_scores_act   = scores_act
        best_scores_inact = scores_inact
        print(f"  ★ Yeni en iyi AUC!")

    log_entries.append({
        "iteration": i + 1,
        "phase": "init",
        "params": dict(zip(PARAM_NAMES, params)),
        "auc": auc_val,
        "elapsed_s": elapsed,
    })
    save_plots(log_entries, best_scores_act, best_scores_inact, best_auc)
    with open(LOG_FILE, "w") as f:
        json.dump(log_entries, f, indent=2)

# ─── AŞAMA 2: Bayesian Optimization ───

print(f"\n{'─'*65}")
print(f"AŞAMA 2: {N_BO} BO iterasyonu")
print(f"{'─'*65}")

X_tensor = torch.tensor(train_X, dtype=torch.double)
Y_tensor = torch.tensor(train_Y, dtype=torch.double).unsqueeze(-1)

for i in range(N_BO):
    iter_num = N_INIT + i + 1
    print(f"\n[{iter_num}/{N_TOTAL}] BO iterasyonu {i+1}/{N_BO}")

    # GP modeli eğit
    model = fit_model(X_tensor, Y_tensor)

    # Expected Improvement
    best_f = Y_tensor.max()
    EI     = ExpectedImprovement(model=model, best_f=best_f)

    # [0,1]^6 üzerinde grid arama (1000 aday)
    candidate_pool = torch.rand(1000, 6, dtype=torch.double)
    with torch.no_grad():
        ei_vals = EI(candidate_pool.unsqueeze(1))

    best_idx  = ei_vals.argmax().item()
    x_next    = candidate_pool[best_idx]
    params    = params_from_unit(x_next).tolist()
    iter_dir  = os.path.join(RESULTS_BASE, f"iter_{iter_num:02d}_bo")

    print(f"  Seçilen parametreler (EI={ei_vals[best_idx].item():.4f}):")
    for name, val in zip(PARAM_NAMES, params):
        print(f"  {name:<22}: {val:.6f}")

    t0 = datetime.now()
    scores_act, scores_inact = run_screening(params, iter_dir)
    elapsed = (datetime.now() - t0).seconds

    auc_val = compute_auc(scores_act, scores_inact)
    print(f"  → AUC: {auc_val:.4f}  |  Aktif: {len(scores_act)}  |  "
          f"İnaktif: {len(scores_inact)}  |  Süre: {elapsed}s")

    # Güncelle
    X_tensor = torch.cat([X_tensor, x_next.unsqueeze(0)], dim=0)
    Y_tensor = torch.cat([Y_tensor,
                          torch.tensor([[auc_val]], dtype=torch.double)], dim=0)

    if auc_val > best_auc:
        best_auc          = auc_val
        best_params       = params
        best_scores_act   = scores_act
        best_scores_inact = scores_inact
        print(f"  ★ Yeni en iyi AUC!")

    log_entries.append({
        "iteration": iter_num,
        "phase": "bo",
        "params": dict(zip(PARAM_NAMES, params)),
        "auc": auc_val,
        "elapsed_s": elapsed,
        "ei": ei_vals[best_idx].item(),
    })
    save_plots(log_entries, best_scores_act, best_scores_inact, best_auc)
    with open(LOG_FILE, "w") as f:
        json.dump(log_entries, f, indent=2)


# ─────────────────────────────────────────────
# SONUÇ
# ─────────────────────────────────────────────

print(f"\n{'=' * 65}")
print("OPTİMİZASYON TAMAMLANDI")
print("=" * 65)
print(f"En iyi AUC: {best_auc:.4f}")
print(f"\nEn iyi parametreler:")
for name, val in zip(PARAM_NAMES, best_params):
    print(f"  --{name} {val:.8f}")

print(f"\nTüm iterasyonlar:")
print(f"{'İter':>4}  {'AUC':>7}  {'Aşama':<6}  Parametreler özeti")
print("-" * 65)
for entry in log_entries:
    p = entry["params"]
    print(f"  {entry['iteration']:>2}   {entry['auc']:.4f}  "
          f"{entry['phase']:<6}  "
          f"g1={p['weight_gauss1']:.4f} "
          f"rep={p['weight_repulsion']:.3f} "
          f"hyd={p['weight_hydrophobic']:.4f}")

with open(LOG_FILE, "w") as f:
    json.dump(log_entries, f, indent=2)
print(f"\nDetaylı log: {LOG_FILE}")

# En iyi parametrelerle config dosyası oluştur
best_config = os.path.join(RESULTS_BASE, "best_weights_config.txt")
with open(best_config, "w") as f:
    f.write(f"receptor = {RECEPTOR}\n")
    f.write(f"center_x = {CENTER_X}\ncenter_y = {CENTER_Y}\ncenter_z = {CENTER_Z}\n")
    f.write(f"size_x = {SIZE_X}\nsize_y = {SIZE_Y}\nsize_z = {SIZE_Z}\n")
    for name, val in zip(PARAM_NAMES, best_params):
        f.write(f"{name} = {val:.8f}\n")
print(f"En iyi config: {best_config}")

print(f"Grafik: {os.path.join(RESULTS_BASE, 'bo_results.png')}")
