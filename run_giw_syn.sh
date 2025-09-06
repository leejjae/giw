#!/usr/bin/env bash
set -euo pipefail

PY=python
OUT_ROOT="experiments_giw_syn"
DEVICE="cuda:0"

# Synthetic data sizes & params (원하시면 수정 가능)
N_SRC_POS=1000
N_SRC_U=5000
N_TGT_U=5000
D_IN=5
D_SP=20
SYN_GAMMA=0.5
SIGMA_IN2=0.05
SIGMA_SP2=1.0
NOISE_STD=0.001

EPOCHS=100
BATCH=256
LR=5e-4
STEP=100
GAMMA=0.1
WD=2e-3

priors=("0.5 0.5" "0.3 0.7" "0.7 0.3")
seeds=(43 44 45 46 47 48 49 50 51 52)

# 1) Runs
for prior in "${priors[@]}"; do
  read -r SRC_PRIOR TGT_PRIOR <<< "${prior}"
  for sd in "${seeds[@]}"; do
    OUTDIR="${OUT_ROOT}/prior_${SRC_PRIOR}_${TGT_PRIOR}/seed_${sd}"
    mkdir -p "${OUTDIR}"
    echo ">>> prior=(${SRC_PRIOR},${TGT_PRIOR}), seed=${sd}"
    ${PY} giw_syn.py \
      --seed ${sd} \
      --src_prior ${SRC_PRIOR} --tgt_prior ${TGT_PRIOR} \
      --n_src_pos ${N_SRC_POS} --n_src_u ${N_SRC_U} --n_tgt_u ${N_TGT_U} \
      --d_in ${D_IN} --d_sp ${D_SP} --syn_gamma ${SYN_GAMMA} \
      --sigma_in2 ${SIGMA_IN2} --sigma_sp2 ${SIGMA_SP2} \
      --noise_std ${NOISE_STD} \
      --num_epoch ${EPOCHS} --bs ${BATCH} --lr ${LR} --step ${STEP} --gamma ${GAMMA} --wd ${WD} \
      --device ${DEVICE} \
      --out_dir "${OUTDIR}"
  done
done

# 2) Aggregate summary
${PY} - <<'PYCODE'
import os, json, math, numpy as np

OUT_ROOT = "experiments_giw_syn"
priors = [(0.5,0.5),(0.3,0.7),(0.7,0.3)]
seeds = [43,44,45,46,47,48,49,50,51,52]

def filt(xs):
    return [x for x in xs if (x is not None) and not (isinstance(x,float) and math.isnan(x))]

def ms(xs):
    if not xs: return ("NaN","NaN")
    arr = np.array(xs, dtype=float)
    m = np.nanmean(arr)
    s = np.nanstd(arr, ddof=1) if arr.size > 1 else 0.0
    return (f"{m:.4f}", f"{s:.4f}")

lines = []
lines.append("Prior(src,tgt)\tacc_max(mean±std)\tmacro_f1_max(mean±std)\tauc_max(mean±std)")
for sp,tp in priors:
    accs,f1s,aucs = [],[],[]
    for sd in seeds:
        p = os.path.join(OUT_ROOT, f"prior_{sp}_{tp}", f"seed_{sd}", "run_result.json")
        if not os.path.exists(p): continue
        with open(p,'r') as f: d = json.load(f)
        accs.append(d.get("best_acc")); f1s.append(d.get("best_macro_f1")); aucs.append(d.get("best_auc"))
    acc_m, acc_s = ms(filt(accs))
    f1_m,  f1_s  = ms(filt(f1s))
    auc_m, auc_s = ms(filt(aucs))
    lines.append(f"({sp:.1f},{tp:.1f})\t{acc_m}±{acc_s}\t{f1_m}±{f1_s}\t{auc_m}±{auc_s}")

os.makedirs(OUT_ROOT, exist_ok=True)
out_path = os.path.join(OUT_ROOT, "summary_syn.txt")
with open(out_path, "w") as f: f.write("\n".join(lines))
print("\n".join(lines))
print(f"\n[Saved] {out_path}")
PYCODE
