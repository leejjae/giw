#!/usr/bin/env bash
set -euo pipefail

# ===== 사용자 설정 =====
PY=python
GPU="cuda:1"                 # giw.py --device 로 전달
OUT_ROOT="experiments_giw"   # 실행/집계 공통 루트
EPOCHS=100                   # giw.py --num_epoch
BATCH=256
LR=5e-4
STEP=100
GAMMA=0.1
WD=2e-3

pairs=(
  "mnist usps"
  "mnist svhn"
  "cifar cifarv2"
  "cifar cifar10c"
  "cifar cinic"
)
priors=(
  "0.5 0.5"
  "0.3 0.7"
  "0.7 0.3"
)
seeds=(42 43 44 45 46)

# ===== 1) 전 실험 실행 =====
for pair in "${pairs[@]}"; do
  read -r TR TE <<< "${pair}"
  for prior in "${priors[@]}"; do
    read -r SRC_PRIOR TGT_PRIOR <<< "${prior}"
    for SEED in "${seeds[@]}"; do
      OUTDIR="${OUT_ROOT}/${TR}_to_${TE}/prior_${SRC_PRIOR}_${TGT_PRIOR}/seed_${SEED}"
      mkdir -p "${OUTDIR}"
      echo ">>> Run: ${TR} -> ${TE}, prior=(${SRC_PRIOR},${TGT_PRIOR}), seed=${SEED}"
      ${PY} giw.py \
        --train_dataset "${TR}" \
        --test_dataset "${TE}" \
        --src_prior ${SRC_PRIOR} \
        --tgt_prior ${TGT_PRIOR} \
        --seed ${SEED} \
        --num_epoch ${EPOCHS} \
        --bs ${BATCH} \
        --lr ${LR} \
        --step ${STEP} \
        --gamma ${GAMMA} \
        --wd ${WD} \
        --device ${GPU} \
        --out_dir "${OUTDIR}"
    done
  done
done

# ===== 2) 집계: summary_es.txt (Early Stopping 기준) =====
${PY} - <<'PYCODE'
import os, json, math, numpy as np

OUT_ROOT = "experiments_giw"
pairs = [
  ("mnist","usps"),
  ("mnist","svhn"),
  ("cifar","cifarv2"),
  ("cifar","cifar10c"),
  ("cifar","cinic"),
]
priors = [(0.5,0.5),(0.3,0.7),(0.7,0.3)]
seeds = [42,43,44,45,46]

def filt(xs):
    return [x for x in xs if (x is not None) and (not (isinstance(x,float) and math.isnan(x)))]

def ms(xs):
    if len(xs)==0: return ("NaN","NaN")
    arr = np.array(xs, dtype=float)
    mean = np.nanmean(arr)
    std  = np.nanstd(arr, ddof=1) if len(arr)>1 else 0.0
    return (f"{mean:.4f}", f"{std:.4f}")

lines = []
lines.append("Pair\tPrior(src,tgt)\tACC@ES(mean±std)\tMacroF1@ES(mean±std)\tAUC@ES(mean±std)")

for tr, te in pairs:
    for (sp,tp) in priors:
        accs, f1s, aucs = [], [], []
        for sd in seeds:
            path = os.path.join(OUT_ROOT, f"{tr}_to_{te}", f"prior_{sp}_{tp}", f"seed_{sd}", "run_result.json")
            if not os.path.exists(path):
                continue
            with open(path, "r") as f:
                d = json.load(f)
            accs.append(d.get("es_acc", None))
            f1s.append(d.get("es_macro_f1", None))
            aucs.append(d.get("es_auc", None))
        accs = filt(accs); f1s = filt(f1s); aucs = filt(aucs)
        acc_m, acc_s = ms(accs)
        f1_m,  f1_s  = ms(f1s)
        auc_m, auc_s = ms(aucs)
        lines.append(f"{tr}->{te}\t({sp:.1f},{tp:.1f})\t{acc_m}±{acc_s}\t{f1_m}±{f1_s}\t{auc_m}±{auc_s}")

os.makedirs(OUT_ROOT, exist_ok=True)
out_path = os.path.join(OUT_ROOT, "summary_es.txt")
with open(out_path, "w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
print(f"\n[Saved] {out_path}")
PYCODE
