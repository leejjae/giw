# giw_syn.py (robust against empty val1 & kernel width issues)
import os, json, random, argparse, math
from typing import Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm import tqdm

from syn_dataset import make_syn_loaders  # (src_dataset, tgt_dataset)
from model_giw import VectorNet
from loss_giw import PUloss
from kmm import kmm
from utils_giw import *  # get_activation, get_feature, val_split 등 (기존 코드 재사용)

# ------------------ Args ------------------
def get_args():
    p = argparse.ArgumentParser()
    # GIW 학습 하이퍼파라미터
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--step', type=int, default=100)
    p.add_argument('--gamma', type=float, default=0.1)
    p.add_argument('--wd', type=float, default=2e-3)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--num_epoch', type=int, default=100)
    p.add_argument('--seed', type=int, default=43)

    # Synthetic data 구성
    p.add_argument('--n_src_pos', type=int, default=1000)
    p.add_argument('--n_src_u', type=int, default=5000)
    p.add_argument('--n_tgt_u', type=int, default=5000)
    p.add_argument('--src_prior', type=float, default=0.5)
    p.add_argument('--tgt_prior', type=float, default=0.5)
    p.add_argument('--d_in', type=int, default=5)
    p.add_argument('--d_sp', type=int, default=20)
    p.add_argument('--syn_gamma', type=float, default=0.5)       # data gen gamma
    p.add_argument('--sigma_in2', type=float, default=0.05)
    p.add_argument('--sigma_sp2', type=float, default=1.0)
    p.add_argument('--noise_std', type=float, default=1e-3)
    p.add_argument('--same_noise', action='store_true')

    # 기타
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--out_dir', type=str, default='experiments_giw_syn/tmp')
    return p.parse_args()

# ------------------ Utils ------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def get_device(want: str) -> torch.device:
    if torch.cuda.is_available():
        return torch.device(want if want.startswith('cuda') else 'cuda')
    return torch.device('cpu')

class WithIndex(Dataset):
    """(x, y_true_pm1, y_flag) -> (x, y_true_pm1, y_flag, idx) as torch tensors"""
    def __init__(self, base_ds):
        self.base = base_ds
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y_true, y_flag = self.base[idx]   # syn_dataset: flag=1(P) or 0(U) on source; 0 on target
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        else:
            x = x.to(dtype=torch.float32)
        if not torch.is_tensor(y_true):
            y_true = torch.tensor(y_true, dtype=torch.int64)
        else:
            y_true = y_true.to(dtype=torch.int64)
        if not torch.is_tensor(y_flag):
            y_flag = torch.tensor(y_flag, dtype=torch.int64)
        else:
            y_flag = y_flag.to(dtype=torch.int64)
        return x, y_true, y_flag, torch.tensor(idx, dtype=torch.long)

@torch.no_grad()
def evaluate_epoch(net: torch.nn.Module, loader, device: torch.device) -> Tuple[float,float,float]:
    net.eval()
    ys, preds, scores = [], [], []
    for x, y_true_pm1, _, _ in loader:
        x = x.to(device, non_blocking=True)
        y_true_pm1 = y_true_pm1.to(device)
        z = net(x).view(-1)
        s = z.detach().cpu().numpy()
        y01 = (y_true_pm1.detach().cpu().numpy() == 1).astype(int)
        p01 = (s > 0).astype(int)
        ys.append(y01); preds.append(p01); scores.append(s)
    if not ys:
        return float('nan'), float('nan'), float('nan')
    y = np.concatenate(ys); yhat = np.concatenate(preds); sc = np.concatenate(scores)
    acc = accuracy_score(y, yhat)
    mf1 = f1_score(y, yhat, average='macro')
    auc = roc_auc_score(y, sc) if len(np.unique(y)) == 2 else float('nan')
    return acc, mf1, auc

def build_model(input_dim: int, src_prior: float, device: torch.device):
    net = VectorNet(dim=input_dim).to(device)
    src_puloss = PUloss(prior=src_prior)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=args.step, gamma=args.gamma)
    gamma = 8 if input_dim <= 100 else 3000
    threshold = 0.1 if input_dim <= 100 else 1e-6
    return src_puloss, net, opt, sch, gamma, threshold

def safe_kernel_width(l_tr_cpu: torch.Tensor) -> float:
    """배치가 작거나 분산이 작아 quantile이 0/NaN이 되는 상황을 방지."""
    n = l_tr_cpu.shape[0]
    if n < 2:
        return 1.0
    dists = torch.cdist(l_tr_cpu, l_tr_cpu)
    tril = dists[torch.tril_indices(n, n, offset=-1).unbind()]
    if tril.numel() == 0:
        return 1.0
    sigma = torch.quantile(tril, q=0.5).item()
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    return float(sigma)

def compute_kmm_weights(l_tr_np: np.ndarray, l_val1_np: np.ndarray, sigma: float, n_batch: int, device: torch.device) -> torch.Tensor:
    """
    - l_val1이 비면 균일 가중치 반환
    - sigma가 비정상이면 기본값 1.0 사용
    - 반환 텐서는 device로
    """
    if l_val1_np is None or l_val1_np.size == 0:
        w = np.ones((n_batch, 1), dtype=np.float32)
    else:
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = 1.0
        try:
            coef = kmm(l_tr_np, l_val1_np, sigma)
            w = np.asarray(coef, dtype=np.float32)
        except Exception:
            # 어떤 이유로든 실패 시 균일 가중치로 fallback
            w = np.ones((n_batch, 1), dtype=np.float32)

    w_t = torch.from_numpy(w).float().to(device)
    w_t = (w_t / (w_t.sum() + 1e-12)) * n_batch
    return w_t

# ------------------ Main ------------------
def main(args):
    set_seed(args.seed)
    device = get_device(args.device)

    # 1) Synthetic datasets -> DataLoaders
    src_ds, tgt_ds = make_syn_loaders(
        n_src_pos=args.n_src_pos, n_src_u=args.n_src_u, n_tgt_u=args.n_tgt_u,
        src_prior=args.src_prior, tgt_prior=args.tgt_prior,
        d_in=args.d_in, d_sp=args.d_sp, gamma=args.syn_gamma,
        sigma_in2=args.sigma_in2, sigma_sp2=args.sigma_sp2,
        seed=args.seed, noise_std=args.noise_std, same_noise=args.same_noise
    )
    train_loader = DataLoader(WithIndex(src_ds), batch_size=args.bs, shuffle=True,  drop_last=False, pin_memory=True)
    test_loader  = DataLoader(WithIndex(tgt_ds), batch_size=args.bs, shuffle=False, drop_last=False, pin_memory=True)

    input_dim = args.d_in + args.d_sp
    src_puloss, net, opt, scheduler, giw_gamma, giw_threshold = build_model(input_dim, args.src_prior, device)

    # 2) Pre-train
    for _ in tqdm(range(20), desc="Pre-train"):
        for x_tr, _, y_flag, _ in train_loader:
            net.train()
            x_tr = x_tr.to(device, non_blocking=True)
            y_flag = y_flag.to(device)
            pos_idx, unl_idx = (y_flag == 1), (y_flag == 0)
            z_tr = net(x_tr)
            l_tr = src_puloss(z_tr, pos_idx, unl_idx)
            risk = l_tr[pos_idx].mean() + l_tr[unl_idx].mean()
            opt.zero_grad(); risk.backward(); opt.step()

    # 3) GIW 준비
    net.fc1.register_forward_hook(get_activation('fc1'))
    fe_tr, fe_val, index_val = get_feature(net, train_loader, test_loader)
    val_dic, alpha = val_split(fe_tr, fe_val, index_val, gamma=giw_gamma, threshold=giw_threshold)

    # 4) Epoch-wise train + eval
    best = {"acc":-1.0,"macro_f1":-1.0,"auc":-1.0,"acc_epoch":-1,"macro_f1_epoch":-1,"auc_epoch":-1}
    hist_acc, hist_f1, hist_auc = [], [], []

    for epoch in range(args.num_epoch):
        for x_tr, _, y_flag, _ in train_loader:
            # ----- we-step -----
            net.eval()
            net.to(device)
            x_tr = x_tr.to(device, non_blocking=True)
            y_flag = y_flag.to(device)
            pos_idx, unl_idx = (y_flag == 1), (y_flag == 0)

            z_tr = net(x_tr)
            l_tr = src_puloss(z_tr, pos_idx, unl_idx).reshape(-1, 1)

            # validation split
            x_val, y_true_pm1, _, val_idx = next(iter(test_loader))
            x_val = x_val.to(device, non_blocking=True)
            y_true_pm1 = y_true_pm1.to(device)
            split_labels = [bool(val_dic[i.item()]) for i in val_idx]
            split_mask = torch.tensor(split_labels, dtype=torch.bool, device=device)

            x_val1, y_val1_true = x_val[split_mask], y_true_pm1[split_mask]
            x_val2, y_val2_true = x_val[~split_mask], y_true_pm1[~split_mask]

            # l_val1 (val1이 비면 빈 array 유지 → 아래 compute_kmm_weights에서 처리)
            if x_val1.shape[0] > 0:
                with torch.no_grad():
                    l_val1_t = src_puloss(net(x_val1), (y_val1_true == 1), (y_val1_true == -1)).reshape(-1, 1)
                    l_val1 = l_val1_t.detach().cpu().numpy()
            else:
                l_val1 = np.empty((0, 1), dtype=np.float32)

            # KMM: kernel width & weights
            n_batch = len(x_tr)
            with torch.no_grad():
                ltr_cpu = l_tr.detach().cpu()
                sigma = safe_kernel_width(ltr_cpu)
                l_tr_np = ltr_cpu.numpy()

            w = compute_kmm_weights(l_tr_np, l_val1, sigma, n_batch, device)

            # ----- wc-step -----
            net.train()
            z_tr = net(x_tr)
            l_tr_wc = src_puloss(z_tr, pos_idx, unl_idx)
            loss_pos = (w[pos_idx] * l_tr_wc[pos_idx]).sum() / (w[pos_idx].sum() + 1e-12)
            loss_unl = (w[unl_idx] * l_tr_wc[unl_idx]).sum() / (w[unl_idx].sum() + 1e-12)
            l_tr_wc_weighted = loss_pos + loss_unl

            # val2 risk
            z_val2 = net(x_val2)
            val2_pos_idx = (y_val2_true == 1)
            val2_unl_idx = (y_val2_true == -1)
            l_val2_ = src_puloss(z_val2, val2_pos_idx, val2_unl_idx)
            l_val2 = l_val2_[val2_pos_idx].mean() + l_val2_[val2_unl_idx].mean()

            loss = alpha * l_tr_wc_weighted + (1.0 - alpha) * l_val2
            opt.zero_grad(); loss.backward(); opt.step()

        scheduler.step()

        # === eval on target ===
        acc, mf1, auc = evaluate_epoch(net, test_loader, device)
        hist_acc.append(acc); hist_f1.append(mf1); hist_auc.append(auc)
        if acc > best["acc"]: best["acc"], best["acc_epoch"] = acc, epoch+1
        if mf1 > best["macro_f1"]: best["macro_f1"], best["macro_f1_epoch"] = mf1, epoch+1
        if (not np.isnan(auc)) and (auc > best["auc"]): best["auc"], best["auc_epoch"] = auc, epoch+1

    # 5) 저장
    os.makedirs(args.out_dir, exist_ok=True)
    out = {
        "seed": args.seed,
        "src_prior": args.src_prior, "tgt_prior": args.tgt_prior,
        "best_acc": float(best["acc"]), "best_macro_f1": float(best["macro_f1"]), "best_auc": float(best["auc"]),
        "best_acc_epoch": int(best["acc_epoch"]), "best_macro_f1_epoch": int(best["macro_f1_epoch"]), "best_auc_epoch": int(best["auc_epoch"]),
        "history": {"acc":[float(x) for x in hist_acc], "macro_f1":[float(x) for x in hist_f1],
                    "auc":[(float(x) if not np.isnan(x) else float('nan')) for x in hist_auc]}
    }
    with open(os.path.join(args.out_dir, "run_result.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {os.path.join(args.out_dir, 'run_result.json')}")

if __name__ == "__main__":
    args = get_args()
    main(args)
