import os
import json
import torch
import numpy as np
from torch.utils.data import TensorDataset
import torchvision.transforms as transforms
import random
import argparse
from tqdm import tqdm
from typing import Tuple
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from dataloader import *
from model_giw import BananaNet, VectorNet, MNISTNet, CIFARNet
from loss_giw import PUloss
from kmm import kmm
from utils_giw import *

parser = argparse.ArgumentParser()
parser.add_argument('--lr', type=float, default=0.0005)
parser.add_argument('--step', type=float, default=100)
parser.add_argument('--gamma', type=float, default=0.1)
parser.add_argument('--wd', type=float, default=0.002)
parser.add_argument('--bs', type=int, default=256)
parser.add_argument('--num_epoch', type=int, default=100)
parser.add_argument('--seed', type=int, default=42)

parser.add_argument('--train_dataset', type=str, default='banana')
parser.add_argument('--test_dataset', type=str, default='banana')
parser.add_argument('--src_prior', type=float, default=0.5)
parser.add_argument('--tgt_prior', type=float, default=0.5)

parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--out_dir', type=str, default='experiments_giw/tmp')

args = parser.parse_args()
device = torch.device(args.device if torch.cuda.is_available() else "cpu")

def set_seed(seed=args.seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def build_model(train_dataset, src_prior, dim=100):
    if train_dataset == 'mnist':
        net = MNISTNet(); gamma = 3000; threshold = 1e-6
    elif train_dataset == 'cifar':
        net = CIFARNet(); gamma = 3000; threshold = 1e-7
    elif train_dataset == 'banana':
        net = BananaNet(dim=dim); gamma = 1000; threshold = 1e-4
    else:
        net = VectorNet(dim=dim); gamma = 1000; threshold = 1e-4

    net = net.to(device)
    src_puloss = PUloss(prior=src_prior)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=args.step, gamma=args.gamma)
    assert all(p.device == device for p in net.parameters()), "Model params not on target device"
    return src_puloss, net, opt, scheduler, gamma, threshold

@torch.no_grad()
def evaluate_epoch(net: torch.nn.Module, loader, device: torch.device) -> Tuple[float, float, float]:
    net.eval()
    all_scores, all_true, all_pred = [], [], []
    for x, y_true_pm1, _, _ in loader:
        x = x.to(device); y_true_pm1 = y_true_pm1.to(device)
        z = net(x).view(-1)
        scores = z.detach().cpu().numpy()
        true01 = (y_true_pm1.detach().cpu().numpy() == 1).astype(int)
        pred01 = (scores > 0).astype(int)
        all_scores.append(scores); all_true.append(true01); all_pred.append(pred01)
    y_true = np.concatenate(all_true, 0); y_pred = np.concatenate(all_pred, 0); y_score = np.concatenate(all_scores, 0)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else float('nan')
    return acc, macro_f1, auc

@torch.no_grad()
def compute_validation_risk(net: torch.nn.Module, loader, puloss: PUloss, device: torch.device) -> float:
    """
    Validation loss = 각 방법론의 PU risk.
    valid_loader에서 (x, y_true_pm1, y_flag, idx) 형식일 때,
    y_flag가 {1 (P), 0 (U)}라면 그대로 사용. 만약 true label만 있는 경우에는
    {y_true_pm1 == 1 → P, else → U}로 분할하여 risk 계산.
    """
    net.eval()
    risks = []
    for x_val, y_true_pm1, y_flag, _ in loader:
        x_val = x_val.to(device)
        # y_flag가 존재하지 않는다면 true label로 대체
        # (DataManager 형식에 따라 y_flag가 0/1, y_true_pm1이 -1/1일 수 있음)
        if y_flag is None:
            pos_idx = (y_true_pm1 == 1)
            unl_idx = (y_true_pm1 != 1)
        else:
            # y_flag가 {1(P), 0(U)}라고 가정
            pos_idx = (y_flag == 1)
            unl_idx = (y_flag == 0)

        pos_idx = pos_idx.to(device)
        unl_idx = unl_idx.to(device)

        z = net(x_val)
        l = puloss(z, pos_idx, unl_idx)
        risk = l[pos_idx].mean() + l[unl_idx].mean()
        risks.append(risk.item())
    return float(np.mean(risks)) if risks else float('inf')

def main():
    set_seed(args.seed)

    dm = DataManager(train_dataset=args.train_dataset,
                     test_dataset=args.test_dataset,
                     src_prior=args.src_prior,
                     tgt_prior=args.tgt_prior,
                     device=device)
    train_loader, valid_loader, test_loader = dm.get_data()

    src_puloss, net, opt, scheduler, gamma, threshold = build_model(
        train_dataset=args.train_dataset, src_prior=args.src_prior, dim=100)

    # ------- Pre-train -------
    for _ in tqdm(range(20), desc="Pre-train"):
        for (x_tr, _, y_tr, _) in train_loader:
            net.to(device)
            net.train()
            x_tr, y_tr = x_tr.to(device), y_tr.to(device)
            pos_idx, unl_idx = (y_tr == 1), (y_tr == 0)
            z_tr = net(x_tr)
            l_tr = src_puloss(z_tr, pos_idx, unl_idx)
            risk = l_tr[pos_idx].mean() + l_tr[unl_idx].mean()
            opt.zero_grad(); risk.backward(); opt.step()

    # ------- GIW 준비 (OSVM split & alpha 추정) -------
    net.fc1.register_forward_hook(get_activation('fc1'))
    fe_tr, fe_val, index_val = get_feature(net, train_loader, test_loader)
    val_dic, alpha = val_split(fe_tr, fe_val, index_val, gamma=gamma, threshold=threshold)

    # ------- 학습 + Early Stopping (val risk) -------
    patience = 5
    best_val = float('inf')
    wait = 0
    es = {"acc": -1.0, "macro_f1": -1.0, "auc": -1.0, "epoch": -1}

    for epoch in range(args.num_epoch):
        for (x_tr, y_tr_true, y_tr, _) in train_loader:
            # ----- we-step -----
            net.to(device)
            net.eval()
            x_tr, y_tr_true, y_tr = x_tr.to(device), y_tr_true.to(device), y_tr.to(device)
            pos_idx, unl_idx = (y_tr == 1), (y_tr == 0)
            z_tr = net(x_tr)
            l_tr = src_puloss(z_tr, pos_idx, unl_idx).reshape(-1, 1)

            # validation split (test_loader를 분할에 사용: 기존 코드 유지)
            x_val, _, y_val, val_idx = next(iter(test_loader))
            x_val, y_val = x_val.to(device), y_val.to(device)
            split_labels = [bool(val_dic[i.item()]) for i in val_idx]
            x_val1, y_val1 = x_val[split_labels], y_val[split_labels]
            x_val2, y_val2 = x_val[np.invert(split_labels)], y_val[np.invert(split_labels)]

            val1_pos_idx, val1_unl_idx = (y_val1 == 1), (y_val1 == 0)
            z_val1 = net(x_val1)
            l_val1 = src_puloss(z_val1, val1_pos_idx, val1_unl_idx).reshape(-1, 1)

            # KMM 가중치
            n_batch = len(x_tr)
            # 안전한 커널 폭 (batch 크기/분산 이슈 방지)
            with torch.no_grad():
                d = torch.cdist(l_tr, l_tr)[torch.tril_indices(n_batch, n_batch, offset=-1).unbind()]
                kernel_width = torch.quantile(d, q=0.5).item() if d.numel() > 0 else 1.0
            l_tr_cpu = np.array(l_tr.detach().cpu()); l_val_cpu = np.array(l_val1.detach().cpu())
            if l_val_cpu.shape[0] == 0:
                # 분할이 비면 균일 가중치
                w = torch.ones((n_batch, 1), dtype=torch.float32, device=device)
            else:
                try:
                    coef = kmm(l_tr_cpu, l_val_cpu, kernel_width if (kernel_width > 0 and np.isfinite(kernel_width)) else 1.0)
                    w = torch.from_numpy(np.asarray(coef)).float().to(device)
                except Exception:
                    w = torch.ones((n_batch, 1), dtype=torch.float32, device=device)
            w = (w / (w.sum() + 1e-12)) * n_batch

            # ----- wc-step -----
            net.to(device)
            net.train()
            z_tr = net(x_tr)
            l_tr_wc = src_puloss(z_tr, pos_idx, unl_idx)
            loss_pos = (w[pos_idx] * l_tr_wc[pos_idx]).sum() / (w[pos_idx].sum() + 1e-12)
            loss_unl = (w[unl_idx] * l_tr_wc[unl_idx]).sum() / (w[unl_idx].sum() + 1e-12)
            l_tr_wc_weighted = loss_pos + loss_unl

            # val2 risk
            z_val2 = net(x_val2)
            val2_pos_idx, val2_unl_idx = (y_val2 == 1), (y_val2 == 0)
            l_val2_ = src_puloss(z_val2, val2_pos_idx, val2_unl_idx)
            l_val2 = l_val2_[val2_pos_idx].mean() + l_val2_[val2_unl_idx].mean()

            loss = alpha * l_tr_wc_weighted + (1.0 - alpha) * l_val2
            opt.zero_grad(); loss.backward(); opt.step()

        scheduler.step()

        # ---- epoch 종료: validation risk 계산 ----
        val_risk = compute_validation_risk(net, valid_loader, src_puloss, device)

        # ---- 개선 시: ES 스냅샷(테스트 성능) ----
        if val_risk + 1e-12 < best_val:
            best_val = val_risk
            wait = 0
            acc, macro_f1, auc = evaluate_epoch(net, test_loader, device)
            es.update({"acc": float(acc), "macro_f1": float(macro_f1), "auc": float(auc), "epoch": int(epoch + 1)})
        else:
            wait += 1
            if wait >= 5:
                print(f"[Early Stopping] at epoch {epoch+1} (best epoch={es['epoch']}, val_risk={best_val:.6f})")
                break

    # --------- 저장 ---------
    os.makedirs(args.out_dir, exist_ok=True)
    result = {
        "train_dataset": args.train_dataset,
        "test_dataset": args.test_dataset,
        "src_prior": args.src_prior,
        "tgt_prior": args.tgt_prior,
        "seed": args.seed,
        # ES 기준 성능
        "es_acc": es["acc"],
        "es_macro_f1": es["macro_f1"],
        "es_auc": es["auc"],
        "es_epoch": es["epoch"],
        # 참고용: 모니터값
        "best_val_risk": float(best_val),
    }
    with open(os.path.join(args.out_dir, "run_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"[Saved] {os.path.join(args.out_dir, 'run_result.json')}")

if __name__ == '__main__':
    main()
