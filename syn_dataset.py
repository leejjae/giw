import math
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

# ----- 공통 생성기: w*, x_in, x_sp -----
class SynSampler:
    """
    Synthetic data from 'Complementary Benefits of Contrastive Learning and Self-Training Under Distribution Shift'
    Modes:
      - mode='source': labeled source samples (PS)
      - mode='target': unlabeled (or labeled) target samples (PT)
    Returns (x, y) where y in {-1, +1}. If labeled=False, y is still returned (set labeled=False to ignore it externally).
    """
    def __init__(self, d_in, d_sp, gamma, sigma_in2, sigma_sp2, seed=None, w_star=None):
        self.d_in = int(d_in)
        self.d_sp = int(d_sp)
        self.gamma = float(gamma)
        self.sigma_in = math.sqrt(float(sigma_in2))
        self.sigma_sp = math.sqrt(float(sigma_sp2))
    
        self.gen = torch.Generator()
        if seed is not None:
            self.gen.manual_seed(seed)

        if w_star is None:
            w = torch.randn(self.d_in, generator=self.gen)
            w = w / (w.norm() + 1e-12)
            self.w_star = w
        else:
            assert w_star.shape == (self.d_in,)
            w = w_star.detach().clone().cpu()
            self.w_star = w / (w.norm() + 1e-12)

    @torch.no_grad()
    def sample_x_in(self, y: torch.Tensor) -> torch.Tensor:
        # z ~ N(0, sigma_in^2 I); remove w*-component → sigma_in^2(I - w*w^T)
        B = y.shape[0]
        z = torch.randn(B, self.d_in, generator=self.gen) * self.sigma_in
        proj = (z @ self.w_star)[:, None] * self.w_star[None, :]
        noise_ortho = z - proj
        mean = (self.gamma * y.float())[:, None] * self.w_star[None, :]
        return mean + noise_ortho

    @torch.no_grad()
    def sample_x_sp_source(self, y: torch.Tensor) -> torch.Tensor:
        # source: x_sp = y * 1_dsp
        B = y.shape[0]
        return y.float().unsqueeze(1).expand(B, self.d_sp)

    @torch.no_grad()
    def sample_x_sp_target(self, B: int) -> torch.Tensor:
        # target: x_sp ~ N(0, sigma_sp^2 I)
        return torch.randn(B, self.d_sp, generator=self.gen) * self.sigma_sp


class PositiveDataset(Dataset):
    def __init__(self, n_pos, sampler: SynSampler):
        self.n = int(n_pos)
        self.sampler = sampler

    def __len__(self): return self.n

    def __getitem__(self, idx):
        y = torch.ones(1, dtype=torch.int8)  # +1
        x_in = self.sampler.sample_x_in(y)
        x_sp = self.sampler.sample_x_sp_source(y)
        x = torch.cat([x_in, x_sp], dim=1).squeeze(0).to(torch.float32)
        # (x, y_true, labeled_flag)
        return x, torch.tensor(1.0), torch.tensor(1, dtype=torch.uint8)


class UnlabeledDataset(Dataset):
    """
    Unlabeled dataset with class prior pi for y=+1.
    mode='source' → x_sp = y * 1
    mode='target' → x_sp ~ N(0, sigma_sp^2 I)
    """
    def __init__(self, n_samples, prior: float, mode: str, sampler: SynSampler):
        assert 0.0 <= prior <= 1.0
        assert mode in {"source", "target"}
        self.n = int(n_samples)
        self.prior = float(prior)
        self.mode = mode
        self.sampler = sampler

        # 정확히 원하는 prior 비율을 맞추도록 y를 미리 구성 (round)
        n_pos = int(round(self.n * self.prior))
        n_neg = self.n - n_pos
        ys = torch.empty(self.n, dtype=torch.int8)
        ys[:n_pos] = 1
        ys[n_pos:] = -1
        # 섞기
        perm = torch.randperm(self.n, generator=self.sampler.gen)
        self.y = ys[perm]

    def __len__(self): return self.n

    def __getitem__(self, idx):
        y = self.y[idx:idx+1]  # shape (1,)
        x_in = self.sampler.sample_x_in(y)
        if self.mode == "source":
            x_sp = self.sampler.sample_x_sp_source(y)
        else:
            x_sp = self.sampler.sample_x_sp_target(1)
        x = torch.cat([x_in, x_sp], dim=1).squeeze(0).to(torch.float32)
        # unlabeled → labeled_flag=0, 하지만 y_true는 평가용으로 함께 반환(원치 않으면 무시)
        return x, y.to(torch.float32).squeeze(0), torch.tensor(0, dtype=torch.uint8)


class TwoViewDataset(Dataset):
    def __init__(self, base_dataset: Dataset, noise_std: float = 1e-3, same_noise: bool = False):
        self.base = base_dataset
        self.noise_std = float(noise_std)
        self.same_noise = bool(same_noise)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y_true, labeled_flag = self.base[idx]  # (D,), scalar, scalar
        if self.noise_std > 0.0:
            n1 = torch.randn_like(x) * self.noise_std
            if self.same_noise:
                n2 = n1
            else:
                n2 = torch.randn_like(x) * self.noise_std
            v1 = x + n1
            v2 = x + n2
        else:
            v1 = x
            v2 = x
        return [v1, v2], y_true, labeled_flag



def make_syn_loaders(
    n_src_pos: int,
    n_src_u: int,
    n_tgt_u: int,
    src_prior: float,
    tgt_prior: float,
    d_in: int = 5,
    d_sp: int = 20,
    gamma: float = 0.5,
    sigma_in2: float = 0.05,
    sigma_sp2: float = 1.0,
    seed: int = 42,
    noise_std: float = 1e-3,
    same_noise: bool = False,
    w_star: torch.Tensor | None = None,   # 선택: 외부에서 고정 w* 주입
):
    
    sampler = SynSampler(
        d_in=d_in, d_sp=d_sp, gamma=gamma,
        sigma_in2=sigma_in2, sigma_sp2=sigma_sp2,
        seed=seed, w_star=w_star
    )

    src_pos_dataset = PositiveDataset(n_src_pos, sampler)
    src_unl_dataset = UnlabeledDataset(n_src_u, prior=src_prior, mode="source", sampler=sampler)

    src_dataset = ConcatDataset([src_pos_dataset, src_unl_dataset])
    tgt_dataset = UnlabeledDataset(n_tgt_u, prior=tgt_prior, mode="target", sampler=sampler)
    # tot_dataset = ConcatDataset([src_dataset, tgt_dataset])

    return src_dataset, tgt_dataset


