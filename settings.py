
from dataclasses import dataclass

MODELS = ("PDNN", "PINN", "FPINN", "DANN", "TCN", "CNN-Transformer", "Fuzzy-BLS", "FBCPINN")
DATASETS = ("HUST", "MIT", "XJTU", "TJU1", "TJU2", "TJU3")


@dataclass(frozen=True)
class Settings:
    dataset: str = "HUST"
    runs: int = 10
    seed0: int = 1
    epochs: int = 200
    batch_size: int = 512

    # Preprocessing
    early_k: int = 10
    cond_dim: int = 4
    cond_cells_per_dim: int = 5
    normalization_method: str = "min-max"
    min_dom: int = 8
    dup_thr: float = 0.98
    amp_max: float = 3.0

    # Learning rates and averaging
    warmup_epochs: int = 30
    warmup_lr: float = 0.0008
    lr: float = 0.003
    final_lr: float = 0.0001
    ema_half_life: float = 2.0

    # Baselines
    lr_F: float = 0.001
    F_layers_num: int = 3
    F_hidden_dim: int = 60
    alpha: float = 0.7
    beta: float = 0.2
    fpinn_rules: int = 16
    pdnn_lam_w: float = 0.01
    dann_lambda: float = 0.1
    tcn_channels: int = 48
    tcn_levels: int = 2
    ct_d_model: int = 64
    ct_nhead: int = 4
    ct_cnn_layers: int = 2
    ct_tf_layers: int = 2
    fbls_subsystems: int = 8
    fbls_rules: int = 4
    fbls_enh: int = 64

    # FBCPINN architecture and optimizer
    f_sets: int = 2
    f_map: int = 48
    f_enh: int = 48
    mod_rank: int = 4
    fbl_rules: int = 32
    fbl_enh: int = 96
    lite_below: float = 2.0
    rich_above: float = 20.0
    fb_gate_init: float = 0.0
    cadl_warm: int = 10
    trend_eps: float = 0.05
    fb_cond_noise: float = 0.1
    afbl_lr1: float = 0.003
    afbl_lr2: float = 0.001
    afbl_lr_min: float = 1e-05
    fbl_premise_lr: float = 0.1
    T0: int = 10

    # Loss weights and controller
    lam_gs: float = 1e-06
    lam_sms: float = 0.1
    fb_anchor_lam: float = 0.5
    fb_shift_lam: float = 0.5
    fb_alpha0: float = 0.2
    fb_beta0: float = 0.04
    fb_gamma0: float = 0.1
    fb_log_range: float = 0.6
    n_rules_cd: int = 6
    ctrl_lr: float = 0.05
    ctrl_every: int = 10
    fb_calib_epochs: int = 70
    gb_lo: float = 0.05
    gb_hi: float = 0.25
    gb_a: float = 0.5


def sgdr_boundaries(T0, T_mult, max_epoch):
    out, end, T = [], 0, int(T0)
    max_epoch = int(max_epoch)
    if T <= 0 or max_epoch <= 0:
        return out
    while end + T <= max_epoch:
        end += T
        out.append(end)
        T = int(T * T_mult) if T_mult > 1 else T
    if end < max_epoch:
        out.append(max_epoch)
    return out
