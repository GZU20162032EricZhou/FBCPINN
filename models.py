
import contextlib
import math
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from dataset import kmeans_rules
from settings import sgdr_boundaries
from torch.autograd import grad


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


def xavier_init(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def dgrad(u, z):
    return grad(u.sum(), z, create_graph=True, only_inputs=True, allow_unused=True)[0]


def mono_loss(u1, u2, y1, y2):
    return 512.0 * Fn.relu(-(u2 - u1) * (y2 - y1)).mean()


def _concat_vct_opt(x, c, cond_dim):
    if cond_dim <= 0:
        return x
    if c is None:
        c = x.new_zeros(x.shape[0], cond_dim)
    return torch.cat([x[:, :-1], c, x[:, -1:]], dim=1)


class MLP(nn.Module):
    def __init__(self, input_dim=17, output_dim=1, layers_num=4, hidden_dim=50, dropout=0.2):
        super().__init__()
        assert layers_num >= 2
        layers = []
        for i in range(layers_num):
            if i == 0:
                layers += [nn.Linear(input_dim, hidden_dim), Sin()]
            elif i == layers_num - 1:
                layers += [nn.Linear(hidden_dim, output_dim)]
            else:
                layers += [nn.Linear(hidden_dim, hidden_dim), Sin(), nn.Dropout(p=dropout)]
        self.net = nn.Sequential(*layers)
        xavier_init(self)

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, input_dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(input_dim, 32), Sin(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)


class SolutionU(nn.Module):
    def __init__(self, in_dim=17):
        super().__init__()
        self.encoder = MLP(input_dim=in_dim, output_dim=32, layers_num=3, hidden_dim=60, dropout=0.2)
        self.predictor = Predictor(input_dim=32)
        xavier_init(self)

    def forward(self, x):
        return self.predictor(self.encoder(x))


class LR_Scheduler(object):
    def __init__(self, optimizer, warmup_epochs, warmup_lr, num_epochs, base_lr, final_lr, iter_per_epoch=1):
        warmup_iter = iter_per_epoch * warmup_epochs
        warmup_lr_schedule = np.linspace(warmup_lr, base_lr, warmup_iter)
        decay_iter = iter_per_epoch * (num_epochs - warmup_epochs)
        cosine_lr_schedule = final_lr + 0.5 * (base_lr - final_lr) * (
            1 + np.cos(np.pi * np.arange(decay_iter) / decay_iter)
        )
        self.lr_schedule = np.concatenate((warmup_lr_schedule, cosine_lr_schedule))
        self.optimizer = optimizer
        self.iter = 0

    def step(self):
        lr = self.lr_schedule[min(self.iter, len(self.lr_schedule) - 1)]
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.iter += 1
        return lr


class ClosedSGDRScheduler(object):
    def __init__(self, optimizer, T_0, T_mult, total_epochs, eta_min=1e-5):
        self.optimizer = optimizer
        self.base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
        self.eta_min = float(eta_min)
        self.total_epochs = max(1, int(total_epochs))
        self.step_count = 0

        lens, peaks = [], []
        used, t = 0, max(1, int(T_0))
        while used + t <= self.total_epochs:
            lens.append(t)
            peaks.append(1.0)
            used += t
            t = int(t * T_mult) if T_mult > 1 else t
        rem = self.total_epochs - used
        if rem > 0:
            prev_t = float(lens[-1]) if lens else float(rem)
            tail_peak = max(0.25, min(1.0, rem / prev_t)) if lens else 1.0
            lens.append(rem)
            peaks.append(tail_peak)
        self.lens = lens
        self.peaks = peaks

    def step(self):
        self.step_count += 1
        if self.step_count >= self.total_epochs:
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.eta_min
            return
        acc = 0
        for L, peak in zip(self.lens, self.peaks):
            if self.step_count < acc + L:
                t_cur = self.step_count - acc
                cos_f = 0.5 * (1.0 + math.cos(math.pi * t_cur / max(1, L)))
                for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                    top_lr = max(self.eta_min, base_lr * peak)
                    pg["lr"] = self.eta_min + (top_lr - self.eta_min) * cos_f
                return
            acc += L


class SOHModel(nn.Module):
    name = "base"

    def setup(self, args):
        raise NotImplementedError

    def epoch_begin(self, epoch):
        pass

    def epoch_end(self, epoch):
        pass

    def predict(self, x, c=None):
        raise NotImplementedError

    def train_step(self, batch, epoch, total_epochs):
        raise NotImplementedError


class PINNSOH(SOHModel):
    name = "PINN"

    def __init__(self, args, in_dim, cond_dim=0):
        super().__init__()
        self.args = args
        self.in_dim = int(in_dim)
        self.cond_dim = int(cond_dim)
        aug_dim = self.in_dim + self.cond_dim
        K = self.in_dim - 1
        self.solution_u = SolutionU(aug_dim)
        self.dynamical_F = MLP(
            input_dim=2 * K + self.cond_dim + 3,
            output_dim=1,
            layers_num=args.F_layers_num,
            hidden_dim=args.F_hidden_dim,
            dropout=0.2,
        )
        self.mse = nn.MSELoss()

    def setup(self, args):
        self.opt1 = torch.optim.Adam(self.solution_u.parameters(), lr=args.warmup_lr)
        self.opt2 = torch.optim.Adam(self.dynamical_F.parameters(), lr=args.lr_F)
        self.sched = LR_Scheduler(
            self.opt1, args.warmup_epochs, args.warmup_lr, args.epochs, args.lr, args.final_lr
        )

    def predict(self, x, c=None):
        return self.solution_u(_concat_vct_opt(x, c, self.cond_dim))

    def physics(self, xt, c=None):
        v = xt[:, :-1].detach().clone().requires_grad_(True)
        t = xt[:, -1:].detach().clone().requires_grad_(True)
        if self.cond_dim > 0:
            cc = xt.new_zeros(xt.shape[0], self.cond_dim) if c is None else c
            u_in = torch.cat([v, cc, t], dim=1)
            f_pre = torch.cat([v, cc, t], dim=1)
        else:
            u_in = torch.cat([v, t], dim=1)
            f_pre = u_in
        u = self.solution_u(u_in)
        u_t = dgrad(u, t)
        u_v = dgrad(u, v)
        F = self.dynamical_F(torch.cat([f_pre, u, u_v, u_t], dim=1))
        return u, u_t - F

    def train_step(self, batch, epoch, total_epochs):
        x1, x2, y1, y2, c = batch[:5]
        u1, f1 = self.physics(x1, c)
        u2, f2 = self.physics(x2, c)
        l_data = 0.5 * self.mse(u1, y1) + 0.5 * self.mse(u2, y2)
        l_pde = 0.5 * f1.pow(2).mean() + 0.5 * f2.pow(2).mean()
        l_mono = mono_loss(u1, u2, y1, y2)
        loss = l_data + self.args.alpha * l_pde + self.args.beta * l_mono
        self.opt1.zero_grad()
        self.opt2.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt1.step()
        self.opt2.step()

    def epoch_end(self, epoch):
        self.sched.step()


class FuzzyRuleLayer(nn.Module):
    def __init__(self, in_dim, n_rules):
        super().__init__()
        self.c = nn.Parameter(torch.empty(n_rules, in_dim).uniform_(-1, 1))
        self.log_s = nn.Parameter(torch.zeros(n_rules, in_dim))

    def forward(self, x):
        d = ((x.unsqueeze(1) - self.c) / self.log_s.exp()).pow(2).sum(-1)
        return torch.softmax(-0.5 * d, dim=1)


class FPINNSolution(nn.Module):
    def __init__(self, in_dim, n_rules=16, hidden=60):
        super().__init__()
        self.fuzzy = FuzzyRuleLayer(in_dim, n_rules)
        self.fz_proj = nn.Linear(n_rules, 32)
        self.neural = nn.Sequential(nn.Linear(in_dim, hidden), Sin(), nn.Linear(hidden, hidden), Sin())
        self.fuse = nn.Sequential(
            nn.Linear(32 + hidden, hidden), Sin(), nn.Dropout(0.2), nn.Linear(hidden, 32)
        )
        self.predictor = Predictor(32)
        xavier_init(self)

    def forward(self, x):
        h = torch.cat([self.fz_proj(self.fuzzy(x)), self.neural(x)], dim=1)
        return self.predictor(self.fuse(h))


class FPINNSOH(PINNSOH):
    name = "FPINN"

    def __init__(self, args, in_dim, cond_dim=0):
        super().__init__(args, in_dim, cond_dim=cond_dim)
        self.solution_u = FPINNSolution(int(in_dim) + int(cond_dim), args.fpinn_rules)


class PDNNSOH(SOHModel):
    name = "PDNN"

    def __init__(self, args, in_dim, cond_dim=0, y_mean=0.90):
        super().__init__()
        self.args = args
        self.in_dim = int(in_dim)
        self.cond_dim = int(cond_dim)
        self.y_mean = float(y_mean)
        K = self.in_dim - 1
        aug_dim = self.in_dim + self.cond_dim
        self.param_net = nn.Sequential(nn.Linear(K + self.cond_dim, 32), Sin(), nn.Linear(32, 3))
        self.data_net = nn.Sequential(
            nn.Linear(aug_dim, 60), Sin(), nn.Linear(60, 60), Sin(), nn.Dropout(0.2), nn.Linear(60, 1)
        )
        self.gate_net = nn.Sequential(nn.Linear(aug_dim, 32), Sin(), nn.Linear(32, 1))
        self.mse = nn.MSELoss()
        xavier_init(self)

    def setup(self, args):
        self.opt = torch.optim.Adam(self.parameters(), lr=args.warmup_lr)
        self.sched = LR_Scheduler(
            self.opt, args.warmup_epochs, args.warmup_lr, args.epochs, args.lr, args.final_lr
        )

    def components(self, xt, c=None):
        v, t = xt[:, :-1], xt[:, -1:]
        if self.cond_dim > 0:
            cc = xt.new_zeros(xt.shape[0], self.cond_dim) if c is None else c
            vc = torch.cat([v, cc], dim=1)
            vct = torch.cat([v, cc, t], dim=1)
        else:
            vc = v
            vct = torch.cat([v, t], dim=1)
        p = self.param_net(vc)
        s0 = self.y_mean + 0.12 * torch.tanh(p[:, 0:1])
        a = 0.5 * torch.sigmoid(p[:, 1:2])
        b = 0.5 + 2.0 * torch.sigmoid(p[:, 2:3])
        tau = 0.05 + 0.95 * ((t + 1.0) / 2.0).clamp(min=0.0)
        u_p = s0 - a * tau.pow(b)
        du_p = -a * b * tau.pow(b - 1.0) * 0.475
        u_n = self.y_mean + 0.30 * torch.tanh(self.data_net(vct))
        w = torch.sigmoid(self.gate_net(vct))
        return w * u_p + (1.0 - w) * u_n, du_p, w, t, u_n

    def predict(self, x, c=None):
        return self.components(x, c)[0]

    def train_step(self, batch, epoch, total_epochs):
        x1, x2, y1, y2, c = batch[:5]
        outs = []
        for xt in (x1, x2):
            v = xt[:, :-1].detach()
            t = xt[:, -1:].detach().clone().requires_grad_(True)
            xt_req = torch.cat([v, t], dim=1)
            u, du_p, w, t_ref, u_n = self.components(xt_req, c)
            outs.append((u, dgrad(u, t_ref) - du_p, w, u_n))
        (u1, f1, w1, un1), (u2, f2, w2, un2) = outs
        l_data = (
            0.5 * self.mse(u1, y1)
            + 0.5 * self.mse(u2, y2)
            + 0.1 * (0.5 * self.mse(un1, y1) + 0.5 * self.mse(un2, y2))
        )
        l_pde = 0.5 * f1.pow(2).mean() + 0.5 * f2.pow(2).mean()
        l_mono = mono_loss(u1, u2, y1, y2)
        l_dom = 0.5 * (1.0 - w1).pow(2).mean() + 0.5 * (1.0 - w2).pow(2).mean()
        loss = l_data + self.args.alpha * l_pde + self.args.beta * l_mono + self.args.pdnn_lam_w * l_dom
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()

    def epoch_end(self, epoch):
        self.sched.step()


class GaussianFuzzify(nn.Module):
    def __init__(self, in_dim, n_sets):
        super().__init__()
        if n_sets > 1:
            c = torch.linspace(-1.0, 1.0, n_sets).repeat(in_dim, 1)
            width = 0.6 * 2.0 / (n_sets - 1)
        else:
            c = torch.zeros(in_dim, 1)
            width = 1.0
        self.c = nn.Parameter(c)
        self.s = nn.Parameter(torch.full((in_dim, n_sets), math.log(width)))

    def forward(self, x):
        return torch.exp(-0.5 * ((x.unsqueeze(-1) - self.c) / self.s.exp()).pow(2)).flatten(1)


class FuzzyBroadNet(nn.Module):
    def __init__(self, in_dim, out_dim=1, n_sets=3, n_map=64, n_enh=64):
        super().__init__()
        self.fuzz = GaussianFuzzify(in_dim, n_sets)
        self.map = nn.Linear(in_dim * n_sets, n_map)
        self.enh = nn.Linear(n_map, n_enh)
        self.act = Swish()
        self.out = nn.Linear(n_map + n_enh, out_dim)
        self.skip = nn.Linear(in_dim, out_dim, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))
        xavier_init(self)

    def forward(self, x):
        z = self.map(self.fuzz(x))
        h = torch.cat([z, self.act(self.enh(z))], dim=1)
        return self.out(h) + self.gamma * self.skip(x)

    def group_sparsity(self):
        return self.out.weight.norm(dim=0).sum()


class TSKController(nn.Module):
    def __init__(self, n_in, n_out, n_rules=4, init_out=None):
        super().__init__()
        self.c = nn.Parameter(torch.empty(n_rules, n_in).uniform_(-1, 1))
        self.s = nn.Parameter(torch.zeros(n_rules, n_in))
        a = torch.zeros(n_rules, n_out, n_in + 1)
        if init_out is not None:
            a[:, :, 0] = torch.as_tensor(init_out, dtype=torch.float32)
        self.a = nn.Parameter(a)

    def forward(self, inp):
        logw = -0.5 * ((inp - self.c) / self.s.exp()).pow(2).sum(-1)
        wbar = torch.softmax(logw, dim=0)
        cons = self.a[..., 0] + (self.a[..., 1:] * inp).sum(-1)
        return (wbar.unsqueeze(-1) * cons).sum(0), wbar


def loss_ratio_feature(l_data, l_pde):
    r = l_data / (l_pde + 1e-12)
    return math.tanh(math.log10(r + 1e-12) / 2.0)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DANNSOH(SOHModel):
    """The domain classifier receives only unlabeled target inputs."""

    name = "DANN"

    def __init__(self, args, prep):
        super().__init__()
        self.args = args
        self.cond_dim = int(prep.get("cond_dim", 0))
        self._seed = int(prep.get("seed", 0))
        aug_dim = int(prep["in_dim"]) + self.cond_dim
        self.feat = MLP(input_dim=aug_dim, output_dim=32, layers_num=3, hidden_dim=60, dropout=0.2)
        self.reg = Predictor(32)
        self.disc = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2))
        xavier_init(self)
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()
        xt_u = prep["test"].dataset.tensors[0]
        ct_u = prep["test"].dataset.tensors[4]
        self._target = _concat_vct_opt(xt_u, ct_u, self.cond_dim)

    def setup(self, args):
        self.opt = torch.optim.Adam(self.parameters(), lr=args.warmup_lr)
        self.sched = LR_Scheduler(
            self.opt, args.warmup_epochs, args.warmup_lr, args.epochs, args.lr, args.final_lr
        )
        dev = next(self.parameters()).device
        self._target = self._target.to(dev)
        self._uda_gen = torch.Generator(device=dev)
        self._uda_gen.manual_seed(self._seed + 4242)

    def predict(self, x, c=None):
        return self.reg(self.feat(_concat_vct_opt(x, c, self.cond_dim)))

    def train_step(self, batch, epoch, total_epochs):
        x1, x2, y1, y2, c = batch[:5]
        lam = 2.0 / (1.0 + math.exp(-10.0 * epoch / total_epochs)) - 1.0
        h1 = self.feat(_concat_vct_opt(x1, c, self.cond_dim))
        h2 = self.feat(_concat_vct_opt(x2, c, self.cond_dim))
        l_data = 0.5 * self.mse(self.reg(h1), y1) + 0.5 * self.mse(self.reg(h2), y2)
        idx = torch.randint(
            0, self._target.shape[0], (x1.shape[0],), generator=self._uda_gen, device=x1.device
        )
        hd = torch.cat([h1, self.feat(self._target[idx])], dim=0)
        lab = torch.cat(
            [
                torch.zeros(x1.shape[0], dtype=torch.long, device=x1.device),
                torch.ones(x1.shape[0], dtype=torch.long, device=x1.device),
            ]
        )
        l_dom = self.ce(self.disc(GradReverse.apply(hd, lam)), lab)
        loss = l_data + self.args.dann_lambda * l_dom
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()

    def epoch_end(self, epoch):
        self.sched.step()


try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def _math_sdpa_ctx():
        return sdpa_kernel(SDPBackend.MATH)
except ImportError:
    _math_sdpa_ctx = contextlib.nullcontext


class _FastConv1d(nn.Module):
    def __init__(self, c_in, c_out, kernel_size=3, stride=1, dilation=1, causal=False):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.dilation = int(dilation)
        self.causal = bool(causal)
        self.proj = nn.Linear(self.c_in * self.kernel_size, self.c_out)

    def forward(self, x):
        k, d, s = self.kernel_size, self.dilation, self.stride
        if k == 1 and s == 1:
            return self.proj(x)
        span = (k - 1) * d
        if self.causal:
            xp = Fn.pad(x, (0, 0, span, 0))
        else:
            pad_l = span // 2
            xp = Fn.pad(x, (0, 0, pad_l, span - pad_l))
        l_eff = xp.shape[1] - span
        win = torch.cat([xp[:, i * d : i * d + l_eff : s, :] for i in range(k)], dim=-1)
        return self.proj(win)


class _CausalConvBlock1D(nn.Module):
    def __init__(self, c_in, c_out, kernel_size=3, dilation=1, dropout=0.15):
        super().__init__()
        self.conv1 = _FastConv1d(c_in, c_out, kernel_size=kernel_size, dilation=dilation, causal=True)
        self.conv2 = _FastConv1d(c_out, c_out, kernel_size=kernel_size, dilation=dilation, causal=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=dropout)
        self.down = nn.Linear(c_in, c_out) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(self.act(self.conv1(x)))
        h = self.drop(self.act(self.conv2(h)))
        return self.act(h + self.down(x))


class TCNSOH(SOHModel):
    name = "TCN"

    def __init__(self, args, in_dim, cond_dim=0):
        super().__init__()
        self.args = args
        self.in_dim = int(in_dim)
        self.cond_dim = int(cond_dim)
        ch = int(args.tcn_channels)
        n_lvl = max(1, int(args.tcn_levels))
        blocks = []
        for i in range(n_lvl):
            blocks.append(
                _CausalConvBlock1D(1 if i == 0 else ch, ch, kernel_size=3, dilation=2**i, dropout=0.15)
            )
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(2 * ch, 32), nn.GELU(), nn.Dropout(p=0.1), nn.Linear(32, 1))
        self.mse = nn.MSELoss()
        xavier_init(self)

    def setup(self, args):
        self.opt = torch.optim.Adam(self.parameters(), lr=args.warmup_lr, weight_decay=1e-5)
        self.sched = LR_Scheduler(
            self.opt, args.warmup_epochs, args.warmup_lr, args.epochs, args.lr, args.final_lr
        )

    def _forward_vct(self, vct):
        h = self.tcn(vct.unsqueeze(-1))
        feat = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=1)
        return self.head(feat)

    def predict(self, x, c=None):
        return self._forward_vct(_concat_vct_opt(x, c, self.cond_dim))

    def train_step(self, batch, epoch, total_epochs):
        x1, x2, y1, y2, c = batch[:5]
        x_cat = torch.cat([x1, x2], dim=0)
        c_cat = torch.cat([c, c], dim=0) if (c is not None and self.cond_dim > 0) else None
        y_cat = torch.cat([y1, y2], dim=0)
        l_data = self.mse(self.predict(x_cat, c_cat), y_cat)
        self.opt.zero_grad()
        l_data.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()

    def epoch_end(self, epoch):
        self.sched.step()


class CNNTransformerSOH(SOHModel):
    name = "CNN-Transformer"

    def __init__(self, args, in_dim, cond_dim=0):
        super().__init__()
        self.args = args
        self.in_dim = int(in_dim)
        self.cond_dim = int(cond_dim)
        aug_dim = self.in_dim + self.cond_dim
        d_model = int(args.ct_d_model)
        nhead = int(args.ct_nhead)
        cnn_layers = max(1, min(2, int(args.ct_cnn_layers)))
        tf_layers = max(1, min(2, int(args.ct_tf_layers)))

        if cnn_layers == 1:
            self.cnn = nn.Sequential(
                _FastConv1d(1, d_model, kernel_size=3, stride=1, causal=False),
                nn.GELU(),
            )
            seq_len = aug_dim
        else:
            mid = max(16, d_model // 2)
            self.cnn = nn.Sequential(
                _FastConv1d(1, mid, kernel_size=3, stride=1, causal=False),
                nn.GELU(),
                _FastConv1d(mid, d_model, kernel_size=3, stride=2, causal=False),
                nn.GELU(),
            )
            seq_len = (aug_dim + 1) // 2

        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=tf_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Dropout(p=0.1), nn.Linear(32, 1))
        self.mse = nn.MSELoss()
        xavier_init(self.cnn)
        xavier_init(self.head)

    def setup(self, args):
        ct_lr = min(float(args.lr), 2e-3)
        ct_warm = min(float(args.warmup_lr), 5e-4)
        self.opt = torch.optim.AdamW(self.parameters(), lr=ct_warm, weight_decay=1e-4)
        self.sched = LR_Scheduler(self.opt, args.warmup_epochs, ct_warm, args.epochs, ct_lr, args.final_lr)

    def _forward_vct(self, vct):
        tokens = self.cnn(vct.unsqueeze(-1))
        tokens = tokens + self.pos_emb[:, : tokens.shape[1], :]
        with _math_sdpa_ctx():
            h = self.norm(self.encoder(tokens))
        pooled = 0.5 * h.mean(dim=1) + 0.5 * h[:, -1, :]
        return self.head(pooled)

    def predict(self, x, c=None):
        return self._forward_vct(_concat_vct_opt(x, c, self.cond_dim))

    def train_step(self, batch, epoch, total_epochs):
        x1, x2, y1, y2, c = batch[:5]
        x_cat = torch.cat([x1, x2], dim=0)
        c_cat = torch.cat([c, c], dim=0) if (c is not None and self.cond_dim > 0) else None
        y_cat = torch.cat([y1, y2], dim=0)
        l_data = self.mse(self.predict(x_cat, c_cat), y_cat)
        self.opt.zero_grad()
        l_data.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()

    def epoch_end(self, epoch):
        self.sched.step()


class FuzzyBLSSOH(SOHModel):
    name = "Fuzzy-BLS"

    def __init__(self, args, in_dim, cond_dim=0):
        super().__init__()
        self.args = args
        self.in_dim = int(in_dim)
        self.cond_dim = int(cond_dim)
        aug_dim = self.in_dim + self.cond_dim
        self.n_sub = int(args.fbls_subsystems)
        self.n_rules = int(args.fbls_rules)
        n_enh = int(args.fbls_enh)

        self.centers = nn.Parameter(torch.empty(self.n_sub, self.n_rules, aug_dim).uniform_(-1.0, 1.0))
        self.log_widths = nn.Parameter(torch.zeros(self.n_sub, self.n_rules, aug_dim))
        self.cons = nn.Linear(aug_dim, self.n_sub * self.n_rules)

        z_dim = self.n_sub * self.n_rules
        self.enh = nn.Linear(z_dim, n_enh)
        self.drop = nn.Dropout(p=0.1)
        self.out = nn.Linear(z_dim + n_enh, 1)
        self.mse = nn.MSELoss()
        xavier_init(self)

    def setup(self, args):
        self.opt = torch.optim.Adam(self.parameters(), lr=args.warmup_lr, weight_decay=1e-5)
        self.sched = LR_Scheduler(
            self.opt, args.warmup_epochs, args.warmup_lr, args.epochs, args.lr, args.final_lr
        )

    def _forward_vct(self, vct):
        diff = (vct[:, None, None, :] - self.centers.unsqueeze(0)) / self.log_widths.clamp(
            -2.0, 2.0
        ).exp().unsqueeze(0)
        log_mu = -0.5 * diff.pow(2).mean(dim=-1)
        alpha = torch.softmax(log_mu, dim=-1)
        y_sub = self.cons(vct).view(-1, self.n_sub, self.n_rules)
        z = (alpha * y_sub).reshape(vct.shape[0], -1)
        h = self.drop(torch.tanh(self.enh(z)))
        return self.out(torch.cat([z, h], dim=1))

    def predict(self, x, c=None):
        return self._forward_vct(_concat_vct_opt(x, c, self.cond_dim))

    def train_step(self, batch, epoch, total_epochs):
        x1, x2, y1, y2, c = batch[:5]
        x_cat = torch.cat([x1, x2], dim=0)
        c_cat = torch.cat([c, c], dim=0) if (c is not None and self.cond_dim > 0) else None
        y_cat = torch.cat([y1, y2], dim=0)
        l_data = self.mse(self.predict(x_cat, c_cat), y_cat)
        l_reg = 1e-5 * self.out.weight.norm(dim=0).sum()
        loss = l_data + l_reg
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()

    def epoch_end(self, epoch):
        self.sched.step()


class CausalDecouplingGate(nn.Module):
    def __init__(self, A_S, cond_dim, stats, gate_init=-2.0, lite=False):
        super().__init__()
        K = A_S.shape[0]
        self.lite = lite
        self.register_buffer("A_S", torch.as_tensor(A_S, dtype=torch.float32))
        self.register_buffer("eye", torch.eye(K))
        for k in ("mu_v", "sd_v", "mu_0", "sd_0"):
            self.register_buffer(k, torch.as_tensor(np.asarray(stats[k]), dtype=torch.float32))
        if lite:
            edges = np.argwhere(np.asarray(A_S) != 0)
            E = np.zeros((len(edges), K * K), dtype=np.float32)
            for e, (i, j) in enumerate(edges):
                E[e, i * K + j] = float(np.asarray(A_S)[i, j])
            self.register_buffer("E", torch.as_tensor(E))
            shape = (len(edges),)
            self.W = None
        else:
            shape = (K, K)
            self.W = nn.Parameter(torch.eye(K))
        self.Gamma = nn.Parameter(torch.zeros(*shape))
        self.B = nn.Parameter(torch.randn(cond_dim, *shape) * 0.01) if cond_dim > 0 else None
        self.gate = nn.Parameter(torch.full((K,), float(gate_init)))

    def strength(self, c):
        n = c.shape[0]
        z = self.Gamma.unsqueeze(0).expand(n, *self.Gamma.shape)
        if self.B is not None:
            z = z + torch.tensordot(c, self.B, dims=1)
        w = 2.0 * torch.sigmoid(z)
        if not self.lite:
            return self.A_S * w
        K = self.A_S.shape[0]
        if self.E.shape[0] == 0:
            return c.new_zeros(n, K, K)
        return (w @ self.E).view(n, K, K)

    def rho(self):
        return torch.sigmoid(self.gate)

    def forward(self, v, c):
        u_raw = torch.bmm(v.unsqueeze(1), self.eye - self.strength(c)).squeeze(1)
        if self.W is not None:
            u_raw = u_raw @ self.W
        u_std = (u_raw - self.mu_0) / self.sd_0 * self.sd_v + self.mu_v
        return v + self.rho() * (u_std - v)


class TSKFuzzyBroadEncoder(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim=1,
        n_rules=32,
        n_enh=96,
        cond_dim=0,
        film=False,
        rule_init=None,
        dropout=0.0,
        use_skip=True,
        use_norm=True,
    ):
        super().__init__()
        self.m = in_dim
        self.n_enh = int(n_enh)
        self.dropout_p = float(dropout)
        self.use_skip = bool(use_skip)
        ok = rule_init is not None and tuple(np.shape(rule_init[0])) == (n_rules, in_dim)
        if ok:
            c0 = torch.as_tensor(np.asarray(rule_init[0]), dtype=torch.float32)
            s0 = torch.as_tensor(np.asarray(rule_init[1]), dtype=torch.float32)
        else:
            c0 = torch.rand(n_rules, in_dim) * 2.0 - 1.0
            s0 = torch.full((n_rules, in_dim), 0.5)
        self.c = nn.Parameter(c0)
        self.log_s = nn.Parameter(s0.clamp(min=0.05).log())

        self.cons = nn.Linear(in_dim, n_rules)
        self.enh = nn.Linear(n_rules, n_enh)
        self.act = Swish()
        self.enh_norm = nn.LayerNorm(n_enh) if use_norm else nn.Identity()
        self.out = nn.Linear(n_rules + n_enh, out_dim)
        if self.use_skip:
            self.skip = nn.Linear(in_dim, out_dim, bias=False)
            self.gamma = nn.Parameter(torch.zeros(1))
        else:
            self.skip = None
            self.gamma = None
        xavier_init(self)
        self.film = film
        if film:
            self.f_scale = nn.Linear(cond_dim, n_rules)
            self.f_shift = nn.Linear(cond_dim, n_rules)
            for m in (self.f_scale, self.f_shift):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def firing(self, x):
        inv_s = (-self.log_s.clamp(-4.0, 2.0)).exp()
        d = (x.unsqueeze(1) - self.c) * inv_s
        return torch.softmax(-0.5 * d.pow(2).mean(-1), dim=1)

    def forward(self, x, c=None, drop_mask=None):
        if not self.use_skip:
            z = self.firing(x) * self.cons(x)
            if self.film and c is not None:
                z = z * (1.0 + torch.tanh(self.f_scale(c))) + self.f_shift(c)
            h = torch.cat([z, self.act(self.enh(z))], dim=1)
            return self.out(h)
        xs = 2.0 * torch.tanh(0.5 * x)
        z = self.firing(x) * self.cons(xs)
        if self.film and c is not None:
            z = z * (1.0 + torch.tanh(self.f_scale(c))) + self.f_shift(c)
        e = self.enh_norm(self.act(self.enh(z)))
        if self.training and self.dropout_p > 0.0:
            if drop_mask is not None:
                e = e * drop_mask
            else:
                e = Fn.dropout(e, p=self.dropout_p, training=True)
        h = torch.cat([z, e], dim=1)
        raw = self.out(h) + torch.tanh(self.gamma) * self.skip(xs)
        return 0.50 * torch.tanh(2.0 * raw)

    def group_sparsity(self):
        return self.out.weight.norm(dim=0).sum()


class MechanismShift(nn.Module):
    def __init__(self, q_dim, cond_dim, rank, n_sets, n_map, n_enh):
        super().__init__()
        self.basis = FuzzyBroadNet(q_dim, rank, n_sets, n_map, n_enh)
        self.coef = nn.Linear(cond_dim, rank)
        nn.init.normal_(self.coef.weight, std=0.01)
        nn.init.zeros_(self.coef.bias)

    def forward(self, q, c):
        return (torch.tanh(self.coef(c)) * self.basis(q)).sum(dim=1, keepdim=True)


class DegradationTrend(nn.Module):
    def __init__(self, init=(1.0, 0.2, 1.0), eps=0.05, cond_dim=0):
        super().__init__()
        s0, a, b = init
        self.eps = eps
        self.s0 = nn.Parameter(torch.tensor(float(s0)))
        self.a_raw = nn.Parameter(torch.tensor(_inv_softplus(max(a, 1e-4))))
        self.b_raw = nn.Parameter(torch.tensor(_inv_softplus(max(b - 0.05, 1e-4))))
        self.cond = None
        if cond_dim > 0:
            self.cond = nn.Linear(cond_dim, 3, bias=False)
            nn.init.zeros_(self.cond.weight)

    def params(self, c=None):
        s0 = self.s0
        a = Fn.softplus(self.a_raw)
        b = Fn.softplus(self.b_raw) + 0.05
        if self.cond is not None and c is not None:
            d = self.cond(c)
            s0 = s0 + d[:, 0:1].clamp(-0.25, 0.25)
            a = a * torch.exp(d[:, 1:2].clamp(-1.5, 1.5))
            b = b * torch.exp(d[:, 2:3].clamp(-1.0, 1.0))
        return s0, a, b.clamp(max=2.5)

    def forward(self, t, c=None):
        s0, a, b = self.params(c)
        tau = self.eps + (1.0 - self.eps) * (t + 1.0) / 2.0
        return s0 - a * tau.clamp(min=self.eps).pow(b)


def _inv_softplus(x):
    return float(np.log(np.expm1(x))) if x < 20 else float(x)


def domain_risk_variance(res, dom, min_n=8):
    sq = res.pow(2).view(-1)
    uniq, inv = torch.unique(dom, return_inverse=True)
    onehot = Fn.one_hot(inv, uniq.numel()).to(sq.dtype)
    cnt = onehot.sum(0)
    tot = sq @ onehot
    keep = cnt >= min_n
    if int(keep.sum()) < 2:
        return sq.new_zeros(()), 0.0
    R = tot[keep] / cnt[keep]
    mean = R.mean()
    var = (R - mean).pow(2).mean()
    cv = float(var.sqrt().item() / (mean.item() + 1e-12))
    return var / (mean.detach() + 1e-12), cv


def _grad_norm(gs):
    valid = [g for g in gs if g is not None]
    if not valid:
        return 0.0
    norms = torch._foreach_norm(valid)
    return float(torch.stack(norms).pow(2).sum().sqrt().item())


def _flat_dot(a, b):
    return torch.stack([x.sum() for x in torch._foreach_mul(a, b)]).sum()


def _offdiag_corr_sq(z):
    if z.shape[0] < 4 or z.shape[1] < 2:
        return z.new_zeros(())
    zc = z - z.mean(dim=0, keepdim=True)
    sd = zc.pow(2).mean(dim=0, keepdim=True).add(1e-8).sqrt()
    zn = zc / sd
    r = (zn.t() @ zn) / float(z.shape[0])
    k = r.shape[0]
    off = r - torch.diag(torch.diag(r))
    return off.pow(2).sum() / float(k * (k - 1))


def derive_seed(seed, name):
    return (int(seed) * 1000003 + zlib.crc32(name.encode("utf-8"))) % (2**31 - 1)


@contextlib.contextmanager
def component_rng(seed, name):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(derive_seed(seed, name))
        yield


class FBCPINN(SOHModel):
    """Estimate SOH with a conditional power law and a fuzzy residual in causal coordinates."""

    name = "FBCPINN"

    def __init__(self, args, prep):
        super().__init__()
        self.args = args
        med = prep["median_train_cells_per_group"]
        lite = med < args.lite_below
        self.rich = med >= args.rich_above
        in_dim, cq = prep["in_dim"], prep["cond_dim"]
        self.cond_dim = cq
        self.seed = prep["seed"]
        q_dim = 2 * (in_dim - 1) + 1
        with component_rng(self.seed, "cadl"):
            self.cadl = CausalDecouplingGate(prep["A_S"], cq, prep["v_stats"], args.fb_gate_init, lite=lite)
        rules = self._rules_in_factor_space(prep, args)
        with component_rng(self.seed, "u_net"):
            self.u_net = TSKFuzzyBroadEncoder(
                in_dim,
                1,
                args.fbl_rules,
                args.fbl_enh,
                cq,
                True,
                rules,
                dropout=0.05 if self.rich else 0.0,
                use_skip=self.rich,
                use_norm=False,
            )
        with component_rng(self.seed, "F_inv"):
            self.F_inv = FuzzyBroadNet(q_dim, 1, args.f_sets, args.f_map, args.f_enh)
        self.shift = None
        self.rate = nn.Linear(cq, 1)
        nn.init.zeros_(self.rate.weight)
        nn.init.zeros_(self.rate.bias)
        if not lite and args.mod_rank > 0:
            with component_rng(self.seed, "shift"):
                self.shift = MechanismShift(
                    q_dim, cq, args.mod_rank, args.f_sets, max(8, args.f_map // 2), max(8, args.f_enh // 2)
                )

        self.trend = DegradationTrend(prep["trend_init"], args.trend_eps, cq)
        w_init = [args.fb_alpha0, args.fb_beta0, args.fb_gamma0]
        self.register_buffer("w_base", torch.tensor(w_init, dtype=torch.float32))
        with component_rng(self.seed, "ctrl"):
            self.ctrl = TSKController(3, 3, args.n_rules_cd, init_out=[0.0] * 3)
        self.mse = nn.MSELoss()
        self.step_count = 0
        self.L0 = {}
        self.noise_gen = None

    def _rules_in_factor_space(self, prep, args):
        X, Cr = prep["rule_rows"]
        with torch.no_grad():
            xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
            cr = torch.as_tensor(np.asarray(Cr), dtype=torch.float32)
            U = self.cadl(xt[:, :-1], cr)
            Ut = torch.cat([U, xt[:, -1:]], dim=1).numpy()
        return kmeans_rules(Ut, int(args.fbl_rules), int(prep.get("seed", 0)))

    def _augment(self, c):
        if self.args.fb_cond_noise > 0:
            if self.noise_gen is None:
                self.noise_gen = torch.Generator(device=c.device)
                self.noise_gen.manual_seed(derive_seed(self.seed, "cond_noise"))
            c = c + self.args.fb_cond_noise * torch.randn(
                c.shape, generator=self.noise_gen, device=c.device, dtype=c.dtype
            )
        return c

    def solution(self, U, t, ct, drop_mask=None):
        u = self.u_net(torch.cat([U, t], dim=1), ct, drop_mask=drop_mask)
        return u + self.trend(t, ct)

    def predict(self, x, c=None):
        if c is None:
            c = x.new_zeros(x.shape[0], self.cond_dim)
        return self.predict_raw(x, c)

    def setup(self, args):
        self.theta1 = list(self.u_net.parameters())
        self.theta1 += list(self.cadl.parameters())
        self.theta1 += list(self.trend.parameters())
        self.ctrl_ref = [p for n, p in self.u_net.named_parameters() if not n.startswith("f_")]
        self.theta2 = list(self.F_inv.parameters())
        for m in (self.rate, self.shift):
            if m is not None:
                self.theta2 += list(m.parameters())

        self.ctrl_opt = torch.optim.Adam(self.ctrl.parameters(), lr=args.ctrl_lr)
        prem = {id(self.u_net.c), id(self.u_net.log_s)}
        cadl_ids = {id(self.cadl.gate), id(self.cadl.Gamma), id(self.cadl.W)}
        main = [p for p in self.theta1 if id(p) not in prem and id(p) not in cadl_ids]
        premise = [p for p in self.theta1 if id(p) in prem]
        cadl_p = [p for p in self.theta1 if id(p) in cadl_ids]
        main_wd = 1e-4 if self.rich else 1e-5
        groups = [{"params": main, "weight_decay": main_wd}]
        plr = float(args.fbl_premise_lr)
        if premise and plr > 0:
            groups.append({"params": premise, "lr": args.afbl_lr1 * plr, "weight_decay": 0.0})
        elif premise:
            for p in premise:
                p.requires_grad_(False)
        if cadl_p:
            groups.append({"params": cadl_p, "lr": args.afbl_lr1, "weight_decay": 1e-5})
        if self.rich:
            self.opt1 = torch.optim.AdamW(groups, lr=args.afbl_lr1, betas=(0.9, 0.999), weight_decay=main_wd)
            self.opt2 = torch.optim.AdamW(
                self.theta2, lr=args.afbl_lr2, betas=(0.9, 0.999), weight_decay=1e-5
            )
        else:
            self.opt1 = torch.optim.Adam(groups, lr=args.afbl_lr1, betas=(0.9, 0.999), weight_decay=1e-5)
            self.opt2 = torch.optim.Adam(self.theta2, lr=args.afbl_lr2, betas=(0.9, 0.999), weight_decay=1e-5)
        self.sch1 = ClosedSGDRScheduler(
            self.opt1, T_0=args.T0, T_mult=2, total_epochs=args.epochs, eta_min=args.afbl_lr_min
        )
        self.sch2 = ClosedSGDRScheduler(
            self.opt2, T_0=args.T0, T_mult=2, total_epochs=args.epochs, eta_min=args.afbl_lr_min
        )

        ends = sgdr_boundaries(args.T0, 2, args.epochs)
        self.calib_end = int(args.fb_calib_epochs)
        # Freeze the mean weights from the last calibration cycle.
        prev = [e for e in ends if e < self.calib_end]
        self.calib_from = prev[-1] if prev else self.calib_end // 2
        self.w_calib, self._w_acc, self._w_n = None, None, 0

    def epoch_begin(self, epoch):
        if self.cadl.W is not None:
            self.cadl.W.requires_grad_(epoch > self.args.cadl_warm)

    def epoch_end(self, epoch):
        self.sch1.step()
        self.sch2.step()
        if self.w_calib is None and epoch >= self.calib_end and self._w_n > 0:
            wc = (self._w_acc / self._w_n).detach()
            wc[1] = torch.clamp(wc[1], max=float(self.w_base[1]) * 2.0)
            self.w_calib = wc

    def encode(self, xt, ct):
        v, t = xt[:, :-1], xt[:, -1:]
        U = self.cadl(v, ct)
        return U, t

    def predict_raw(self, x, ct, drop_mask=None):
        U, t = self.encode(x, ct)
        if drop_mask is None:
            return self.solution(U, t, ct)
        return self.solution(U, t, ct, drop_mask=drop_mask)

    def physics(self, xt, ct, drop_mask=None):
        xt = xt.detach().clone().requires_grad_(True)
        U, t = self.encode(xt, ct)
        u = self.solution(U, t, ct, drop_mask=drop_mask)
        u_U, u_t = grad(u.sum(), (U, t), create_graph=True, only_inputs=True, allow_unused=True)
        q = torch.cat([U, u, u_U], dim=1)
        k = torch.exp(self.rate(ct).clamp(-3.0, 3.0)) if self.rate is not None else torch.ones_like(u)
        base = k * self.F_inv(q)
        dF = self.shift(q, ct) if self.shift is not None else torch.zeros_like(base)

        return {"u": u, "f": u_t - base - dF, "r_base": u_t - base, "dF": dF, "U": U}

    def weights(self, inp):
        if getattr(self, "w_calib", None) is not None:
            return self.w_calib.clone()
        raw, _ = self.ctrl(inp)
        return self.w_base * torch.pow(10.0, self.args.fb_log_range * torch.tanh(raw))

    def _grad_norms(self, terms, l_data):
        P = [p for p in self.ctrl_ref if p.requires_grad]
        G0 = _grad_norm(grad(l_data, P, retain_graph=True, allow_unused=True))
        Gk = {}
        for key, L in terms.items():
            if (not torch.is_tensor(L)) or (not L.requires_grad) or L.item() <= 0:
                continue
            Gk[key] = _grad_norm(grad(L, P, retain_graph=True, allow_unused=True))
        return G0, Gk

    def _controller_update(self, w, terms, l_data, p, cv, G0, Gk):
        if G0 <= 0:
            return
        if "data" not in self.L0:
            self.L0["data"] = max(l_data.item(), 1e-12)
        rate0 = l_data.item() / self.L0["data"]
        a = self.args
        tau = a.gb_lo + (a.gb_hi - a.gb_lo) * p
        s = math.tanh(cv)
        mult = {"pde": 1.0 - 0.3 * s, "mono": 0.5, "inv": max(s, 0.25)}
        idx = {"pde": 0, "mono": 1, "inv": 2}
        loss_c, n = 0.0, 0
        for key, L in terms.items():
            if key not in Gk or Gk[key] < 1e-12:
                continue
            if key not in self.L0:
                self.L0[key] = L.item()
            if key == "mono":
                rk = 1.0
            else:
                rk = (L.item() / self.L0[key]) / max(rate0, 1e-12)
                rk = min(max(rk, 0.5), 2.0)
            target = G0 * tau * mult[key] * rk**a.gb_a
            loss_c = loss_c + (torch.log10(w[idx[key]] * Gk[key] + 1e-20) - math.log10(target + 1e-20)).pow(2)
            n += 1
        if n > 0:
            self.ctrl_opt.zero_grad()
            loss_c.backward()
            self.ctrl_opt.step()

    def _surgery_backward(self, l_main, l_aux):
        """Project conflicting auxiliary gradients away from the data gradient."""
        shared = [p for p in self.theta1 if p.requires_grad]
        others = [p for p in self.theta2 if p.requires_grad]
        g_main = grad(l_main, shared, retain_graph=True, allow_unused=True)
        g_aux = grad(l_aux, shared + others, allow_unused=True)
        gm = [torch.zeros_like(p) if g is None else g for p, g in zip(shared, g_main)]
        ga = [torch.zeros_like(p) if g is None else g for p, g in zip(shared, g_aux[: len(shared)])]
        dot = _flat_dot(gm, ga)
        nm = _flat_dot(gm, gm)
        dot_v, nm_v = float(dot.item()), float(nm.item())
        conflict = (dot_v < 0.0) and (nm_v > 0.0)
        if conflict:
            coef = dot / nm
            torch._foreach_add_(ga, gm, alpha=-float(coef.item()))
        torch._foreach_add_(gm, ga)
        for p, g in zip(shared, gm):
            p.grad = g
        for p, g in zip(others, g_aux[len(shared) :]):
            p.grad = torch.zeros_like(p) if g is None else g

    def train_step(self, batch, epoch, total_epochs):
        x1, x2, y1, y2, c, d = batch[:6]
        a = self.args
        p = min(1.0, epoch / float(total_epochs))
        ct = self._augment(c)
        drop_mask = None
        if self.u_net.dropout_p > 0.0:
            p_d = self.u_net.dropout_p
            drop_mask = (
                torch.rand(x1.shape[0], self.u_net.n_enh, device=x1.device, dtype=x1.dtype) >= p_d
            ).to(x1.dtype) / (1.0 - p_d)
        o1 = self.physics(x1, ct, drop_mask=drop_mask)
        u1 = o1["u"]
        zero = u1.new_zeros(())
        n_b = x1.shape[0]
        dm2 = torch.cat([drop_mask, drop_mask], dim=0) if drop_mask is not None else None
        u20 = self.predict_raw(
            torch.cat([x2, x1], dim=0), torch.cat([ct, torch.zeros_like(ct)], dim=0), drop_mask=dm2
        )
        u2, u0 = u20[:n_b], u20[n_b:]
        l_anchor = self.mse(u0, y1)
        l_shift = (u1 - u0).pow(2).mean()
        l_data = 0.5 * self.mse(u1, y1) + 0.5 * self.mse(u2, y2)
        l_pde = o1["f"].pow(2).mean()
        l_sms = o1["dF"].pow(2).mean() if self.shift is not None else zero
        l_phys = l_pde + a.lam_sms * l_sms
        l_mono = mono_loss(u1, u2, y1, y2)
        l_inv, cv = domain_risk_variance(o1["r_base"], d, a.min_dom)
        gs_u = self.u_net.group_sparsity()
        gs_f = self.F_inv.group_sparsity()

        inp = torch.tensor(
            [loss_ratio_feature(l_data.item(), l_pde.item()), p, math.tanh(cv)],
            device=x1.device,
            dtype=torch.float32,
        )
        w = self.weights(inp)

        if self.step_count % a.ctrl_every == 0 and self.w_calib is None:
            terms = {"pde": l_phys, "mono": l_mono, "inv": l_inv}
            norms = self._grad_norms(terms, l_data)
            self._controller_update(w, terms, l_data, p, cv, *norms)
        self.step_count += 1
        if self.w_calib is None and epoch > self.calib_from:
            wd = w.detach()
            self._w_acc = wd.clone() if self._w_acc is None else self._w_acc + wd
            self._w_n += 1

        w_use = w.detach()
        gamma = w_use[2]
        l_dec = zero
        if self.rich:
            dec_lam = 1e-3
            l_dec = dec_lam * _offdiag_corr_sq(o1["U"])
        l_main = l_data + a.fb_anchor_lam * l_anchor + a.fb_shift_lam * l_shift + a.lam_gs * gs_u
        l_aux = w_use[0] * l_phys + w_use[1] * l_mono + gamma * l_inv + l_dec + a.lam_gs * gs_f
        self.opt1.zero_grad(set_to_none=True)
        self.opt2.zero_grad(set_to_none=True)
        self._surgery_backward(l_main, l_aux)
        torch.nn.utils.clip_grad_norm_(self.theta1, 1.0)
        torch.nn.utils.clip_grad_norm_(self.theta2, 1.0)
        self.opt1.step()
        self.opt2.step()


def build_model(name, args, prep):
    in_dim = prep["in_dim"]
    cond_dim = int(prep.get("cond_dim", 0))
    y_mean = float(prep.get("y_mean", 0.90))
    if name == "PINN":
        return PINNSOH(args, in_dim, cond_dim=cond_dim)
    if name == "FPINN":
        return FPINNSOH(args, in_dim, cond_dim=cond_dim)
    if name == "PDNN":
        return PDNNSOH(args, in_dim, cond_dim=cond_dim, y_mean=y_mean)
    if name == "DANN":
        return DANNSOH(args, prep)
    if name == "TCN":
        return TCNSOH(args, in_dim, cond_dim=cond_dim)
    if name == "CNN-Transformer":
        return CNNTransformerSOH(args, in_dim, cond_dim=cond_dim)
    if name == "Fuzzy-BLS":
        return FuzzyBLSSOH(args, in_dim, cond_dim=cond_dim)

    if name == "FBCPINN":
        return FBCPINN(args, prep)
    raise ValueError(f"Unknown model {name}")
