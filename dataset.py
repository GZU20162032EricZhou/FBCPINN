

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from prior import fit_prior

NOMINAL_CAPACITY = {"XJTU": 2.0, "MIT": 1.1, "HUST": 1.1, "TJU1": 3.5, "TJU2": 3.5, "TJU3": 2.5}

DATA_ROOT = Path(__file__).resolve().parent / "data"
XJTU_BATCHES = ["satellite", "R2.5", "R3", "RW", "2C", "3C"]


def _clean_train_glitches_mask(v_raw, z_thr=4.5):
    med = np.median(v_raw, axis=0)
    iqr = np.subtract(*np.percentile(v_raw, [75, 25], axis=0))
    scale = np.maximum(iqr / 1.349, v_raw.std(axis=0) * 0.5)
    scale = np.maximum(scale, 1e-8)
    z = np.abs(v_raw - med) / scale
    return np.all(z <= z_thr, axis=1)


def read_cell_raw(path, nominal_capacity, early_k=10):
    df = pd.read_csv(path)
    df.insert(df.shape[1] - 1, "cycle index", np.arange(df.shape[0], dtype=np.int64))
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    v_raw = df.iloc[:, :-2].values.astype(np.float64)
    cyc = df["cycle index"].values.astype(np.int64)
    fp = v_raw[: max(1, min(int(early_k), v_raw.shape[0]))].mean(axis=0)
    y = (df.iloc[:, -1].values / float(nominal_capacity)).astype(np.float32)
    return v_raw, y, fp, cyc


def group_of(dataset, path, root):
    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    if dataset == "XJTU":
        for b in XJTU_BATCHES:
            if b in name:
                return b
        return stem.split("_")[0]
    if dataset == "MIT":
        rel = os.path.relpath(os.path.dirname(path), root)
        return rel if rel != "." else stem.split("_")[0]
    if dataset == "HUST":
        return stem.split("-")[0]
    m = re.search(r"CY\d+-\d+_\d+", stem)
    return m.group(0) if m else stem.split("-#")[0]


def parse_tju_condition(stem):
    m = re.search(r"CY(\d+)-(\d+)_(\d+)", stem)
    if m is None:
        return None

    def rate(s):
        return float("0." + s[1:]) if (s.startswith("0") and len(s) > 1) else float(s)

    return np.array([float(m.group(1)), rate(m.group(2)), rate(m.group(3))])


def discover_files(dataset):
    group = "TJU" if dataset.startswith("TJU") else dataset
    root = DATA_ROOT / (group + " data")
    if group == "TJU":
        root = next(root.glob(f"Dataset_{dataset[-1]}*"))
    files = sorted(root.rglob("*.csv"), key=str)
    if not files:
        raise FileNotFoundError(f"No cell data in {root}")
    return files, root


def kmeans_rules(X, R, seed, iters=30, max_rows=20000):
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] > max_rows:
        X = X[rng.choice(X.shape[0], max_rows, replace=False)]
    n = X.shape[0]
    C = [X[rng.randint(n)]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, R):
        tot = d2.sum()
        C.append(X[rng.choice(n, p=d2 / tot) if tot > 0 else rng.randint(n)])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.stack(C)
    x2 = (X**2).sum(1)[:, None]

    def assign(C):
        return (x2 - 2.0 * X @ C.T + (C**2).sum(1)[None]).argmin(1)

    for _ in range(iters):
        lab = assign(C)
        newC = C.copy()
        for k in range(R):
            mk = lab == k
            if mk.any():
                newC[k] = X[mk].mean(0)
        if np.allclose(newC, C):
            break
        C = newC
    lab = assign(C)
    S = np.full_like(C, 0.5)
    for k in range(R):
        mk = lab == k
        if mk.sum() >= 2:
            S[k] = X[mk].std(0)
    return C.astype(np.float32), np.clip(S, 0.15, 2.0).astype(np.float32)


class _FastBatchLoader(object):
    def __init__(self, dataset, batch_size=512, shuffle=False, generator=None):
        self.dataset = dataset
        self.tensors = dataset.tensors
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.generator = generator
        self.n = int(self.tensors[0].shape[0])

    def __len__(self):
        return max(1, (self.n + self.batch_size - 1) // self.batch_size) if self.n > 0 else 0

    def __iter__(self):
        import torch

        if self.n == 0:
            return
        bs = self.batch_size
        if self.shuffle:
            perm = torch.randperm(self.n, generator=self.generator)
            for s in range(0, self.n, bs):
                idx = perm[s : s + bs]
                yield [t[idx] for t in self.tensors]
        else:
            for s in range(0, self.n, bs):
                e = min(s + bs, self.n)
                yield [t[s:e] for t in self.tensors]


class BatteryDomainData(object):
    def __init__(self, args):
        self.args = args
        ds = args.dataset

        files, root = discover_files(ds)
        self.raw_cells = []
        for p in files:
            g = group_of(ds, p, root)
            v_raw, y_raw, fp, cyc = read_cell_raw(p, NOMINAL_CAPACITY[ds], args.early_k)
            if len(v_raw) < 3:
                continue
            phys = parse_tju_condition(p.stem) if ds.startswith("TJU") else None
            self.raw_cells.append(
                dict(path=p, name=p.name, group=g, v_raw=v_raw, y_raw=y_raw, cyc_raw=cyc, fp=fp, phys=phys)
            )
        if not self.raw_cells:
            raise RuntimeError("No valid cells")
        dims = set(c["v_raw"].shape[1] for c in self.raw_cells)
        if len(dims) != 1:
            raise RuntimeError("Inconsistent feature counts {}".format(dims))
        self.group_names = sorted(set(c["group"] for c in self.raw_cells))
        self.feature_names = [str(v) for v in pd.read_csv(self.raw_cells[0]["path"], nrows=1).columns[:-1]]
        self.gid = np.array([self.group_names.index(c["group"]) for c in self.raw_cells])

    def split_cells(self, seed):
        rng = np.random.RandomState(seed)
        tr, va, te = [], [], []
        for gi, g in enumerate(self.group_names):
            ids = list(np.where(self.gid == gi)[0])
            rng.shuffle(ids)
            n = len(ids)
            if n >= 3:
                n_te = max(1, int(round(0.2 * n)))
                n_va = max(1, int(round(0.2 * n)))
                te += ids[:n_te]
                va += ids[n_te : n_te + n_va]
                tr += ids[n_te + n_va :]
            else:
                tr += ids
        if not va and len(tr) > 1:
            va.append(tr.pop())
        if not tr or not te:
            raise RuntimeError("Empty training or test split")
        assert set(tr).isdisjoint(set(va)) and set(tr).isdisjoint(set(te)) and set(va).isdisjoint(set(te)), (
            "Cell splits overlap"
        )
        return tr, va, te

    def _fit_transform_split(self, raw_cells, tr):
        method = self.args.normalization_method
        tr_set = set(tr)
        v_tr_list = []
        tr_max_cycs = []
        for i in tr:
            vr = raw_cells[i]["v_raw"]
            mk = _clean_train_glitches_mask(vr)
            v_tr_list.append(vr[mk] if mk.sum() >= 3 else vr)
            tr_max_cycs.append(float(raw_cells[i]["cyc_raw"].max()))

        V_fit = np.concatenate(v_tr_list, axis=0)
        t_char_train = float(max(1.0, np.median(tr_max_cycs)))

        if method == "min-max":
            lo = np.percentile(V_fit, 0.2, axis=0)
            hi = np.percentile(V_fit, 99.8, axis=0)
            span = hi - lo
            zero_sp = span < 1e-8
            if np.any(zero_sp):
                lo2, hi2 = V_fit.min(axis=0), V_fit.max(axis=0)
                lo = np.where(zero_sp, lo2, lo)
                span = np.where(zero_sp, hi2 - lo2, span)
            span[span < 1e-8] = 1.0
            scaler = ("min-max", lo, span, t_char_train)
        else:
            mu = V_fit.mean(axis=0)
            sd = V_fit.std(axis=0)
            sd[sd < 1e-8] = 1.0
            scaler = ("z-score", mu, sd, t_char_train)

        out_cells = []
        for i, rc in enumerate(raw_cells):
            vr, yr, cyc = rc["v_raw"], rc["y_raw"], rc["cyc_raw"]
            if i in tr_set:
                mk = _clean_train_glitches_mask(vr)
                if mk.sum() >= 3:
                    vr, yr, cyc = vr[mk], yr[mk], cyc[mk]
            if scaler[0] == "min-max":
                _, lo, span, t_char = scaler
                v_norm = np.clip(2.0 * (vr - lo) / span - 1.0, -3.0, 3.0)
            else:
                _, mu, sd, t_char = scaler
                v_norm = np.clip((vr - mu) / sd, -8.0, 8.0)

            t_norm = 2.0 * (1.0 - np.exp(-cyc.astype(np.float64) / t_char_train)) - 1.0
            x = np.nan_to_num(np.concatenate([v_norm, t_norm[:, None]], axis=1).astype(np.float32))
            c_dict = dict(rc)
            c_dict["x"] = x
            c_dict["y"] = yr.astype(np.float32)
            c_dict["cyc"] = cyc.astype(np.int64)
            out_cells.append(c_dict)

        return out_cells, scaler

    def _assert_no_eol_or_test_leakage(self, tr, va, te, cells, scaler):
        mutated = []
        te_set, va_set = set(te), set(va)
        for i, rc in enumerate(self.raw_cells):
            mc = dict(rc)
            if i in te_set:
                keep_n = max(int(self.args.early_k), max(3, len(rc["y_raw"]) // 2))
                mc["v_raw"] = rc["v_raw"][:keep_n].copy()
                mc["y_raw"] = rc["y_raw"][:keep_n].copy() + 777.0
                mc["cyc_raw"] = rc["cyc_raw"][:keep_n].copy()
            elif i in va_set:
                mc["y_raw"] = rc["y_raw"].copy() - 333.0
            mutated.append(mc)

        m_cells, m_scaler = self._fit_transform_split(mutated, tr)
        assert scaler[3] == m_scaler[3], "Cycle scale depends on held-out cells"
        assert np.allclose(scaler[1], m_scaler[1], atol=1e-7) and np.allclose(
            scaler[2], m_scaler[2], atol=1e-7
        ), "Feature scaling depends on held-out cells"
        for ti in te:
            n_m = m_cells[ti]["x"].shape[0]
            assert np.allclose(cells[ti]["x"][:n_m], m_cells[ti]["x"], atol=1e-7), (
                "Features depend on the future lifetime of cell {}".format(cells[ti]["name"])
            )

    def build_conditions(self, tr):
        parts = []
        fp = np.stack([c["fp"] for c in self.cells])
        mu, sd = fp[tr].mean(0), fp[tr].std(0)
        sd[sd < 1e-8] = 1.0
        z = (fp - mu) / sd
        q = min(self.args.cond_dim, len(tr) // self.args.cond_cells_per_dim, z.shape[1])
        if q:
            zc = z[tr] - z[tr].mean(0)
            _, _, vt = np.linalg.svd(zc, full_matrices=False)
            proj = (z - z[tr].mean(0)) @ vt[:q].T
            ps = proj[tr].std(0)
            ps[ps < 1e-8] = 1.0
            parts.append(np.clip(proj / ps, -4.0, 4.0))
        if all(c["phys"] is not None for c in self.cells):
            ph = np.stack([c["phys"] for c in self.cells])
            pm, pstd = ph[tr].mean(0), ph[tr].std(0)
            pstd[pstd < 1e-8] = 1.0
            parts.append(np.clip((ph - pm) / pstd, -4.0, 4.0))
        if not parts:
            return np.zeros((len(self.cells), 1), dtype=np.float32)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def _loader(self, ids, C, D, shuffle):
        import torch
        from torch.utils.data import TensorDataset

        X1, X2, Y1, Y2, CC, DD = [], [], [], [], [], []
        for i in ids:
            x, y = self.cells[i]["x"], self.cells[i]["y"]
            m = x.shape[0] - 1
            X1.append(x[:-1])
            X2.append(x[1:])
            Y1.append(y[:-1, None])
            Y2.append(y[1:, None])
            CC.append(np.repeat(C[i : i + 1], m, axis=0))
            DD.append(np.full(m, D[i], dtype=np.int64))

        ds = TensorDataset(*(torch.from_numpy(np.concatenate(a)) for a in (X1, X2, Y1, Y2, CC, DD)))
        gen = torch.Generator() if shuffle else None
        return _FastBatchLoader(ds, batch_size=self.args.batch_size, shuffle=shuffle, generator=gen)

    def trend_init(self, tr, eps=0.05):
        t = np.concatenate([self.cells[i]["x"][:, -1] for i in tr]).astype(np.float64)
        y = np.concatenate([self.cells[i]["y"] for i in tr]).astype(np.float64)
        tau = eps + (1.0 - eps) * (t + 1.0) / 2.0
        best = (float(y.mean()), 1e-4, 1.0, np.inf)
        for b in np.linspace(0.3, 4.0, 38):
            X = np.stack([np.ones_like(tau), -(tau**b)], axis=1)
            (s0, a), *_ = np.linalg.lstsq(X, y, rcond=None)
            if a <= 0:
                continue
            sse = float(np.sum((X @ np.array([s0, a]) - y) ** 2))
            if sse < best[3]:
                best = (float(s0), float(a), float(b), sse)
        return best[:3]

    def prepare(self, seed):
        tr, va, te = self.split_cells(seed)
        self.cells, scaler = self._fit_transform_split(self.raw_cells, tr)
        self._assert_no_eol_or_test_leakage(tr, va, te, self.cells, scaler)
        C = self.build_conditions(tr)
        domains = self.gid if len(set(self.gid[tr])) >= 2 else np.arange(len(self.cells))
        X = np.concatenate([self.cells[i]["x"] for i in tr])
        y = np.concatenate([self.cells[i]["y"] for i in tr])
        A_S, stats = fit_prior(X[:, :-1], y, X[:, -1], self.feature_names, self.args)
        Cr = np.repeat(C[tr], [len(self.cells[i]["x"]) for i in tr], axis=0)
        counts = np.bincount(self.gid[tr])
        return dict(
            median_train_cells_per_group=float(np.median(counts[counts > 0])),
            trend_init=self.trend_init(tr, self.args.trend_eps),
            rule_rows=(X, Cr),
            y_mean=float(y.mean()),
            seed=seed,
            in_dim=X.shape[1],
            cond_dim=C.shape[1],
            A_S=A_S,
            v_stats=stats,
            train=self._loader(tr, C, domains, True),
            valid=self._loader(va, C, domains, False),
            test=self._loader(te, C, domains, False),
        )
