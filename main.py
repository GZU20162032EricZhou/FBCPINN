
import argparse
import copy
import os
import random
import sys
from pathlib import Path

# ruff: noqa: E402
# Configure cuBLAS before PyTorch initializes CUDA.
if __name__ == "__main__":
    sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")

import numpy as np
import pandas as pd
import torch
from dataset import BatteryDomainData
from models import build_model
from settings import DATASETS, MODELS, Settings, sgdr_boundaries

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = Path(__file__).resolve().parent / "results"
METRICS = ("MSE", "MAE", "MAPE", "RMSE", "VMSE")


class WeightEMA:
    """Keep a moving average of floating-point parameters and buffers."""

    def __init__(self, model, half_life, steps):
        self.decay = 0.5 ** (1.0 / max(1.0, half_life * steps))
        self.n = 0
        self.refs = [x for x in model.state_dict().values() if x.is_floating_point()]
        self.shadow = [x.clone() for x in self.refs]

    @torch.no_grad()
    def update(self):
        self.n += 1
        decay = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        torch._foreach_mul_(self.shadow, decay)
        torch._foreach_add_(self.shadow, self.refs, alpha=1.0 - decay)

    @torch.no_grad()
    def swap_in(self):
        backup = [x.clone() for x in self.refs]
        torch._foreach_copy_(self.refs, self.shadow)
        return backup

    @torch.no_grad()
    def restore(self, backup):
        torch._foreach_copy_(self.refs, backup)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    predictions, targets = [], []
    for x, _, y, _, conditions, _ in loader:
        predictions.append(model.predict(x.to(DEVICE), conditions.to(DEVICE)).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(predictions).ravel(), np.concatenate(targets).ravel()


def metrics(pred, true, vmse):
    """Return test MSE, MAE, MAPE (%), RMSE and the selected validation MSE."""
    error = pred - true
    mse = float(np.mean(error**2))
    mae = float(np.mean(np.abs(error)))
    mape = 100.0 * np.mean(np.abs(error) / np.maximum(np.abs(true), 1e-8))
    return mse, mae, mape, np.sqrt(mse), vmse


def fit(name, prep, args):
    seed = prep["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    prep["train"].generator.manual_seed(seed)
    model = build_model(name, args, prep).to(DEVICE)
    model.setup(args)
    ema = WeightEMA(model, args.ema_half_life, len(prep["train"]))
    snapshots = {e for e in sgdr_boundaries(args.T0, 2, args.epochs) if e >= min(30, args.epochs)}
    best_state, best_mse = None, float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        model.epoch_begin(epoch)
        for batch in prep["train"]:
            model.train_step([t.to(DEVICE) for t in batch], epoch, args.epochs)
            ema.update()
        model.epoch_end(epoch)
        if epoch not in snapshots:
            continue
        backup = ema.swap_in()
        pred, true = predict(model, prep["valid"])
        vmse = float(np.mean((pred - true) ** 2))
        if vmse < best_mse:
            best_mse = vmse
            best_state = copy.deepcopy(model.state_dict())
        ema.restore(backup)

    if best_state is None:
        raise FloatingPointError(f"No finite validation MSE for {name} on {args.dataset}, seed {seed}")
    model.load_state_dict(best_state)
    return metrics(*predict(model, prep["test"]), best_mse)


def compare(args):
    data = BatteryDomainData(args)
    runs = []
    for seed in range(args.seed0, args.seed0 + args.runs):
        prep = data.prepare(seed)
        runs.append([fit(name, prep, args) for name in MODELS])
    means = np.mean(runs, axis=0, dtype=np.float64)
    if not np.isfinite(means).all():
        raise FloatingPointError(f"Nonfinite metrics on {args.dataset}")
    return means


def report(args, means, output):
    """Save and display one table after every model has finished all runs."""
    table = pd.DataFrame(means, columns=METRICS)
    table.insert(0, "Model", MODELS)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / f"{args.dataset}.csv", index=False, float_format="%.12g")

    title = f"{args.dataset} | Mean over {args.runs} run{'s' if args.runs != 1 else ''}"
    width = max(map(len, MODELS))
    columns = table.rename(columns={"MAPE": "MAPE (%)"}).columns[1:]
    header = f"{'Model':<{width}}" + "".join(f"{col:>12}" for col in columns)
    rows = [f"{name:<{width}}" + "".join(f"{v:12.8f}" for v in row) for name, row in zip(MODELS, means)]
    print(title, header, *rows, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=[Settings.dataset])
    parser.add_argument("--runs", type=int, default=Settings.runs)
    parser.add_argument("--seed0", type=int, default=Settings.seed0)
    parser.add_argument("--epochs", type=int, default=Settings.epochs)
    parser.add_argument("--batch-size", type=int, default=Settings.batch_size)
    parser.add_argument("--output", type=Path, default=RESULTS)
    cli = parser.parse_args()
    if min(cli.runs, cli.epochs, cli.batch_size) < 1 or cli.seed0 < 0:
        parser.error("Runs, epochs and batch size must be positive. The first seed must be nonnegative.")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    for dataset in cli.datasets:
        args = Settings(
            dataset=dataset, runs=cli.runs, seed0=cli.seed0, epochs=cli.epochs, batch_size=cli.batch_size
        )
        report(args, compare(args), cli.output)


if __name__ == "__main__":
    main()
