<div style="font-family: 'Times New Roman', Times, serif;" markdown="1">

# FBCPINN
## Run the experiment
The code is on the master branch.
Open a terminal in the folder containing [main.py](main.py). Use Python 3.10 with PyTorch 2.7.1, NumPy 1.26.4 and pandas 2.3.1. The package includes the cycling data and [prior edge table](prior.csv).

Run all eight models on HUST with the default settings.

```bash
python main.py
```

Run the comparison on all six datasets.

```bash
python main.py --datasets HUST MIT XJTU TJU1 TJU2 TJU3
```


## Experimental settings

[settings.py](settings.py) defines the defaults. Use `--datasets`, `--runs`, `--seed0`, `--epochs`, `--batch-size` and `--output` to override them.

| Parameter | Default setting |
| --- | --- |
| Training | HUST, 10 runs, seeds 1–10, 200 epochs per model, batch size 512 |
| Cell split | Within each operating group, reserve about 20% each for validation and testing. Keep groups with fewer than three cells in training. |
| Input scaling | Fit min–max scaling to the 0.2nd and 99.8th percentiles of the training features. Scale cycle indices using the median final cycle index of training cells. |
| Operating conditions | Use the first 10 cycles for the fingerprint, with up to 4 principal components and at least 5 training cells per component. Include physical conditions for TJU. |
| Model selection | Apply exponential weight averaging with a half-life of 2 epochs. Select the snapshot with the lowest validation MSE among epochs 30, 70, 150 and 200. Shorter runs include the final epoch. |

## Dataset sizes

The split counts refer to individual battery cells.

| Dataset | Nominal capacity (Ah) | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| HUST | 1.1 | 43 | 17 | 17 |
| MIT | 1.1 | 75 | 25 | 25 |
| XJTU | 2.0 | 29 | 13 | 13 |
| TJU1 | 3.5 | 38 | 14 | 14 |
| TJU2 | 3.5 | 31 | 12 | 12 |
| TJU3 | 2.5 | 3 | 3 | 3 |

## Model parameters

| Model | Configuration |
| --- | --- |
| PDNN | Physics and monotonicity weights of 0.7 and 0.2, gate penalty of 0.01 |
| PINN and FPINN | Physics and monotonicity weights of 0.7 and 0.2. The dynamics network has 3 layers, width 60 and learning rate 0.001. FPINN uses 16 fuzzy rules. |
| DANN | Unsupervised domain adaptation with a domain loss weight of 0.1. The discriminator uses unlabeled test inputs during training. |
| TCN | 2 dilated residual blocks with 48 channels |
| CNN-Transformer | 2 convolutional layers, 2 encoder layers, 4 attention heads and hidden width 64 |
| Fuzzy-BLS | 8 subsystems with 4 rules each and 64 enhancement nodes |
| FBCPINN | 32 fuzzy rules, 96 enhancement nodes and a rank-4 mechanism shift in the full architecture. The solution and mechanism learning rates start at 0.003 and 0.001. Cosine restarts use an initial period of 10 epochs, a multiplier of 2 and a minimum rate of 0.00001. |
| FBCPINN losses | Initial physics, monotonicity and invariance weights of 0.2, 0.04 and 0.1. A 6-rule controller updates every 10 steps at a learning rate of 0.05. After epoch 70, the weights stay fixed at their mean over epochs 31–70, with the monotonicity weight capped at 0.08. |

## Device and software

The program uses CUDA when available and otherwise runs on the CPU. The following configuration was used for verification.

| Component | Configuration                                        |
| --- |------------------------------------------------------|
| CPU | Intel Core Ultra 7 270K Plus                         |
| System memory | 32 GiB usable                                        |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16,311 MiB of GPU memory |
| NVIDIA driver | 617.14                                               |
| Operating system | Windows 11 Pro 25H2, build 26200.9457                |
| Python | 3.10.22, 64-bit                                      |
| Deep learning | PyTorch 2.7.1+cu128, CUDA 12.8, cuDNN 9.7.1          |
| Data processing | NumPy 1.26.4, pandas 2.3.1                           |

</div>
