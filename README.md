# PyTorch Differentiable Optics

用原生 PyTorch 从零实现一个可微 Fourier optics 系统，复现 [TorchOptics](https://arxiv.org/abs/2411.18591) 论文 Figure 4 的三平面相位调制器逆向设计。

**English:** A self-contained implementation of the TorchOptics Figure 4 inverse-design pipeline in native PyTorch — three trainable phase-only masks, angular-spectrum propagation, complex autograd, a mode-overlap loss, and Adam. No domain-specific optics library is required.

<p align="center">
  <img src="assets/optimized-output.png" width="760" alt="Input, target and optimized output intensity">
</p>

<p align="center">
  <img src="assets/phase-masks.png" width="760" alt="Learned phase masks">
</p>

<p align="center">
  <img src="assets/optimization-curve.png" width="420" alt="Optimization curve">
</p>

## 系统

输入是一束轴上 Gaussian beam，经过三块 phase-only modulator 和三段 0.2 m 的自由空间传播，目标是在输出面得到四束 Gaussian beam：

```text
U_in → M1 → P(0.2 m) → M2 → P(0.2 m) → M3 → P(0.2 m) → U_out
```

其中 `M_i = exp(i φ_i)`，`φ_i` 是可训练参数。

## 实现要点

- **角谱法（ASM）**：用 `torch.fft.fft2` / `ifft2` 实现复数 FFT，传播核为 `H = exp(i z sqrt(k² - kx² - ky²))`。
- **相位调制**：三块 mask 直接写成 `torch.nn.Parameter`，没有用任何光学库封装。
- **复数自动微分**：全程 `float64` / `complex128`，直接对复数光场做 `backward()`。
- **损失函数**：mode-overlap efficiency
  `η = |⟨U_target, U_out⟩|² / (P_out · P_target)`，损失为 `L = 1 - η`。
- **优化器**：Adam，`lr = 0.1`。
- **设备**：有 CUDA 时自动用 GPU，否则 CPU。

## 数值参数

| 参数 | 值 |
| --- | --- |
| 网格 | 250 × 250 |
| 像素间距 | 10 µm |
| 波长 | 700 nm |
| 输入 / 目标 Gaussian waist | 150 µm |
| 目标四束偏移 | ±0.5 mm |
| 每段传播距离 | 0.2 m |
| 迭代次数 | 100（论文为 400） |

## 快速开始

```bash
git clone https://github.com/darialan/pytorch-differentiable-optics.git
cd pytorch-differentiable-optics

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter lab notebooks/pytorch-inverse-design.ipynb
```

notebook 是自包含的，不需要额外的数据文件或本地模块，CPU 即可运行。

## 结果

训练前（[zero phase 输出](assets/zero-phase.png)）只是一团弥散光斑；经过 100 次 Adam 迭代，输出与目标四束基本重合，`1 - η` 从 **0.958** 降到 **0.011**，最终 `η ≈ 0.989`（CPU，约 4 秒）。

从上到下：输入 / 目标 / 优化后输出的强度分布；三块相位调制器学到的相位分布；优化曲线。

## 仓库结构

```text
.
├── notebooks/
│   └── pytorch-inverse-design.ipynb
├── assets/
│   ├── optimized-output.png
│   ├── phase-masks.png
│   ├── zero-phase.png
│   └── optimization-curve.png
├── requirements.txt
├── LICENSE
└── README.md
```

## 参考

- TorchOptics: *An open-source Python library for differentiable Fourier optics simulations* — [arXiv:2411.18591](https://arxiv.org/abs/2411.18591)
- 文章：**用 PyTorch 实现一个可微光学逆向设计系统** — [微信公众号](https://mp.weixin.qq.com/s/rm-WPeS5dbSEgBomxnWJSg)

## License

[MIT](LICENSE)
