# NRD 非线性反应扩散反问题

本实验学习从对数扩散系数场 $a$ 到方程解 $u$ 的映射，再由 100 个稀疏观测反演 $a$。问题设置参考 [Derivative-Informed Fourier Neural Operator，第 6.1–6.2 节](https://arxiv.org/pdf/2512.14086v2#page=26)。主实验采用 $M=3$、$t=2.5\times10^{-3}$，比较修正中点 DIOL-FNO 与仅使用输出标签的 FNO。

在仓库根目录 `Derivative-Informed-Operator-Learning` 运行下列 PowerShell 命令。

图片和统计表写入 `data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3/figures/`。

**目录约定**

```text
data/NRD/data/
├── fno/
│   ├── train/train.npz                  # 最大预算用的 6144 个独立样本
│   ├── validation/                      # FNO 独立验证分片
│   ├── subsets/x*/output/               # 四档 FNO 训练、验证和测试数组
│   └── training/x*/output/seed*/        # FNO 权重和训练记录
├── m3_t2p5e-3_val512_test512_d1e-3/
│   ├── train/                           # 原始 OU 组，两个方法从这里选训练样本
│   ├── validation/                      # DIOL-FNO 验证组
│   ├── test/                            # 两个方法共用的测试三点
│   ├── subsets/subset_plan.json         # 两个方法的统一划分和校验信息
│   ├── subsets/x*/diol/                 # 四档 DIOL-FNO 数组
│   ├── training/x*/diol/seed*/          # DIOL-FNO 权重和训练记录
│   ├── ensemble_metrics.json            # 集成评估及单个模型的测试结果
│   ├── optimize_risk_newton_cg_8starts/ # 有限元 MAP 参考
│   ├── optimization_map_8starts/        # 两种代理的 MAP 和 PDE 复核
│   ├── member_predictions_at_ensemble_map/
│   ├── figures/                         # 论文图、辅助图和 CSV
│   └── pipeline/                        # 运行记录、原始图件和校验信息
├── m2_t2p5e-3_val512_test512_d1e-3/
├── m4_t2p5e-3_val512_test512_d1e-3/
├── m3_t2p5e-4_val512_test512_d1e-3/
└── m3_t2p5e-2_val512_test512_d1e-3/
```

`--data-dir` 指向包含数据配置和 `subsets/subset_plan.json` 的实验目录。主实验下用 `--arm output` 选择 FNO，程序会自动查找同级 `fno/`。`fno/` 依赖主实验的划分清单，不能把它直接传给 `--data-dir`。训练和绘图默认根据 `--M`、`--t` 选目录。显式指定路径时，传入的采样参数必须与保存的配置一致。


## 0. 环境和反问题

### Python 环境

NRD 和 NACA 共用 [requirements.txt](../../requirements.txt)。仅在没有现成环境时运行以下命令。

```powershell
python -m pip install -r requirements.txt
```

有限元求解器使用 NumPy 和 SciPy 在 CPU 上进行双精度计算。训练命令默认使用支持 CUDA 的 PyTorch。下文第 1–5 节解释主实验的各个步骤。

### 方程与网格

在单位方形上，状态满足

\[
-\nabla\cdot\left(e^{a(x)}\nabla u(x)\right)+u(x)^3=f(x),
\qquad u|_{\partial\Omega}=0,\qquad \Omega=(0,1)^2.
\]

未知量是 log-diffusivity `a`，扩散系数为 `exp(a)`。源项由四个 Gaussian bumps 构成。参考论文 v2 采用每轴 64 个单元的线性三角形有限元，对应 65×65 节点；输入和状态均用 P1 场表示，输出空间为 `L²(Ω)`。[原始设置，v2 第 27 页](https://arxiv.org/pdf/2512.14086v2#page=27)

- 参数场保留全部 **4225 个节点自由度**，包括参数边界节点；状态的零 Dirichlet 条件不作用于参数场。
- 状态有 63×63 个内部未知数，输出仍存为含零边界的 65×65 数组。

### 问题设置

主实验参考论文，采用以下本仓库固定的参数真值和带噪观测；图形恢复的参数及引用模型的约定分别注明来源。

| 项目 | 本仓库冻结设置 | 数值来源 |
| --- | --- | --- |
| 四个源项中心 | `(0.2,0.1), (0.9,0.3), (0.1,0.5), (0.7,0.8)` | Figure 3 源项图的等高线重建 |
| 每个 Gaussian | `sigma=0.1`，幅值 `1/(2*pi*sigma²)` | 同一图形重建，不是正文给出的精确公式 |
| 观测点 | `linspace(0.1,0.9,10) × linspace(0.1,0.9,10)`，共 **100 点** | v2 Figure 3 中 100 个圆形 marker 的矢量坐标恢复 |
| 真值 | 圆弧 `−4`、方块 `+2`、背景 `−2` | 按用户指定采用 v2 Figure 5 的名义整数值；几何参考引用模型 |
| prior 边界 | Robin 约定 | 参考论文引用的 NRD 模型及 hIPPYlib 约定 |
| 噪声 | 1%，以无噪观测最大绝对值定标 | 1% 来自正文；最大绝对值规则来自引用模型 |

源项明确写为

\[
f(x)=\sum_{j=1}^{4}\frac1{2\pi(0.1)^2}
\exp\left(-\frac{|x-c_j|^2}{2(0.1)^2}\right).
\]

源项与观测图形均来自 [v2 第 27 页 Figure 3](https://arxiv.org/pdf/2512.14086v2#page=27)。将恢复的源项按图形的 P1 绘图网格评价在 15.6 等值线的 74 个顶点上，数值对 15.6 的 RMSE 为 `1.53e-8`，支持这一源项公式。真值几何与边界/噪声约定参考 [Cao 等的 NRD 模型，固定 commit](https://github.com/dinoSciML/geometric_mcmc/blob/4d86827047576f93b6a16f336e821dcde9dd79da/application/nonlinear_diffusion_reaction/ndr_model.py)，只作为参数出处；真值幅值按用户指定采用 v2 Figure 5 的名义整数值。

真值分为两个闭区域和背景。圆弧区域以 `(0.8,0.2)` 为圆心，半径位于 `[0.5,0.6]` 且满足 `x≤0.8, y≥0.2`，取 `a_true=-4`；矩形 `[0.6,0.8]×[0.2,0.4]` 取 `a_true=2`；其余背景取 `a_true=-2`。在 65×65 参数节点评价该函数，得到本离散问题的 P1 真值；各边界判断包含等号。两个区域取不同数值，不能合并为同一个高扩散 inclusion。

这三档整数值对应 [v2 第 29 页 Figure 5](https://arxiv.org/pdf/2512.14086v2#page=29) 所示的名义值，并由用户明确指定为本实验设置。它是固定的非 Gaussian 真值，不以 prior 随机样本替代。

### 先验、Cameron–Martin 范数和离散正则化

参考先验为中心 Gaussian，其协方差是

\[
C=\left(\frac{10}{3}I-\frac1{30}\Delta\right)^{-2}.
\]

在完整 P1 参数空间，令 `M` 为一致质量矩阵，`K` 为 Laplacian 刚度矩阵，`B_∂` 为边界质量矩阵。本实现采用引用模型的 Robin 约定：

\[
A=\frac{10}{3}M+\frac1{30}K+\beta_R B_\partial,
\qquad \beta_R=\frac{\sqrt{(10/3)(1/30)}}{1.42}.
\]

离散采样和先验惩罚必须配套。若 `w` 为协方差 `M` 的 Gaussian 载荷，解 `Aa=w`，则参数节点向量的协方差为

\[
C_h=A^{-1}MA^{-T},\qquad
R_h(a)=\frac12a^TA^TM^{-1}Aa.
\]

实现中使用一致质量矩阵的带状 Cholesky 分解 `M=LLᵀ`，以 **4225 维** `xi~N(0,I)` 生成 `a=A⁻¹Lxi`，没有 KL 截断。反演也可在这套完整白化坐标中进行，此时先验项精确等于 `0.5||xi||²`。这区别于将 Euclidean 白噪声直接作为 `Aa=xi` 的右端；后者会得到另一种离散先验。Robin 参数来自引用模型的约定，第 6.2 节正文没有明确给出；不将它写成原文显式参数。

### 观测模型与 MAP 目标

令 `F_h(a)` 为完整节点上的离散状态，`H_h∈R^(100×4225)` 为在上述 100 个观测点作 P1 重心插值的稀疏矩阵。先由固定真值计算无噪观测，再生成一次带噪观测：

\[
y_{\mathrm{clean}}=H_hF_h(a_{\mathrm{true}}),\qquad
\gamma=0.01\max_i|(y_{\mathrm{clean}})_i|,\qquad
y=y_{\mathrm{clean}}+\gamma\epsilon,\quad \epsilon\sim N(0,I_{100}).
\]

噪声协方差为 `Γ=gamma² I_100`。观测 `y` 和噪声标准差 `gamma` 在优化前冻结，所有方法共用，优化过程中不重新定标。本实验求解贝叶斯最大后验（MAP）问题，忽略与参数无关的常数后，目标为

\[
\min_{a\in\mathbb R^{4225}}J_h(a;y)
=\frac1{2\gamma^2}\|H_hF_h(a)-y\|_2^2
+\frac12a^TA^TM^{-1}Aa.
\]

代码通过 `a=A⁻¹Lxi` 在完整白化坐标 `xi` 中优化，先验项为 `0.5||xi||²`。参数边界节点同样参与优化；仅状态满足零 Dirichlet 条件。PDE-MAP 与代理 MAP 的实现及八初值协议见第 4 节。


### NRD 离散求解与导数检查

所有主标签、观测、PDE 参考反演和候选的 PDE 验证使用同一离散算子 `F_h(a)`。正方形单元沿左下至右上对角线剖分；场数组按 `[ix,iy]`、C-order 存储。采用对五次多项式精确的七点正权三角积分规则，在积分点评价 `exp(a_h)`，不先插值节点 `exp(a)`；指数扩散项按该规则作数值积分。数据生成的非线性 PDE 使用带回溯的 Newton 外层，每步线性系统使用 SciPy 稀疏直接 LU；不在状态求解内使用 CG。下文 MAP 参数优化的 Newton-CG 是另一层算法。这些离散实现细节是本仓库冻结的选择。

弱残量包含扩散和反应两部分：

\[
\mathcal R_h(u,a)[v]
=\int_\Omega e^{a_h}\nabla u_h\cdot\nabla v_h
+u_h^3v_h-fv_h\,dx.
\]

Newton Jacobian 必须包含反应项 `3u_h²`。在已收敛状态处，精确离散 tangent 和 adjoint 满足

\[
R_u w=-R_a z,\qquad
R_u^T\lambda=H_h^T\Gamma^{-1}(H_hu-y).
\]

只用扩散刚度矩阵代替 `R_u` 会漏掉 NRD 的非线性敏感性。数据质量检查使用重新计算的**非线性残量**；线性子问题收敛不能替代非线性收敛。

正式生成前完成小规模检查：可制造解的网格收敛、Newton 残量、tangent 与中心差分、adjoint 与方向导数、观测算子及其转置、先验协方差/质量矩阵约定，以及收紧求解容差后的 OU 差商稳定性。只对同一个离散问题比较代理误差；细网格真值的检验单列为离散误差实验。


### `fem_solver.py` 使用方法

[fem_solver.py](fem_solver.py) 提供可导入的 `NRDFEMSolver` 类，没有命令行入口；直接执行该文件不会生成数据。主要接口为：

| 调用 | 返回值与含义 |
| --- | --- |
| `solver.solve(a)` | `(u, quality)`：给定节点 log-diffusivity，求解非线性状态 |
| `solver.tangent(a, z, state=u)` | `(w, quality)`：计算精确离散方向导数 `w=DF_h(a)[z]` |
| `solver.adjoint(a, u, g_u)` | `g_a`：计算 `DF_h(a)ᵀ g_u`，返回参数节点的 Euclidean 梯度，不返回伴随变量 `lambda` |

默认构造参数是 `cells_per_axis=64`、`relative_tolerance=1e-10`、`absolute_tolerance=1e-12`、`max_iterations=50`，源项默认为上述四个 Gaussian。输入 `a`、`z`、`u`、`g_u` 接受 `(65,65)` 数组或 C-order 展平的 `(4225,)` 向量；返回的场为 `(65,65)`、`float64` 数组。网格改变时，形状相应改为 `(cells_per_axis+1, cells_per_axis+1)`。参数 `a` 和方向 `z` 的边界值不要求为零，传入的状态 `u` 必须在边界严格为零。

下面是可直接粘贴到 PowerShell 的单样本示例，使用当前共享环境。示例取 `a=0`（即扩散系数为 1），依次计算状态、一个方向导数，以及状态能量 `Q(a)=0.5*uᵀMu` 对参数的梯度；只在内存计算，不写数据文件。

```powershell
@'
import numpy as np
from script.NRD.fem_solver import NRDFEMSolver

solver = NRDFEMSolver(cells_per_axis=64)
a = np.zeros((solver.n, solver.n), dtype=np.float64)
u, forward_quality = solver.solve(a)

x, y = np.meshgrid(solver.nodes, solver.nodes, indexing="ij")
z = np.sin(np.pi*x) * np.sin(np.pi*y)
w, tangent_quality = solver.tangent(a, z, state=u)

# Q = 0.5 * u.T @ M @ u, so its Euclidean state gradient is M @ u.
g_u = solver.mass_matrix @ u.ravel(order="C")
g_a = solver.adjoint(a, u, g_u)

print("state shape:", u.shape)
print("Newton iterations:", forward_quality["iterations"])
print("forward relative residual:", forward_quality["relative_residual"])
print("tangent relative residual:", tangent_quality["relative_residual"])
print("dQ via tangent:", float(g_u @ w.ravel(order="C")))
print("dQ via adjoint:", float(g_a.ravel(order="C") @ z.ravel(order="C")))
print("solve counts:", solver.counters)
'@ | python -
```

最后两个方向导数应在数值误差内一致。`adjoint` 接收的是目标函数对状态节点值的 Euclidean 导数：例如上述 FE 能量需传入 `M @ u`，MAP 观测误差则传入 `H_h.T @ ((H_h @ u.ravel()-y)/gamma**2)`。其输出尚未包含先验梯度，也尚未转换为白化坐标的梯度。

`tangent(..., state=u)` 和 `adjoint(a,u,...)` 需要同一个参数及源项下已收敛的状态；省略 `tangent` 的 `state` 时，会先额外调用一次 `solve(a)`。同一 `(a,u)` 的切线和伴随计算复用线性化 Jacobian 的 LU 分解。`quality` 记录残量、求解次数和耗时，正向求解还记录 Newton 迭代数、回溯次数及 `converged=True`；未收敛时抛出异常。正向停止条件为内部节点非线性残量的 Euclidean 范数不超过 `max(absolute_tolerance, relative_tolerance*||load_interior||₂)`。

自定义源项可在构造时传入 `forcing=常数` 或向量化函数 `forcing(x,y)`；后者应返回能广播到积分点数组形状的数值。仅覆盖某次正向求解的源项可用 `solve(a, forcing=...)`，随后做导数计算时应显式传入这次返回的 `u`。正式实验按配置构造同一个求解器：

```python
from script.NRD.data_utility import load_config, make_solver

config = load_config("script/NRD/configs/nrd_triples.json")
solver = make_solver(config)
```

`solver.metadata()` 返回网格、积分、源项及容差说明，`solver.counters` 返回累计求解次数。上述类只负责 PDE 和离散导数；先验采样与观测插值位于 [data_utility.py](data_utility.py)，批量数据生成见第 1 节。

## 1. 生成与划分数据

主实验使用 [nrd_triples.json](configs/nrd_triples.json)。`--triples` 是历史命令名，训练和验证均支持 $M$ 个 OU 邻点。先独立采样 $a_0,\xi_1,\ldots,\xi_M\sim\mathcal N(0,C)$，再生成

$$
a_j=e^{-t}a_0+\sqrt{1-e^{-2t}}\,\xi_j,\qquad j=1,\ldots,M.
$$

每个 $a_j$ 都服从原先验，同组两点的相关系数为 $e^{-2t}$。只在 $M$ 个邻点求解 PDE，中心 $a_0$ 不计入训练标签。

```powershell
python -m script.NRD.generate_data --triples --M 3 --t 2.5e-3 --dry-run
python -m script.NRD.generate_data --triples --M 3 --t 2.5e-3 --workers 4 --generate
python -m script.NRD.generate_data --subsets --generate
```

第 2 条命令生成原始数据。第 3 条命令从已保存的配置构建四档嵌套子集，不调用 PDE 求解器。若要检查原始分片、采样和残量，可单独运行 `python -m script.NRD.generate_data --verify`，报告保存在 `data/NRD/checks/`。

| 数据 | 组数和每组点数 | 标签数 | 用途 |
|---|---:|---:|---|
| 主训练池 | 24576 × 3 | 73728 | 从同一组序列提取两种方法的训练子集 |
| DIOL-FNO 验证 | 512 × 3 | 1536 | 按训练时的 OU 规则生成 |
| FNO 验证 | 512 × 3 | 1536 | 独立样本，每三个打包存储 |
| 共享测试 | 512 × 3 | 1536 | 每个中心和两侧扰动点 |

完整数据池包含 78336 个标签。表中训练池是原始数据规模，论文横轴是**单个模型实际使用的训练标签数**。在预算 $B=NM$ 下，DIOL-FNO 取前 $N$ 组的全部邻点，FNO 取前 $B$ 个独立组的第一个邻点。两种方法会共享部分输入。四档子集均从同一序列开头取样，预算之间无需重复求解。

| `--scale` | 路径 | 每种方法的训练标签数 $B$ | DIOL-FNO 组数 $N$ | FNO 独立样本数 |
|---:|---|---:|---:|---:|
| 0.25 | `x0.25` | 768 | 256 | 768 |
| 0.5 | `x0.5` | 1536 | 512 | 1536 |
| 1 | `x1` | 3072 | 1024 | 3072 |
| 2 | `x2` | 6144 | 2048 | 6144 |

每档的 `diol/` 和 `output/` 分别包含 `train.npz`、`validation.npz`、`test.npz` 和 `config.json`。`fno/train/train.npz` 与最大档 FNO 训练数组相同。读取脚本统一从主实验的 `subsets/` 查找清单。

```python
from script.NRD.data_utility import load_subset_arrays
from script.NRD.layout import DEFAULT_DATA

subsets = DEFAULT_DATA / "subsets"
a, u = load_subset_arrays(subsets, 2, "diol", "train")    # (2048, 3, 65, 65)
x, y = load_subset_arrays(subsets, 2, "output", "train")  # (6144, 65, 65)
```

## 2. 训练 FNO 和 DIOL-FNO

主实验的两种模型共用 [training_nrd_subsets.json](configs/training_nrd_subsets.json) 中的网络和优化参数。以下命令用于单独训练。如果已按开头的完整流程运行，这里无需再训练。

```powershell
# 查看全部 40 个模型的数据和权重路径
python -m script.NRD.train_fno --all --dry-run

# 分别训练两种方法，也可合并为 --all --device cuda
python -m script.NRD.train_fno --all --arm output --device cuda
python -m script.NRD.train_fno --all --arm diol --device cuda

# 单独运行一个模型
python -m script.NRD.train_fno --scale 2 --arm diol --seed 20260920 --device cuda
```

每种方法每档用 `20260920` 至 `20260924` 五个种子独立初始化。FNO 使用 4 层、64 个隐藏通道、每个方向 32 个 Fourier 模态、16 个网格点的填充。优化器为 Adam，学习率由 OneCycleLR 调整，训练 500 个 epoch。每批共 48 个标签，主实验中为 16 组三点或 48 个独立样本。输入和输出的归一化统计量只从各自训练子集估计。

### 修正中点和损失

记 $G_\theta$ 为代理，$u_j=F_h(a_j)$，$\|v\|_h=(v^\top M_hv)^{1/2}$，其中 $M_h$ 为 P1 一致质量矩阵。对同组所有 $j<k$，定义

$$
q_t=\sqrt{\frac{1+e^{-2t}}2},\qquad
a^*_{jk}=\frac{a_j+a_k}{2q_t},\qquad
\Delta a_{jk}=a_k-a_j,\qquad \Delta u_{jk}=u_k-u_j.
$$

修正使 $a^*_{jk}$ 服从原高斯先验。DIOL-FNO 对每组计算

$$
\ell_\theta=
\frac1M\sum_{j=1}^M
\frac{\|G_\theta(a_j)-u_j\|_h}{\|u_j\|_h}
+\frac{1}{\binom M2}\sum_{j<k}
\frac{\|DG_\theta(a^*_{jk})[\Delta a_{jk}]-\Delta u_{jk}\|_h}
     {\|\Delta u_{jk}\|_h}.
$$

训练损失为各组损失的均值。两个相对误差均不平方，权重相同。差分步长在相对误差中约掉，分母下限为数值类型的机器精度。仅对代理计算 Jacobian–向量积（JVP）。FNO 对独立样本只计算输出相对误差。

每个 epoch 按相应方法的验证损失选择 `best.pt`。同目录的 `last.pt` 用于续训，`protocol.json`、`history.json`、`metrics.json` 记录训练设置、曲线和测试误差。已完成且校验一致的模型会被复用。`--output-root` 会覆盖两种方法的默认权重根目录，标准实验无需指定。

## 3. 测试误差与集成评估

测试集使用独立的 512 个中心 $a$ 和先验方向 $v$，方向按 $\|v\|_h=1$ 归一化。两侧输入为 $a_\pm=a\pm 0.0005v$，参考 JVP 为

$$
\frac{F_h(a_+)-F_h(a_-)}{\|a_+-a_-\|_h}.
$$

在中心比较解与 JVP 的相对有限元 $L^2$ 误差。对每个模型先求 512 个样本的平均相对误差，再对五个种子取均值和样本标准差（`ddof=1`）。这是论文测试误差图的统计方式。

集成评估先平均五个成员在物理单位下的预测，再计算误差。完整流程已写出 `ensemble_metrics.json`。若单独复查集成结果，可指定新文件，避免覆盖已核验的记录。

```powershell
python -m script.NRD.evaluate_ensembles --device cuda --output-path data/NRD/checks/ensemble_recheck.json
```

手动分步运行时，首次评估可省略 `--output-path`，将结果存到实验目录。敏感性实验只训练 DIOL-FNO，直接用第 6 节的 `--test-errors` 与共享 FNO 比较。

## 4. MAP 反演

在白化坐标中令 $a=A^{-1}L\xi$。代理采用五个模型预测的均值 $\overline G(a)=\tfrac15\sum_{k=1}^5 G_{\theta_k}(a)$，目标函数为

$$
J(\xi)=\frac{\|H_h\overline G(A^{-1}L\xi)-y\|_2^2}{2\gamma^2}
      +\frac12\|\xi\|_2^2.
$$

有限元参考将 $\overline G$ 换成 $F_h$。三种方法共用观测、先验和 8 个初值，包括零向量和 7 个标准高斯样本。Newton–CG 使用双精度，最多迭代 300 次，梯度容差为 $10^{-6}$。前 5 次迭代采用 Gauss–Newton 近似，之后使用完整 Hessian–向量积。

每组优先选择**已收敛且自身目标函数最小**的解。若无收敛解，程序会标记未收敛并保留目标值最小的有限候选。选定代理解后再用有限元求解器复核。重建误差相对于有限元 MAP 计算，八个起点不参与误差平均。

完整流程已包含以下各步。单独运行时按以下顺序执行，先完成第 2 节的模型训练。

```powershell
python -m script.NRD.optimize_risk reference
python -m script.NRD.optimize_risk search --device cuda
python -m script.NRD.optimize_risk verify
python -m script.NRD.optimize_risk predict-members --results-dirs data/NRD/data/m3_t2p5e-3_val512_test512_d1e-3/optimization_map_8starts --device cuda
```

`reference` 生成或读取观测，并计算有限元 MAP。`search` 对两种方法和四档预算共运行 64 次优化。`verify` 复核已选定的候选。`predict-members` 导出五个成员在同一 MAP 输入上的预测，供 `--inversion` 核对集成均值。

## 5. 复现论文图片

使用以下输入和输出绘制文中图片。`--output-dir` 可指定其他目录，默认写到当前实验的 `figures/`。绘图不会自动修改 `Paper/figs/`。

| 参数 | 主要输出 | 说明 |
|---|---|---|
| `--visualization-sample --seed 123` | `NRD_visualization_sample.png` | 用指定种子采样并求解一次 PDE，绘制源项、参数场、状态场及传感器位置 |
| `--test-errors` | `NRD_test_error_mean_std.png`、`NRD_test_error_statistics.csv` | 读取主实验集成评估中的单模型误差和 `data/NRD/poisson_results.npz` 中的 DIFNO 对比数据 |
| `--inversion --scale 2` | `NRD_inversion_x2.png`、`NRD_inversion_errors_x2.csv`、`NRD_inversion_objectives_x2.csv` | 展示真值、有限元 MAP 和两种代理在 6144 个训练标签下的 MAP。CSV 包含四档结果 |

测试误差表中的 `state_error_mean_percent` 和 `jvp_error_mean_percent` 是百分数。反演表中的 `parameter_error_percent_to_PDE_MAP` 是相对有限元 MAP 的百分比误差。


```powershell
python -m script.NRD.plot_results --visualization-sample --seed 123
python -m script.NRD.plot_results --test-errors
python -m script.NRD.plot_results --inversion --scale 2
```

## 6. 超参数敏感性分析

### 6.1 比较设置

复用主实验的 $M=3,t=0.0025$ 结果和同一套 FNO 基线。新实验只生成 DIOL-FNO 数据。每个设置包含 **6144 个训练标签、1536 个验证标签和 1536 个测试标签**，共 9216 个有效标签。各档使用相同的标签预算、训练轮数和五个随机种子。

| $M$ | $t$ | 最大训练组数 | 验证组数 | 每组差分对数 |
|---:|---|---:|---:|---:|
| 2 | 0.0025 | 3072 | 768 | 1 |
| 3 | 0.0025 | 2048 | 512 | 3 |
| 4 | 0.0025 | 1536 | 384 | 6 |
| 3 | 0.00025 | 2048 | 512 | 3 |
| 3 | 0.025 | 2048 | 512 | 3 |

目录名中的 `val512` 沿用主实验的标识。验证标签数固定为 1536，实际组数为 $1536/M$。`test512_d1e-3` 表示 512 个测试中心，两侧端点距离为 $10^{-3}$。

### 6.2 M 敏感性分析

固定 $t=0.0025$。以下 PowerShell 循环依次处理 $M=2,4$，只跑一组时把 `@(2, 4)` 改成 `@(2)` 或 `@(4)`。如果已生成数据和子集，直接运行循环中的训练、绘图命令即可。

```powershell
foreach ($M in @(2, 4)) {
    python -m script.NRD.generate_data --triples --M $M --t 2.5e-3 --diol-only --training-labels 6144 --workers 4 --generate
    if ($LASTEXITCODE -ne 0) { throw "M=$M 数据生成失败" }
    python -m script.NRD.generate_data --subsets --M $M --t 2.5e-3 --generate
    if ($LASTEXITCODE -ne 0) { throw "M=$M 子集构建失败" }
    python -m script.NRD.train_fno --all --arm diol --M $M --t 2.5e-3 --device cuda
    if ($LASTEXITCODE -ne 0) { throw "M=$M 训练失败" }
    python -m script.NRD.plot_results --test-errors --M $M --t 2.5e-3
    if ($LASTEXITCODE -ne 0) { throw "M=$M 绘图失败" }
}
```

### 6.3 t 敏感性分析

固定 $M=3$，训练与验证采用相同的 $t$。测试集保持不变。每个参数设置都有独立的权重目录，正在运行的设置无需再次启动。

```powershell
foreach ($t in @('2.5e-4', '2.5e-2')) {
    python -m script.NRD.generate_data --triples --M 3 --t $t --diol-only --training-labels 6144 --workers 4 --generate
    if ($LASTEXITCODE -ne 0) { throw "t=$t 数据生成失败" }
    python -m script.NRD.generate_data --subsets --M 3 --t $t --generate
    if ($LASTEXITCODE -ne 0) { throw "t=$t 子集构建失败" }
    python -m script.NRD.train_fno --all --arm diol --M 3 --t $t --device cuda
    if ($LASTEXITCODE -ne 0) { throw "t=$t 训练失败" }
    python -m script.NRD.plot_results --test-errors --M 3 --t $t
    if ($LASTEXITCODE -ne 0) { throw "t=$t 绘图失败" }
}
```

`--test-errors` 逐档核对敏感性实验与共享 FNO 的测试集，并检查模型配置、权重和完成状态。缺少模型时会报错。核对通过后，在对应实验的 `figures/` 生成 `NRD_test_error_mean_std.png` 和 `NRD_test_error_statistics.csv`。补充材料中比较 $M$ 或 $t$ 时，读取各 CSV 的 `diol` 行和主实验的 `output` 行。

### 6.4 单独检查差分误差

以下命令用离散 PDE 切线解检验修正中点处的差分近似，不依赖已训练的模型。结果保存在 `data/NRD/diagnostics/gaussian_reference_fd/samples128/`。

```powershell
python -m script.NRD.check_fd_consistency --samples 128 --times 2.5e-2 2.5e-3 2.5e-4 --seed 20261207
```

[sensitivity.py](sensitivity.py) 还支持单独创建实验计划，默认写入 `data/NRD/sensitivity/`。本节命令直接使用 `data/NRD/data/` 下的标准目录，无需另外执行计划脚本。
