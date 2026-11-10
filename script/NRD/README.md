# NRD：完整参数场的非线性扩散–反应反问题

本实验参考 [Derivative-Informed Fourier Neural Operator，arXiv v2，第 6.1–6.2 节](https://arxiv.org/pdf/2512.14086v2#page=26)。学习非线性扩散–反应方程的解算子，再由稀疏状态观测反演完整的 log-diffusivity 场。

以下命令均在仓库根目录 `Derivative-Informed-Operator-Learning` 用 PowerShell 运行。本 README 的当前协议是 **M=3 个 OU 邻点、训练时间 `t=dt=0.0025`、不使用 base 训练标签**。`dt` 指 OU 扰动时间，不是 PDE 时间步长。新实验的数据、划分、模型和反演结果统一使用 Git 忽略的独立目录 `data/NRD/data/m3_t2p5e-3/`。按第 1–5 步顺序运行，得到 x0.25/x0.5/x1/x2 比较。

旧协议的默认目录是 `data/NRD/data/`，对应 **base 加两个邻点、训练 `t=0.00125`**。如果本地保留了该协议的数据、模型或结果，它们不属于本次 M=3 实验，不移动、不覆盖，也不能当作新实验已完成的证据。下面的规模和标签数是新协议的计划值；生成、训练和反演是否完成，应以新目录中的已认证记录为准。


## 0. 环境和反问题

### Python 环境

NRD 与 NACA 共用仓库根目录的 [requirements.txt](../../requirements.txt) 和同一个 Python 3.12 环境。首次在仓库根目录创建环境时运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

本工作区已经使用上一级 `DINO/.venv` 作为共享环境，直接使用 `..\.venv\Scripts\python.exe` 即可，无需另建环境。下文若命令写为 `.\.venv\Scripts\python.exe`，在当前工作区将其替换为 `..\.venv\Scripts\python.exe`。

有限元求解器基于 NumPy/SciPy，在 CPU 上以 `float64` 运行，不依赖 Firedrake、FEniCS 或 WSL；FNO 训练使用同一环境中的 PyTorch。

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

第 6.1 节将 `X_δ` 定义为 `Ran(C^(1/2))`，范数为 `||C^(-1/2)a||_L2`，逆问题正则化为该范数平方的一半。这里的空间指标 `δ` 不是额外的正则化权重，也不是 OU 时间。[先验与逆问题约定，v2 第 26 页](https://arxiv.org/pdf/2512.14086v2#page=26)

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
'@ | ..\.venv\Scripts\python.exe -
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

## 1. 生成、划分数据

### 生成训练、验证和测试三点

训练遵循 NACA 的 M=3 邻点组织。先抽取独立 base `a₀~N(0,C_h)` 和三个相互独立、也独立于 base 的 Gaussian 创新 `z₁,z₂,z₃~N(0,C_h)`，构造

\[
a_r=\rho a_0+\beta z_r,\qquad
\rho=e^{-t},\quad \beta=\sqrt{1-e^{-2t}},\quad r=1,2,3,
\qquad t=0.0025.
\]

计算 `beta` 使用 `sqrt(-expm1(-2*t))`。每个训练组**只对三个邻点求解 PDE**，按 `[OU_neighbor_1,OU_neighbor_2,OU_neighbor_3]` 保存输入和状态；不计算、不保存 `F_h(a₀)`，base 不进入 output 或 derivative 监督。每组仍有三个状态标签，而不是四个。筛选前每个邻点保持同一离散先验，三个邻点在给定 base 后独立；不同组相互独立。标签不添加观测噪声。

`base_log_diffusivity` 和三个 `innovations` 只作为重建/核验元数据保存，不作为训练端点。保留已有 base、前两个创新的随机流 `10,11,12`，为第三创新增加流 `13`；改变训练时间意味着即使前两个创新不变，邻点位置与状态标签也改变，必须使用新的数据 cohort。

**Validation 设置保持原样**：512 组，`t_val=0.00125`，每组仍为 `[center,OU_neighbor_1,OU_neighbor_2]`，求解三个状态；其随机流不变。这里的中心继续用于验证损失，不能与“不使用训练 base 标签”混淆。

测试使用独立的 `a₀,z~N(0,C_h)` 和 `t_test=0.005`，令 `beta_test=sqrt(-expm1(-2*t_test))`，按 `[center,minus,plus]` 保存中心对称三点：

\[
a_0,\qquad a_-=a_0-\frac{\beta_{test}}2z,\qquad
a_+=a_0+\frac{\beta_{test}}2z.
\]

测试差商 `(F_h(a_+)-F_h(a_-))/beta_test` 作为中心处 `DF_h(a₀)[z]` 的近似参考。测试三点没有 OU 漂移，两侧点共用一个创新，其边缘分布与训练 OU 邻点不同。精确离散 tangent 仅用于额外检查，不作为这批训练标签。

新数据池计划包含 **24,576 个训练邻点三点组、512 个验证三点组、64 个测试三点组**，对应 73,728、1,536、192 个状态标签，总计 **75,456 个标签、197 个分片**。这个预算不包含任何训练 base 的 PDE 解。训练、验证、测试使用独立随机流；每组三个状态均通过有限值、零边界和非线性残量检查后才接收，失败时记录并按确定性候选顺序重试整组。实际完成数、失败数及重试成本以新 cohort 的 manifest 和 [核验报告](../../data/NRD/checks/m3_t2p5e-3/triples_verification.json) 为准。候选编号、随机流及重试规则由 [generate_data.py](generate_data.py) 和 [nrd_triples.json](configs/nrd_triples.json) 定义。

生成使用 [configs/nrd_triples.json](configs/nrd_triples.json)，其中 `triple_dataset.training_construction="three_OU_neighbors_without_base"`、`train_time=0.0025`。以下 `--triples` 命令使用新的独立数据目录；未带 `--triples` 的旧 `paper_nrd.json` 生成流程是历史兼容入口，不用于本次实验。在仓库根目录运行：

```powershell
# 查看生成计划
..\.venv\Scripts\python.exe -m script.NRD.generate_data --triples --dry-run

# 按配置生成；已有完整数据时校验并复用已提交分片
..\.venv\Scripts\python.exe -m script.NRD.generate_data --triples --generate --workers 4
```

上述配置生成完整数据池。下面四档划分只提取各自需要的前缀，其余已生成样本不参与这四档训练。

### 核验已生成的三点数据

核验实现统一为 [data_utility.py](data_utility.py) 的 `verify_triples`，命令行入口为 `generate_data.py --verify`：

```powershell
# 查看核验输入和报告位置，不写文件
..\.venv\Scripts\python.exe -m script.NRD.generate_data --verify --dry-run `
  --data-dir data/NRD/data/m3_t2p5e-3

# 核验完整数据池；报告写在数据目录之外
..\.venv\Scripts\python.exe -m script.NRD.generate_data --verify `
  --data-dir data/NRD/data/m3_t2p5e-3 `
  --output data/NRD/checks/m3_t2p5e-3/triples_verification.json
```

`--verify` 直接执行核验，无需 `--generate`；加 `--dry-run` 则仅显示计划。默认数据目录为 `data/NRD/data/m3_t2p5e-3`，默认报告为 `data/NRD/checks/m3_t2p5e-3/triples_verification.json`；可用 `--output` 指定新的报告路径，保留以前的核验报告。报告必须位于被核验的数据目录之外。该模式不接受生成配置、规模、并行 worker 等生成或划分参数。

核验逐分片检查协议与文件哈希、数组形状和有限值、零边界、样本顺序、OU/中心对称三点构造及尝试记录；另对**每个分片的第一组三点**独立复现先验采样，并重新组装三个状态的非线性 PDE 残量。它读取已有状态，不重新求解 PDE，不生成标签，也不改动原始数据。报告记录检查范围、残量、尝试成本及失败原因；不完整或不一致的数据会报错。

### 四档等标签预算划分

本次比较只使用以下四个规模。DIOL-FNO（`diol`）取前 `N` 个训练邻点三点组；FNO（`output`）从前 `3N` 个相互独立组中各取**第一个邻点**及其状态，因此 FNO 的 `3N` 个输入相互独立且保持先验边缘分布，两种方法均使用 `Q=3N` 个 PDE 状态标签。

| 规模 | DIOL-FNO 邻点组数 N | FNO（Output）独立邻点数 | 每种方法 forward 标签 Q=3N |
| --- | ---: | ---: | ---: |
| x0.25 | 256 | 768 | 768 |
| x0.5 | 512 | 1,536 | 1,536 |
| x1 | 1,024 | 3,072 | 3,072 |
| x2 | 2,048 | 6,144 | 6,144 |


例如，**x1 的 DIOL 使用前 1,024 组的全部三个邻点，output 使用前 3,072 组各自的第一个邻点；前 1,024 组的第一个邻点及其状态标签在两种方法间共享**。同一方法的四档训练集按 `x0.25 ⊂ x0.5 ⊂ x1 ⊂ x2` 逐级包含，样本顺序保持不变，五个训练种子使用同一划分。因此这里控制的是**每种方法实际使用的训练标签数量**，不是两种方法输入位置完全相同或彼此独立，也不是训练计算量相同。

所有规模、两种方法和五个种子共用同一份 **512 组验证三点**与 **64 组测试三点**。验证集用于选择 checkpoint：FNO 使用端点 output 损失，DIOL-FNO 使用端点 output 加三条边的中点 JVP 损失，定义见第 2 节。测试集只在选模完成后评估，不参与训练或选模。

### 生成与划分的代码入口

数据准备集中在 [data_utility.py](data_utility.py) 和 [generate_data.py](generate_data.py)：

| 文件 | 主要接口 | 职责 |
| --- | --- | --- |
| `data_utility.py` | `GaussianFEMPrior`、`ou_neighbors`、`ou_triple`、`make_solver` | 构造完整有限元先验、仅邻点的训练组、中心加邻点的验证组和 PDE 求解器 |
| `generate_data.py` | `plan_triples`、`run_triples` | 规划或并行生成三点，检查求解质量，保存分片、协议和尝试记录 |
| `data_utility.py` | `verify_triples` | 独立核验完整三点数据，重建尝试记录并抽样复核非线性残量 |
| `generate_data.py` | `--verify` | 提供三点核验入口，`--output` 指定报告，PDE 求解次数为零 |
| `data_utility.py` | `normalize_scale`、`normalize_scales`、`scale_label`、`scaled_triple_count` | 统一规模校验、目录标签和整数样本数计算，供划分、训练、评估、优化及作图使用 |
| `data_utility.py` | `plan_subsets`、`build_subsets` | 按四档预算提取前缀，写出子集文件，验证共享第一个邻点与逐级包含关系 |
| `data_utility.py` | `authenticate_subsets`、`load_subset_arrays` | 校验来源和文件哈希，读取指定规模、方法及 split 的数组供训练使用 |
| `generate_data.py` | `--subsets` | 提供划分的命令行入口，只整理已有标签，PDE 求解次数为零 |

原始三点池完整后，在仓库根目录生成四档子集：

```powershell
# 查看划分计划，只读
..\.venv\Scripts\python.exe -m script.NRD.generate_data --subsets --dry-run `
  --data-dir data/NRD/data/m3_t2p5e-3 --scales 0.25 0.5 1 2

# 写出 train.npz、validation.npz、test.npz、config.json 和 subset_plan.json
..\.venv\Scripts\python.exe -m script.NRD.generate_data --subsets --generate `
  --data-dir data/NRD/data/m3_t2p5e-3 --scales 0.25 0.5 1 2
```

`--subsets` 默认就是这四档，默认输出到源数据目录下的 `subsets/`；可用 `--output-dir` 指定新的划分目录。再次运行会校验并复用已完成文件，配置或文件冲突时停止。划分保持原始顺序，仅将物理参数场和状态从 `float64` 转为训练使用的 `float32`，不做归一化、不添加噪声、不重新求解 PDE。训练时各模型再按本臂实际训练数据计算归一化。

在 Python 中等价调用：

```python
from script.NRD.data_utility import build_subsets, load_subset_arrays

build_subsets("data/NRD/data/m3_t2p5e-3", scales=(0.25, 0.5, 1, 2))
a, u = load_subset_arrays("data/NRD/data/m3_t2p5e-3/subsets", 1, "diol", "train")
# a.shape == u.shape == (1024, 3, 65, 65)
```

此次修改改变训练端点构造和时间，旧训练标签、旧子集及旧模型不能复用为新结果。保留旧随机流并增加第三创新流，同时保持四档前缀规则和验证/测试设置不变。历史协议及源码哈希按生成时记录保留；新任务只恢复同一新 cohort 内、协议一致的已提交分片或 epoch。

### 数据与划分存放位置

所有原始三点文件存于 `data/NRD/data/m3_t2p5e-3/`：

| 用途 | 原始文件位置 | 内容 |
| --- | --- | --- |
| 训练池 | `data/NRD/data/m3_t2p5e-3/train/*.npz` | 192 个分片，共 24,576 组三点 |
| 公共验证集 | `data/NRD/data/m3_t2p5e-3/validation/*.npz` | 4 个分片，共 512 组三点 |
| 公共测试集 | `data/NRD/data/m3_t2p5e-3/test/00000000-00000064.npz` | 64 组中心对称三点 |

训练分片额外保存 `base_log_diffusivity`，形状为 `(组数,65,65)`，以及 `innovations`，形状为 `(组数,3,65,65)`；这两项仅用于重建和核验。`state` 的三个通道只对应邻点 1、2、3，不包含 base 状态。

分片文件名为 `起始ID-结束ID.npz`，例如 `train/00000000-00000128.npz` 包含 ID `0–127`，右端不包含。每个分片保存 `log_diffusivity`、`state`、`ids` 等数组；参数与状态的形状均为 `(组数,3,65,65)`，原始精度为 `float64`。[triples_manifest.json](../../data/NRD/data/m3_t2p5e-3/triples_manifest.json) 记录各 split、ID 范围、分片路径及哈希；`triples_protocol.json` 和 `triples_config.input.json` 保存生成协议与配置。

**划分后的文件存于 `data/NRD/data/m3_t2p5e-3/subsets/x{0.25,0.5,1,2}/{diol,output}/`**，每个规模的两种方法各有一套文件：

```text
data/NRD/data/m3_t2p5e-3/subsets/
├── subset_plan.json
├── x0.25/
├── x0.5/
├── x1/
│   ├── diol/
│   │   ├── train.npz
│   │   ├── validation.npz
│   │   ├── test.npz
│   │   └── config.json
│   └── output/
│       ├── train.npz
│       ├── validation.npz
│       ├── test.npz
│       └── config.json
└── x2/
```

四个规模的内部结构相同。每个 NPZ 保存 `log_diffusivity`、`state` 和 `ids`；`ids` 是对应源 split 中从零开始的组编号。两种物理场数组为 `float32`，形状如下：

| 文件 | DIOL | Output |
| --- | --- | --- |
| `train.npz` | `(N,3,65,65)`，前 `N` 组三点 | `(3N,65,65)`，前 `3N` 组的第一个邻点 |
| `validation.npz` | `(512,3,65,65)` | 同一份验证数据，文件内容完全相同 |
| `test.npz` | `(64,3,65,65)` | 同一份测试数据，文件内容完全相同 |

例如 `subsets/x1/diol/train.npz` 包含 ID `0–1023` 的完整三点，`subsets/x1/output/train.npz` 包含 ID `0–3071` 各组的第一个邻点。前者 `log_diffusivity[:,0]` 与后者 `log_diffusivity[:1024]` 逐项相同，`state` 也相同。所有目录中的 `validation.npz` 和 `test.npz` 分别保持字节一致。

每组 `config.json` 记录规模、方法、训练样本数、标签数、公共验证/测试数量、数据精度及来源配置。根目录的 [subset_plan.json](../../data/NRD/data/m3_t2p5e-3/subsets/subset_plan.json) 记录来源协议与分片哈希、各组文件哈希、样本顺序、共享第一个邻点检查和四档嵌套检查。训练通过这些记录认证数据，再直接读取对应 NPZ；已有 `training_cache/` 不再是正式训练的数据入口。模型及其训练协议保存到 `data/NRD/data/m3_t2p5e-3/training/x{scale}/{diol,output}/seed{seed}/`。

## 2. 训练两种 FNO

训练代码只保留两个文件，与 NACA 使用相同的命令形式：

| 文件 | 职责 |
| --- | --- |
| [train_fno.py](train_fno.py) | 命令行入口，选择规模、方法和种子，按顺序运行模型并记录整体进度。 |
| [train_utility.py](train_utility.py) | 物理单位下的 FNO 映射、相对 FE L² 损失、训练与验证循环、选模、测试和断点恢复。 |

先完成第 1 节的数据划分。默认配置 [training_nrd_subsets.json](configs/training_nrd_subsets.json) 包含 **x0.25、x0.5、x1、x2** 四档；其中 `training_dataset_contract` 要求三邻点无 base 的训练构造及 `train/validation/test` 时间 `0.0025/0.00125/0.005`，并绑定 FNO 取各独立组第一个邻点。训练直接读取 `data/NRD/data/m3_t2p5e-3/subsets/x{scale}/{arm}/` 中的 `train.npz`、`validation.npz` 和 `test.npz`，并核对 `config.json` 与 `subset_plan.json`。数据缺失或哈希校验失败时停止。

如果只试 x1 的各一个模型，`diol` 对应 DIOL-FNO，`output` 对应仅使用输出损失的 FNO：

```powershell
.\.venv\Scripts\python.exe -m script.NRD.train_fno --data-dir data/NRD/data/m3_t2p5e-3 --scale 1 --arm diol --seed 20260920 --device cuda
.\.venv\Scripts\python.exe -m script.NRD.train_fno --data-dir data/NRD/data/m3_t2p5e-3 --scale 1 --arm output --seed 20260920 --device cuda
```

完整实验直接串行运行全部 **4 规模 × 2 方法 × 5 种子，共 40 个模型**；无需先执行上面两条示例：

```powershell
.\.venv\Scripts\python.exe -m script.NRD.train_fno --data-dir data/NRD/data/m3_t2p5e-3 --all --device cuda
```

当前工作区共用上一级 `DINO/.venv`，将以上命令的 `.\.venv` 替换为 `..\.venv` 即可。`--data-dir` 默认是新的 `data/NRD/data/m3_t2p5e-3`，未指定 `--output-root` 时输出跟随所选数据目录的 `training/`。`--all` 会补齐未指定的选择项，例如 `--all --scale 1` 只运行 x1 的 10 个模型。任一命令加 `--dry-run` 可查看模型列表和输入、输出路径，不执行训练。

当前协议按用户要求沿用 NACA 的损失组织、网络规模和训练设置，将其中相对 `L1` 换成相对有限元 `L2`。两臂共用二维 FNO：4 个 Fourier 层、64 通道、每轴 32 个 Fourier 模式、每轴 padding 16、投影层宽度 128，并加入坐标通道。输入为完整参数场，输出为完整状态场；反归一化后的状态边界再次强制为零，参数边界保持原值。

每个规模和每个臂仅从**自身实际使用的训练输入与标签**计算四个标量：输入/输出的均值与总体标准差，标准差下限为 `1e-6`。验证、测试和训练预算外的标签不参与统计。两臂不共享输出能量归一化；输入缩放、输出反缩放与零边界投影均包含在物理代理映射 `Gθ` 内，JVP 对这个完整映射求导。

固定三角网格采用一致 P1 质量矩阵 `M_u`，定义

\[
\|v\|_{L^2,h}=\sqrt{v^TM_uv},\qquad
\mathcal E(v,w)=\frac{\|v-w\|_{L^2,h}}{\max(\|w\|_{L^2,h},\epsilon)}.
\]

`epsilon` 为当前浮点精度的机器 epsilon。每个点或每条边使用自己的目标范数作分母，再对比值取平均；**不是相对误差平方、总能量比值或共享 `S_N` 归一化**。输出空间为 `L²(Ω)`，不在范数中加入空间梯度。理论中的输入 Gaussian Sobolev 范数是另一概念。

对训练组三个邻点 `(a₁,a₂,a₃)` 及状态 `(u₁,u₂,u₃)`，取全部三条邻点边 `E={(1,2),(1,3),(2,3)}`，定义

\[
m_{i,jk}=\frac{a_{i,j}+a_{i,k}}2,\qquad
d_{i,jk}=a_{i,k}-a_{i,j},\qquad
\Delta u_{i,jk}=u_{i,k}-u_{i,j}.
\]

DIOL-FNO 的损失为

\[
L_{out}=\frac1{3N}\sum_{i=1}^N\sum_{r=1}^3
\mathcal E(G_\theta(a_{i,r}),u_{i,r}),
\]
\[
L_{DF}=\frac1{3N}\sum_{i=1}^N\sum_{(j,k)\in E}
\mathcal E(DG_\theta(m_{i,jk})[d_{i,jk}],\Delta u_{i,jk}),
\qquad L=L_{out}+L_{DF}.
\]

因此导数权重固定为 `lambda_df=1`，方向使用实际邻点差，不单位化，也不替换成单个 OU innovation。FNO 的 `output` 臂仅在自己的 `3N` 个独立邻点上最小化相同的逐样本相对 output 损失。数组下标仍为 `0,1,2`，在新训练数据中分别对应数学上的邻点 `1,2,3`；验证数据的数组下标 `0` 仍对应验证中心。两个 split 都对各自存储的三端点取全部三条边。

训练组任意两邻点的协方差均为 `e^(-2t) C_h`，所以三条边共用自然尺度 `h=sqrt(2*(1-exp(-2*t)))`。当前损失使用未除以 `h` 的实际位移与输出差；若把 JVP 方向和目标同时除以 `h`，在分母保护未触发时，相对误差保持相同。这里不把未归一化的位移误称为 Gaussian 创新。

NRD 的 latent-to-observed 映射是线性的 `T(xi)=A⁻¹Lxi`。若邻点的白化坐标为 `eta_j,eta_k`，则

\[
T\!\left(\frac{\eta_j+\eta_k}{2}\right)
=\frac{a_j+a_k}{2},\qquad
DT\!\left(\frac{\eta_j+\eta_k}{2}\right)[\eta_k-\eta_j]
=T(\eta_k-\eta_j)=a_k-a_j.
\]

因此在这个 Gaussian NRD 问题中，经 `DT` 推送的 latent 方向与实际端点差完全相同，中点评价点也相同；继续使用 `diol` 与 `output` 两个臂即可，无需增加重复的 `DT` 对照臂。此等价性依赖本问题的线性 `T`，不扩展到一般非线性 transport。新邻点三点必须按第 1 节重新生成；中点和输出割线在训练时计算。

两臂均训练 **500 epochs**，使用 Adam，`max_lr=1e-3`、`weight_decay=1e-4`，OneCycleLR 的 `pct_start=0.2`、`div_factor=2`、`final_div_factor=100`，每个 optimizer step 更新学习率。DIOL-FNO batch 为 16 三点，FNO batch 为 48 独立邻点；x`s` 每臂每 epoch 有 `64*s` 次更新，**x0.25、x0.5、x1、x2 分别为 16、32、64、128 次**。五个种子为 `20260920–20260924`，配对网络初始权重；每档包含 10 个模型。训练使用 float32 并关闭 TF32；训练时间、显存及 JVP 开销单独报告。

每个 epoch 使用同一 512 组验证数据：FNO 验证 1536 个端点的 output；DIOL-FNO 验证端点 output 加全部三边的 derivative。各臂分别按自己的最小 validation total 保存 `best.pt`，平值保留较早 epoch。测试仅在训练完成后对 best checkpoint 评估，不参与选模。

模型输出到 `data/NRD/data/m3_t2p5e-3/training/x{scale}/{arm}/seed{seed}/`，其中 `{arm}` 为 `output` 或 `diol`。`protocol.json` 绑定配置、数据、归一化、代码和运行环境；`best.pt` 用于评估，`last.pt` 每 epoch 保存模型、Adam、OneCycle、随机数状态、历史及当前 best，`history.json` 保存曲线，`metrics.json` 保存进度和完成后的测试结果。

未完成模型从最后提交的 epoch 恢复，严格校验代码和协议。已完成模型在冻结协议、权重及历史校验通过，且实际规模、训练数据、归一化、网络、优化及运行环境一致时只读复用；允许源码整理或配置中待运行规模列表变化，不重写原协议、指标或权重。这里的复用仅限同一训练构造、时间和数据 cohort。历史 base 加两个邻点的模型不满足新协议，必须在新 cohort 上重新训练；不能把旧模型复制到新目录继续使用。


## 3. 评估测试误差

### 五个模型测试误差的均值与方差

比较训练方法时，先让每个网络独立覆盖所有测试输入，计算该网络的平均相对 FE L2 误差，再对同一规模、同一方法的五个网络作统计。设 `q_{m,i}` 为第 `m` 个网络在测试输入 `i` 上的状态或 JVP 预测，则

\[
e_m=\frac{1}{n}\sum_{i=1}^{n}
\frac{\|q_{m,i}-q_i^{ref}\|_{L^2,h}}
{\max(\|q_i^{ref}\|_{L^2,h},\epsilon)},\qquad
\mu_e=\frac15\sum_{m=1}^{5}e_m,\qquad
s_e^2=\frac14\sum_{m=1}^{5}(e_m-\mu_e)^2.
\]

状态误差使用全部 **192 个测试端点**，JVP 误差使用 **64 个中心输入**。统计单位是网络：每组得到五个 `e_m`，并报告均值、样本方差（`ddof=1`）和标准差。作图使用均值曲线与 `±s_e` 误差条；均值、方差和标准差同时保存到 CSV，不除以 `sqrt(5)`。

每个已完成模型的 `training/x{scale}/{arm}/seed{seed}/metrics.json` 中，`test.state_sample_relative_l2_mean` 和 `test.jvp_sample_relative_l2_mean` 就是这两个 `e_m`。`evaluate_ensembles.py` 的 `member_test_error_statistics` 读取并认证这些记录后汇总，第 5 节的 `--test-errors` 调用它作图。同一新 cohort 内已有完成记录无需再次训练或推理；历史 cohort 的误差不能混入这次统计。

### 五成员均值预测与预测分歧（辅助指标）

评估代码集中在 [evaluate_ensembles.py](evaluate_ensembles.py)。完成第 2 节的 40 个模型后运行：

```powershell
.\.venv\Scripts\python.exe -m script.NRD.evaluate_ensembles --data-dir data/NRD/data/m3_t2p5e-3 --device cuda
```

当前工作区共用上一级 `DINO/.venv`，将 `.\.venv` 替换为 `..\.venv`。评估器读取 x0.25、x0.5、x1、x2 的八组测试子集和 **40 个 `best.pt`**，要求八组 `test.npz` 的文件哈希一致，并核对训练子集、配置、训练协议与权重的哈希及对应关系。各模型必须完成 500 epochs；默认输出为 **`data/NRD/data/m3_t2p5e-3/ensemble_metrics_x0.25_x0.5_x1_x2.json`**。评估只读取已有数据和模型，不调用 PDE 求解器。

评估必须读取新 cohort 的数据、子集与权重。旧模型的兼容认证仅供显式访问历史 cohort 时使用；它不会将旧 base 加两邻点的训练数据认证为当前三邻点训练数据，也不改写旧 checkpoint 的来源记录。

每个规模、每种方法分别组成五成员 ensemble。对同一个输入，先在物理单位下计算均值预测，再计算相对误差。报告每组只保存以下两类指标：

| 字段 | 内容 |
| --- | --- |
| `test_metrics` | 五成员**均值预测**的逐样本相对 FE L2 误差，再对测试样本取平均。 |
| `test_member_prediction_std` | 同一测试输入上五成员的**预测分歧**，先计算逐节点样本标准差，再作相对 FE L2 归一化并平均。 |

两类字段均包含 `state_sample_relative_l2_mean` 和 `jvp_sample_relative_l2_mean`，分别表示状态场和方向导数。状态指标覆盖 64 个测试三点的全部 **192 个输入**；JVP 指标覆盖 **64 个中心输入**。对每个测试三点，方向和参考差商固定为

\[
v=\frac{a_+-a_-}{\beta_{test}},\qquad
q^{ref}=\frac{u_+-u_-}{\beta_{test}},\qquad
\beta_{test}=\sqrt{1-e^{-2t_{test}}},\quad t_{test}=0.005.
\]

状态预测取 `q_m=G_m(a)`、参考取相应 PDE 状态；JVP 预测取 `q_m=DG_m(a_0)[v]`、参考取上述中心差商。令

\[
\bar q=\frac15\sum_{m=1}^5q_m,\qquad
s_q(x)=\sqrt{\frac{\sum_{m=1}^5(q_m(x)-\bar q(x))^2}{4}}.
\]

使用第 2 节相同的一致 P1 质量矩阵范数，两项指标分别为

\[
E=\frac1{n}\sum_{i=1}^{n}
\frac{\|\bar q_i-q_i^{ref}\|_{L^2,h}}
{\max(\|q_i^{ref}\|_{L^2,h},\epsilon)},\qquad
S=\frac1{n}\sum_{i=1}^{n}
\frac{\|s_{q_i}\|_{L^2,h}}
{\max(\|q_i^{ref}\|_{L^2,h},\epsilon)}.
\]

`epsilon` 为当前浮点精度的机器 epsilon。样本标准差使用分母 **4**，**不再除以 √5**。分歧不是五个单模型误差的标准差，也不是校准置信区间。JSON 保存比例值；作图步骤的 `accuracy.csv` 将误差和分歧都转为百分数，列为 `state_l2_percent`、`jvp_l2_percent`、`state_prediction_std_percent` 和 `jvp_prediction_std_percent`。

测试集不用于选训练轮数、调整超参数或选择 MAP 候选。JVP 参考是测试三点的中心差商；较小的状态预测误差本身不能保证 MAP 优化更准确。只评估部分规模时可使用 `--scales 1` 等参数，其报告单独保存为 `ensemble_metrics_x1.json`。


## 4. 反问题优化

优化相关实现统一放在 [optimize_risk.py](optimize_risk.py)：PDE-MAP 参考、代理 MAP 目标、Newton-CG、八初值搜索、候选冻结与事后 PDE 验证。入口分为 `reference`、`search` 和 `verify`；`search` / `verify` 直接求解标准 MAP，`--output-root` 指定独立结果目录，无需风险系数参数。

完整参数场有 **4225 个 P1 节点自由度**。优化变量为白化坐标 `xi`，参数场由 `a=A⁻¹L xi` 得到；不施加额外 box bounds。100 个固定观测位置取两个方向的 `linspace(0.1,0.9,10)`，用同一个 P1 插值矩阵 `H_h` 读取状态。观测固定为 `y=H_hF_h(a_true)+gamma*epsilon`，其中 `epsilon~N(0,I)`、`gamma=0.01 max|H_hF_h(a_true)|`，后续搜索不重新生成噪声。

令五个成员在物理单位下的预测为 `G_m(a)`，其均值为 `Ḡ(a)=(1/5)∑G_m(a)`。代理 MAP 目标为

\[
J_{\mathrm{MAP}}(\xi;y)=
\frac{\|H_h\overline G(A^{-1}L\xi)-y\|_2^2}{2\gamma^2}
+\frac12\|\xi\|_2^2.
\]

**优化目标为五成员均值状态的观测 misfit 加 Gaussian 先验项。** 真实 PDE-MAP 参考将上式中的 `Ḡ` 替换为离散 PDE 解算子 `F_h`。FNO 与 DIOL-FNO 共用观测、先验和优化预算；第 3 节的成员预测分歧仅作为评估指标，不加入优化目标。

每个规模的 FNO、DIOL-FNO 各从与 PDE-MAP 参考相同的 **8 个固定初值**开始：第 0 个为全零 `xi`，其余 7 个为配置种子和 `start_stream=42` 决定的独立 standard-normal 样本。

**PDE-MAP、FNO-MAP 和 DIOL-FNO-MAP 使用同一个 `minimize_newton_cg` 优化器，并共用优化设置。** 计算使用 float64，每个起点默认 `maxiter=300`、`gtol=1e-6`，以白化参数梯度的无穷范数不超过 `gtol` 为停止条件。三者的前 5 次迭代均使用 Gauss–Newton 近似，随后使用完整 Hessian-vector product；内部 CG 最多 100 步，遇到非正曲率时截断。Armijo 系数为 `1e-4`，回溯每次将步长乘以 `0.5`，最多回溯 40 次。这些优化设置沿用原有 NRD 协议；新训练 cohort 的代理 MAP 结果需在新模型完成后重新计算。

二者共用优化器，但前向映射及其导数的计算方式不同：PDE-MAP 通过离散 PDE 的切线、伴随及增量方程计算梯度和 Hessian-vector product；代理 MAP 通过神经网络自动微分计算它们。Gauss–Newton 都省略观测残差加权的前向映射二阶导数项，初始阶段的 Hessian 为 `JᵀJ/gamma² + I`（`J` 为观测对 `xi` 的 Jacobian）；之后恢复这些二阶项。这个切换用于先获得较稳健的下降方向，再使用完整曲率求精。

`fem_solver.py` 的 Newton 则解决固定参数 `a` 下的非线性状态方程，未知量是 `u`；其每一步线性方程由稀疏 LU 直接求解。它是 PDE-MAP 每次目标求值内部的状态求解器，与以 `xi` 为未知量的 MAP 优化分属两个层次。PDE-MAP 的外层同样使用上述 Newton-CG。

在收敛终点中按**代理 MAP 目标**选最小者；若无收敛终点，则保留有限终点中的最小者并明确标记未收敛；所有起点均失败时记录未找到候选。选中终点、所有搜索记录、观测、初值及输入权重哈希先冻结，真实 PDE 验证不参与选点。

### PDE-MAP 参考

首次运行先求解或复用真实 PDE 的八初值 MAP 参考：

```powershell
.\.venv\Scripts\python.exe -m script.NRD.optimize_risk reference `
  --data-dir data/NRD/data/m3_t2p5e-3 `
  --output-root data/NRD/data/m3_t2p5e-3/optimize_risk_newton_cg_8starts
```

`reference` 使用固定真值圆弧 `−4`、方块 `+2`、背景 `−2`，仅生成或复用该反问题的带噪观测，不生成训练集。配置优先读取所选数据目录已保存的 `config.input.json` 或 `triples_config.input.json`，尚未保存时使用新的 `nrd_triples.json`；物理问题及观测设置不变。结果默认保存在 `data/NRD/data/m3_t2p5e-3/optimize_risk_newton_cg_8starts/`，包含 `protocol.json`、`observations.npz/json`、`initial_points.npz/json`、八个起点记录、`map.npz` 和 `report.json`。已有完成参考通过校验后只读复用，源码整理不改写历史来源哈希。PDE 求解失败的试探步由线搜索拒绝并回溯。

### 代理 MAP 搜索与 PDE 验证

下面对四档规模的两种方法运行完整搜索，共 8 组 ensemble、64 个固定初值任务。先做 **纯代理搜索**，每种方法每个规模 8 个初值；`search` 不调用 PDE，也不查询最近训练样本。选定范围的两种方法全部完成并冻结后，再运行 `verify`。以下命令读取新 cohort 的模型并写入其独立结果目录；仅当该新目录已有协议一致的完成结果时才复用：

```powershell
.\.venv\Scripts\python.exe -m script.NRD.optimize_risk search `
  --data-dir data/NRD/data/m3_t2p5e-3 `
  --reference-dir data/NRD/data/m3_t2p5e-3/optimize_risk_newton_cg_8starts `
  --scales 0.25 0.5 1 2 --device cuda `
  --output-root data/NRD/data/m3_t2p5e-3/optimization_map_x0.25_x0.5_x1_x2_8starts
.\.venv\Scripts\python.exe -m script.NRD.optimize_risk verify `
  --output-root data/NRD/data/m3_t2p5e-3/optimization_map_x0.25_x0.5_x1_x2_8starts
```

当前工作区共用上一级 `DINO/.venv`，将命令中的 `.\.venv` 替换为 `..\.venv`。不指定 `--scales` 时也搜索完整四档，默认结果目录为 `data/NRD/data/m3_t2p5e-3/optimization_map_x0.25_x0.5_x1_x2_8starts/`。只运行 x1 时同时使用 `--scales 1` 与独立目录 `--output-root data/NRD/data/m3_t2p5e-3/optimization_map_x1_8starts`，后续成员预测与作图也必须选择对应规模及目录。已有标准 MAP 结果通过校验后复用，不重写其历史协议或权重来源。

`search` 保存逐组八初值记录和全局 `all_candidates_frozen.json`；`verify` 每组只对**已冻结选中的一个候选**作真实 PDE 验证，结果存于 `true_validation/report.json`。PDE 失败保持失败，不替换候选。未完成搜索须使用完全一致的代码和协议恢复；修改优化设置须使用新的结果目录。

FNO 与 DIOL-FNO 的主要比较指标是相对于**同一个 PDE-MAP 参考**的参数场相对 FE L2 误差，以及真实 PDE MAP 目标的有符号差值。第 5 节的 `--comparison` 读取冻结验证报告，导出比较表与图。八初值的最优候选不是全局最优证明。

### 在 ensemble 最优输入处保存五个成员预测

对每组已选中的 ensemble MAP 参数场 `a*`，分别重新计算 `u_m=G_m(a*)` 和观测预测 `q_m=H_h u_m`。五个网络使用**同一个输入参数场**；这些数组用于查看成员预测差异，不是五次独立反演得到的参数场。已完成 `search` 和 `verify` 后运行：

```powershell
.\.venv\Scripts\python.exe -m script.NRD.optimize_risk predict-members `
  --results-dirs data/NRD/data/m3_t2p5e-3/optimization_map_x0.25_x0.5_x1_x2_8starts `
  --output-root data/NRD/data/m3_t2p5e-3/member_predictions_at_ensemble_map_x0.25_x0.5_x1_x2 --device cuda
```

本工作区将 `.\.venv` 替换为 `..\.venv`。`--results-dirs` 可只指定一个结果目录，也可指定包含多个规模的完整冻结结果目录。命令校验选中候选、训练权重和已有同输入 PDE 验证，再在物理单位下计算预测；四个规模、两种方法共 **40 次网络前向计算**，不重新优化、不求解 PDE，也不重新选择候选。均值预测须与原 `map.npz` 中保存的预测一致。已完整保存的组经认证后复用，输入或文件冲突时停止。

结果独立保存在 `data/NRD/data/m3_t2p5e-3/member_predictions_at_ensemble_map_x0.25_x0.5_x1_x2/x{scale}/{output,diol}/`。`predictions.npz` 包含五个固定种子的 `member_states`（`5×65×65`）、`member_observations`（`5×100`）、均值、逐点样本方差与标准差，以及输入、观测坐标、带噪观测和**同一输入处**已有的 PDE 状态；`metrics.json` 保存每个成员相对均值和同输入 PDE 解的误差。根目录的协议和报告记录来源及文件哈希。

逐点标准差按

\[
s_u(x)=\sqrt{\frac14\sum_{m=1}^{5}(u_m(x)-\bar u(x))^2},
\qquad s_q(j)=\sqrt{\frac14\sum_{m=1}^{5}(q_m(j)-\bar q(j))^2}
\]

计算，不除以 `sqrt(5)`。观测先对每个成员应用 `H_h`，再计算标准差，不能用 `H_h s_u` 替代。汇总分歧分别为 `||s_u||_M/||u_PDE(a*)||_M` 和 `||s_q||_2/||H_h u_PDE(a*)||_2`，与第 3 节的预测分歧口径一致。这里是固定输入处的网络预测分歧，不是后验方差、八初值之间的方差，也不是五个单网络反演误差的方差。



## 5. 作图

### 问题设置展示图
使用 [plot_results.py](plot_results.py) 绘制与参考论文 v2 Figure 3 类似的三联图，依次为 **Source Term**、**Log-Diffusivity Field (Input)** 和 **PDE Solution with Observations**。脚本从 Gaussian prior 随机采样一个参数场，求解一次 PDE，并在状态图上标出 100 个观测位置。

在仓库根目录 `Derivative-Informed-Operator-Learning` 执行：

```powershell
.\.venv\Scripts\python.exe -m script.NRD.plot_results --visualization_sample
```

本工作区使用上一级共享环境 `DINO/.venv` 时，命令为：

```powershell
..\.venv\Scripts\python.exe -m script.NRD.plot_results --visualization_sample
```

默认使用配置中的种子 `20261004`、独立随机 stream `50` 和样本编号 `0`。加上 `--seed` 可以换一个可复现的随机样本，例如：

```powershell
..\.venv\Scripts\python.exe -m script.NRD.plot_results --visualization_sample --seed 123
```

输出默认保存在 `data/NRD/data/m3_t2p5e-3/figures/`：

- `NDR_visualization_sample.png`：三联图位图。
- `NDR_visualization_sample.svg`：三联图矢量文件。
- `NDR_visualization_sample.json`：采样种子、配置、观测位置和求解信息。

可用 `--output-dir` 指定输出目录，或用 `--dpi` 调整 PNG 分辨率。再次运行会更新同名文件。此命令只做一次 forward，不生成训练集；图中的输入是随机 prior 样本，不是固定的圆弧/方块反演真值。





### 神经算子误差展示图

绘制 x0.25、x0.5、x1、x2 的**五个网络测试误差的均值、样本方差和标准差**，使用第 3 节的 `e_m`、`mu_e`、`s_e²` 定义。横坐标为训练标签数 **768、1,536、3,072、6,144**；每张图包含状态场和 JVP 两个面板，分别比较 FNO 与 DIOL-FNO。

在仓库根目录使用共享 Python 环境运行：

```powershell
# 读取并核验已有 40 个模型的测试误差，汇总后作图；无需 GPU
..\.venv\Scripts\python.exe -m script.NRD.plot_results --test-errors `
  --data-dir data/NRD/data/m3_t2p5e-3 `
  --scales 0.25 0.5 1 2 `
  --ensemble-metrics data/NRD/data/m3_t2p5e-3/ensemble_metrics_x0.25_x0.5_x1_x2.json `
  --output-dir data/NRD/data/m3_t2p5e-3/figures/
```

此命令从 `ensemble_metrics_x0.25_x0.5_x1_x2.json` 获取已经认证的模型清单，再读取各模型的 `metrics.json`，核对来源哈希、完成状态、训练种子和测试数量。计算使用各模型独立测试的误差，不使用报告中的 ensemble 均值预测误差或逐点预测分歧；不重新训练、推理、优化或求解 PDE。测试记录对应各模型的 best checkpoint，所以曲线横坐标是标签预算，不是 epoch。

上述手动命令显式指定图目录，输出位于 `data/NRD/data/m3_t2p5e-3/figures/`。若使用 `run_experiment` 串联完整四档流程，则其图目录为 `data/NRD/data/m3_t2p5e-3/figures/x0.25_x0.5_x1_x2/`：

| 文件 | 内容 |
| --- | --- |
| `NRD_test_error_mean_std.png` | 五个网络测试误差的均值曲线与样本标准差误差条；状态与 JVP 各一个面板。 |
| `NRD_test_error_statistics.csv` | 八组的均值、样本方差、样本标准差；保留原比例值及百分比单位转换。 |

均值图显示 `100*mu_e`，单位为 **%**；误差条长度为 `100*s_e`，单位为**百分点**。CSV 中方差的百分比单位转换为 `10000*s_e²`，单位为 **(百分点)²**。误差条描述五个训练种子之间的分散程度，不是标准误或置信区间。任何组缺少成员或记录不一致时停止，不能用不足五个模型的统计替代。


### 神经算子反演


一次运行用 x2 的 ensemble-MAP 结果绘制四联图，并将 **x0.25、x0.5、x1、x2** 的两种方法汇总到两个 CSV。四联图依次为**真值参数场、PDE-MAP 参考场、FNO ensemble-MAP 参数场、DIOL-FNO ensemble-MAP 参数场**。后两个面板使用第 4 节已选中的反演解 `a(xi*)`：在每个待优化输入上先平均五个网络的状态预测，再计算负对数后验并优化；不对五个独立反演场取平均。

在仓库根目录使用共享 Python 环境运行：

```powershell
..\.venv\Scripts\python.exe -m script.NRD.plot_results --inversion `
  --data-dir data/NRD/data/m3_t2p5e-3 `
  --scale 2 `
  --surrogate-results-dir data/NRD/data/m3_t2p5e-3/optimization_map_x0.25_x0.5_x1_x2_8starts `
  --member-predictions-dir data/NRD/data/m3_t2p5e-3/member_predictions_at_ensemble_map_x0.25_x0.5_x1_x2 `
  --results-dir data/NRD/data/m3_t2p5e-3/optimize_risk_newton_cg_8starts `
  --output-dir data/NRD/data/m3_t2p5e-3/figures/
```

`--scale 2` 选择四联图的规模；CSV 默认汇总四个规模。脚本从 `--member-predictions-dir` 的已认证来源清单找到各规模的冻结 ensemble 解和同输入 PDE 验证，并核对 `--surrogate-results-dir` 包含图中的 x2 结果并属于同一四档 cohort。每个规模、每种方法计算一个参数场的相对 FE L2 误差，使用有限元质量矩阵 `M`：

\[
e_a=\frac{\|a(\xi^*)-a_{\mathrm{PDE\text{-}MAP}}\|_M}
{\|a_{\mathrm{PDE\text{-}MAP}}\|_M}.
\]

统一用以下负对数后验目标（省略与参数无关的归一化常数）：

\[
\Phi(v,\xi)=\frac{\|H_hv-y_{\mathrm{obs}}\|_2^2}{2\sigma^2}
+\frac12\|\xi\|_2^2,\qquad
\bar u(a)=\frac15\sum_{i=1}^5G_i(a).
\]

**每个数据量对应 5 个目标值**。记 `G(a)=u_PDE(a)` 为真实 PDE 求解器的状态解，`G_i(a)` 为第 `i` 个神经算子的预测；`a_FNO=a(xi_FNO*)` 和 `a_DIOL=a(xi_DIOL*)` 分别是两种方法选中的 ensemble-MAP 参数场：

| 目标值 | 计算方式 |
| --- | --- |
| FNO 平均预测目标 | `Phi(u_bar_FNO(a_FNO), xi_FNO*)` |
| FNO 同输入真实 PDE 目标 | `Phi(G(a_FNO), xi_FNO*)` |
| DIOL-FNO 平均预测目标 | `Phi(u_bar_DIOL(a_DIOL), xi_DIOL*)` |
| DIOL-FNO 同输入真实 PDE 目标 | `Phi(G(a_DIOL), xi_DIOL*)` |
| PDE-MAP 参考目标 | `Phi(G(a_ref), xi_ref)` |

旧 README 中的 x2 数值属于历史 base 加两个邻点的训练 cohort，不作为本次 M=3 的结果展示。新数值由以下新目录中的完整结果导出。

四个数据量共用同一个 PDE-MAP 参考值。输出直接存于 `data/NRD/data/m3_t2p5e-3/figures/`：

| 文件 | 内容 |
| --- | --- |
| `NRD_inversion_x2.png` | 四联图；后两个面板标注 Ensemble MAP；四个面板使用同一色阶，覆盖所有显示场的范围，并标出 `-4、-3、-2、-1、0、1、2` 刻度。 |
| `NRD_inversion_errors_x2.csv` | 四个规模 × 两种方法，共 8 行；记录规模、训练标签数、选中初值、收敛状态、参数场相对 FE L2 误差及其百分数。 |
| `NRD_inversion_objectives_x2.csv` | 1 行 PDE-MAP 参考、8 行平均预测目标、8 行同输入真实 PDE 目标，共 17 行；记录规模、方法、目标类型、分项、总值和相对参考的有符号差值。 |



`NRD_inversion_objectives_x2.csv`  使用长表：每个规模保存前 4 项（FNO 平均预测目标 `Phi(u_bar_FNO(a_FNO), xi_FNO*)` , FNO 同输入真实 PDE 目标 `Phi(G(a_FNO), xi_FNO*)`,
DIOL-FNO 平均预测目标  `Phi(u_bar_DIOL(a_DIOL), xi_DIOL*)` , DIOL-FNO 同输入真实 PDE 目标   `Phi(G(a_DIOL), xi_DIOL*)`）对应的观测误差项 (data misfit), 先验项 (prior penalty), 总目标值 (objective), 以及PDE的到的 PDE-MAP 参考值对应的总目标值。

每行都保存观测误差项、先验项、总目标值及其与 PDE-MAP 参考目标的有符号差值。每组的平均预测行和真实 PDE 行使用相同的 `xi*`、参数场和先验项，区别仅在状态预测。PDE-MAP 参考行使用参考解自己的参数场。目标表不再逐成员列出 `G_i` 的目标值。

真值只用于第一幅展示图；相对误差参考均为 PDE-MAP。此命令只读取并核验已有数组，不重新训练、推理、优化或求解 PDE。缺少任一请求规模、方法、成员预测或同输入 PDE 验证时停止，不用部分结果替代完整汇总。


以上命令无需增加参数即可汇总全部四个规模。文件名中的 `x2` 对应四联图的规模，两个 CSV 的内容包含全部四个规模；表内 `scale` 和 `arm` 区分每组。训练标签数依次为 **768、1,536、3,072、6,144**。CSV 的参数误差百分数为 `100*e_a`；目标值保留原尺度。输出直接更新上述同名文件，不创建新的结果子目录。
