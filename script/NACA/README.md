# NACA0012 跨声速翼型优化

学习从翼型表面几何 $g=(g_l,g_u)$ 到表面压力系数 $C_p$ 的映射 $\mathcal{G}\colon g\mapsto C_p$，利用代理模型 $\widetilde{\mathcal{G}}_\theta$ 优化翼型，再用 SU2 验证候选设计。正文中的 **DIOL-FNO** 对应使用精确传输导数 $D\mathcal{T}$ 的 `diol_dt`。补充材料中的 DIOL-FNO (no $D\mathcal{T}$) 对应使用弦方向的 `diol`。普通 FNO 对应 `output`。

以下 PowerShell 命令均在仓库根目录 `Derivative-Informed-Operator-Learning` 运行。


## 目录与命名

```text
data/NACA/data/
├── fno/
│   ├── train.npz                         # 24576 个 FNO 独立样本
│   ├── validation.npz                    # 1536 个 FNO 独立验证样本
│   ├── raw/train/                        # FNO 训练样本的 SU2 记录
│   ├── raw/validation/                   # FNO 验证样本的 SU2 记录
│   ├── subsets/x*/output/                # 四档 FNO 子集
│   └── training/x*/output/seed*/output/  # FNO 权重和指标
└── m3_t2p5e-3_val512_test512_d1e-3/
    ├── train.npz                         # 两种 DIOL 共用的训练三点
    ├── validation.npz                    # 两种 DIOL 共用的验证三点
    ├── test.npz                          # 三种方法共用的测试三点
    ├── shards/train_*/raw/train/         # DIOL 训练样本的 SU2 记录
    ├── raw/                              # DIOL 验证集和公共测试集的 SU2 记录
    ├── config.input.json
    ├── manifest.json
    ├── subsets/
    │   ├── subset_plan.json              # 两个训练池的统一划分清单
    │   └── x*/diol/
    ├── training/
    │   ├── x*/diol/seed*/diol/           # 无 DT
    │   └── x*/diol_dt/seed*/diol_dt/     # 有 DT
    ├── ensemble_metrics.json
    ├── reference_su2_8starts/            # 直接 SU2 参考
    ├── optimization_risk_8starts_3sigma/  # 代理搜索记录
    ├── selection_all_candidates_su2/      # 全部候选的真实验证及筛选报告
    ├── visualization_sample/             # 问题示意图流场缓存
    ├── optimization_visualization/        # 优化图流场缓存
    ├── figures/
    ├── experiment_status.json
    ├── pipeline/
    └── pipeline_logs/
```

上面的 `x*` 代表 `x1`、`x2`、`x4` 和 `x8`。

## 0. 环境


NRD 与 NACA 共用 [requirements.txt](../../requirements.txt)。仅在没有现成 Python 环境时执行以下命令，并根据设备安装支持 CUDA 的 PyTorch。

```powershell
python -m pip install -r requirements.txt
```

主实验使用 SU2 8.5.0 的 `SU2_DEF` 和 `SU2_CFD`。配置模板和网格来自 SU2 算例目录。以下变量对应本机路径，其他机器需要按安装位置调整。

```powershell
$D = 'data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3'
$su2 = @(
    '--su2-bin-dir', 'C:\Users\Public\SU2\v8.5.0-ad\bin',
    '--su2-template', '..\tools\su2-ad-source\TestCases\optimization_euler\steady_naca0012\inv_NACA0012_adv.cfg',
    '--su2-mesh', '..\tools\su2-ad-source\QuickStart\mesh_NACA0012_inv.su2'
)
```

## 1. 问题设置、数据生成与划分

### 1.1 翼型与训练样本

SU2 求解稳态无黏 Euler 方程，来流 Mach 数为 $0.8$，迎角为 $1.25^\circ$，弦长为 $c=1$。设 $s\in[0,1]$ 为归一化弦向坐标。以 NACA0012 为基准，上、下表面各用 19 个 Hicks–Henne 基函数 $b_i(s)$ 参数化。

```math
\begin{aligned}
g_u(s;\boldsymbol{\alpha}) &= g_u^{(0)}(s)+\sum_{i=1}^{19}\alpha_i^u b_i(s),\\
g_l(s;\boldsymbol{\alpha}) &= g_l^{(0)}(s)-\sum_{i=1}^{19}\alpha_i^l b_i(s).
\end{aligned}
```

设计向量按先下表面、后上表面的顺序排列。对 $z\sim\mathcal{N}(0,I_{38})$，逐分量应用标准正态分布函数 $\Phi_{\mathrm{std}}$，得到

```math
\boldsymbol{\alpha}(z)
=(\alpha_1^l,\ldots,\alpha_{19}^l,\alpha_1^u,\ldots,\alpha_{19}^u)^{\mathsf T}
=0.005\bigl(2\Phi_{\mathrm{std}}(z)-1\bigr).
```

训练范围为 $[-0.005,0.005]^{38}$。传输映射 $\mathcal{T}$ 将潜变量 $z$ 映射到对应的几何 $g$。用论文的输入和标签记号，$x=\mathcal{T}(z)=g$，$y=\mathcal{G}(g)=C_p$，其中 $C_p=(p-p_\infty)/(\rho_\infty\lvert\boldsymbol{v}_\infty\rvert^2/2)$。

两种 DIOL 共用 $N$ 组训练样本，每组有 $M=3$ 个 OU 邻点，$t=2.5\times10^{-3}$。第 $i$ 组的基点 $z^{(i)}$ 和扰动 $w^{(i,j)}$ 由 scrambled Sobol 点经标准正态分位数映射生成。令

```math
h_t=\sqrt{2(1-e^{-2t})},\qquad
z^{(i,j)}=e^{-t}z^{(i)}+\frac{h_t}{\sqrt{2}}w^{(i,j)},\qquad
j=1,\ldots,M.
```

每组仅在 $x^{(i,j)}=\mathcal{T}(z^{(i,j)})$ 上求解 SU2。共享基点 $z^{(i)}$ 不需要压力标签，也不参与归一化。训练归档的 `center/minus/plus` 对应三个邻点。测试归档的同名后缀分别表示测试中心和两个对称端点。普通 FNO 采用独立的 scrambled Sobol 设计。

主训练序列种子为 `20261025`，第二和第三个创新的种子为 `21261028`、`20261101`，FNO 序列种子为 `20261102`。最多尝试 16384 个 DIOL 候选组和 32768 个 FNO 候选点。若任一邻点几何无效、网格变形失败或残差超限，整组丢弃。普通 FNO 按单点筛选。

### 1.2 验证集与测试集

| 文件（相对于各自方法的目录） | 样本 | 合格压力标签数 |
|---|---|---:|
| DIOL 的 `train.npz` | 8192 组三邻点 | 24576 |
| FNO 的 `train.npz` | 24576 个独立点 | 24576 |
| DIOL 的 `validation.npz` | 512 组三邻点，$t=0.0025$ | 1536 |
| FNO 的 `validation.npz` | 1536 个独立点 | 1536 |
| 共享的 `test.npz` | 512 个中心及两侧扰动点 | 1536 |

共 53760 个合格标签，包含 49152 个训练标签和 4608 个验证、测试标签。失败或拒绝的求解另计。第二种 DIOL 复用同一批标签。

测试时，先用 $D\boldsymbol{\alpha}(z)$ 将潜空间的高斯方向映射到设计系数空间，再按欧氏范数归一化为 $v_\alpha$。令 $\boldsymbol{\alpha}_\pm=\boldsymbol{\alpha}\pm\frac{10^{-3}}{2}v_\alpha$，对应几何为 $g_\pm=g(\cdot;\boldsymbol{\alpha}_\pm)$。在中心 $g$ 处，代理的 JVP 使用几何方向 $v_g=D_{\boldsymbol{\alpha}}g(\cdot;\boldsymbol{\alpha})[v_\alpha]$。参考 JVP 用两端点在设计系数空间的实际距离作分母。

```math
D\mathcal{G}(g)[v_g]\approx
\frac{\mathcal{G}(g_+)-\mathcal{G}(g_-)}
{\lVert\boldsymbol{\alpha}_+-\boldsymbol{\alpha}_-\rVert_2}.
```

三种方法都在相同的 512 个中心评估 $C_p$、$C_d$、$C_l$ 和 JVP。

### 1.3 单独生成和划分

已运行完整流程时跳过这一步。分步实验需要先定义第 0 节的 `$su2`。将下列两条命令用于未生成数据的新环境，已有 `subsets/` 时直接复用。划分命令会拒绝覆盖已有目录。

```powershell
python -m script.NACA.generate_data @su2
python -m script.NACA.data_utility subsets
```

自定义实验需要给生成命令加 `--output-dir $D`，给划分命令加 `--data-root $D`。两种 DIOL 读取同一个 `diol/` 子集。FNO 读取 `output/` 子集。程序会自动选择相应验证文件，并核对各集合之间的设计参数是否重复。

| `--scale` | 每种 DIOL 的组数 $N$ | FNO 独立样本数 | 每个模型的训练标签数 $NM$ |
|---:|---:|---:|---:|
| 1 | 1024 | 3072 | 3072 |
| 2 | 2048 | 6144 | 6144 |
| 4 | 4096 | 12288 | 12288 |
| 8 | 8192 | 24576 | 24576 |

各规模按候选顺序取合格训练池的前缀。同一方法的小规模子集完全包含在大规模子集中。验证和测试标签不计入训练预算。

## 2. 训练三种模型

### 2.1 修正中点和训练损失

[transport.py](transport.py) 从训练样本中重建设计系数到离散几何的仿射映射，并检查秩和重建误差。与 $\boldsymbol{\alpha}(z)$ 复合后得到 $\mathcal{T}$。两种 DIOL 均使用 $y^{(i,j)}=\mathcal{G}(x^{(i,j)})$ 作为压力标签。

设 $\mathscr{E}_M=\lbrace(j,k):1\le j<k\le M\rbrace$，$K_M=M(M-1)/2$。对第 $i$ 组中的每一对 $(j,k)\in\mathscr{E}_M$，定义

```math
\begin{aligned}
q_t&=\sqrt{\frac{1+e^{-2t}}{2}},&
\hat z^{(i,j,k)}&=\frac{z^{(i,j)}+z^{(i,k)}}{2q_t},\\
u^{(i,j,k)}&=\frac{z^{(i,k)}-z^{(i,j)}}{h_t},&
\hat x^{(i,j,k)}&=\mathcal{T}(\hat z^{(i,j,k)}).
\end{aligned}
```

两种 DIOL 都在 $\hat x^{(i,j,k)}$ 处计算代理的 JVP。修正系数 $1/q_t$ 只作用于潜空间中点。正文使用 $v^{(i,j,k)}=D\mathcal{T}(\hat z^{(i,j,k)})[u^{(i,j,k)}]$，补充材料中的近似方法用两个端点的几何差除以 $h_t$ 近似这一切向量。

| 训练参数 | 方法 | 传给代理 JVP 的完整方向 $h_t v^{(i,j,k)}$ |
|---|---|---|
| `--arm output` | FNO | 仅拟合独立样本的压力，不使用 JVP |
| `--arm diol` | DIOL-FNO (no $D\mathcal{T}$) | $x^{(i,k)}-x^{(i,j)}$ |
| `--arm diol_dt` | DIOL-FNO | $D\mathcal{T}(\hat z^{(i,j,k)})[z^{(i,k)}-z^{(i,j)}]$ |

在几何 $g$ 上，用表面弧长积分权重 $w_j(g)$ 计算论文中的加权 $L^1$ 范数。对任意表面场 $p$ 和参考场 $y$，记 $E_g$ 为相应的相对误差，$\epsilon$ 为数值类型的机器精度。

```math
\lVert p\rVert_{1,w}\approx\sum_j w_j(g)\lvert p_j\rvert,\qquad
E_g(p,y)=\frac{\lVert p-y\rVert_{1,w}}{\max\{\lVert y\rVert_{1,w},\epsilon\}}.
```

实验采用论文相对损失的不平方版本，取 $\lambda=1$。令 $\Delta y^{(i,j,k)}=y^{(i,k)}-y^{(i,j)}$。约去公共尺度 $h_t$ 后，每组损失为

```math
\begin{aligned}
\ell^{(i)}_{t,M,\mathrm{rel}}(\theta;1,\epsilon)
={}&\frac{1}{M}\sum_{j=1}^{M}
E_{x^{(i,j)}}\bigl(\widetilde{\mathcal{G}}_\theta(x^{(i,j)}),y^{(i,j)}\bigr)\\
&+\frac{1}{K_M}\sum_{(j,k)\in\mathscr{E}_M}
E_{\hat x^{(i,j,k)}}\bigl(
D\widetilde{\mathcal{G}}_\theta(\hat x^{(i,j,k)})[h_t v^{(i,j,k)}],
\Delta y^{(i,j,k)}\bigr).
\end{aligned}
```

DIOL-FNO 对 $N$ 组损失取平均。训练只需 SU2 的压力标签。普通 FNO 仅计算独立样本的平均压力相对误差。

### 2.2 网络与训练设置

三种方法都使用 [FNO1d](../../src/fno1d.py)，包含 1074050 个可训练参数。

| 项目 | 设置 |
|---|---|
| 输入、输出 | 论文记 $g=(g_l,g_u)$。代码按 $(g_u,g_l,s)$ 排列输入通道，尺寸为 $3\times256$。输出按上、下表面排列 $C_p$，尺寸为 $2\times256$ |
| 网络 | 4 个 FNO 块，宽度 64，保留 32 个 Fourier 模态，右侧填充 16 个点，投影宽度 128 |
| 归一化 | 只用各自训练子集计算逐通道统计量 |
| 优化器 | Adam，权重衰减 $10^{-4}$，OneCycleLR 最大学习率 $10^{-3}$，`div_factor=2`、`final_div_factor=100`、`pct_start=0.2` |
| 批量与轮数 | 每批 48 个压力标签，即 16 个 DIOL 组或 48 个 FNO 单点，训练 500 个 epoch |
| 随机初始化 | 每档每种方法用 `20260920` 至 `20260924` 五个种子 |
| 模型选择 | 保存验证总损失最低的 `best.pt`。`last.pt` 用于恢复相同设置的训练 |

### 2.3 运行命令

```powershell
# 只列出全部 60 个模型及其权重路径
python -m script.NACA.train_fno --all --dry-run

# 训练全部方法，已有且校验一致的完整模型会被复用
python -m script.NACA.train_fno --all --device cuda

# 也可以只选一个方法，分别对应 20 个模型
python -m script.NACA.train_fno --all --arm output --device cuda
python -m script.NACA.train_fno --all --arm diol --device cuda
python -m script.NACA.train_fno --all --arm diol_dt --device cuda

# 单独训练一个有 DT 的模型
python -m script.NACA.train_fno --scale 1 --arm diol_dt --seed 20260920 --device cuda
```

选一种方式即可。`train_fno` 和 `evaluate_ensembles` 的 `--data-root` 指向 `"$D/subsets"`。划分、搜索、验证和作图的 `--data-root` 指向 `$D`。主实验可省略路径，程序自动定位同级 `fno/`。

## 3. 测试与集成评估

`--test-error` 从每个成员的 `metrics.json` 读取测试误差。先对 512 个中心逐样本计算相对误差并取均值，再对五个成员的结果取均值和样本标准差（`ddof=1`）。$C_p$ 和 JVP 用表面加权相对 $L^1$ 误差，$C_d$ 和 $C_l$ 用逐样本绝对相对误差。图中显示 $C_p$、$C_d$ 和 JVP。

集成评估先平均五个成员在物理单位下的预测，再计算误差。`ensemble_metrics.json` 中的 `test_metrics` 记录集成误差，`test_member_prediction_std` 记录相同输入上五个成员预测的分歧。后者与论文图上的单模型误差标准差含义不同。

```powershell
# 手动从零运行时，首次生成主评估文件
python -m script.NACA.evaluate_ensembles --device cuda

# 已完成的实验若需单独复查，另存评估结果
python -m script.NACA.evaluate_ensembles --scale 8 --arm diol_dt --device cuda --output data/NACA/checks/x8_diol_dt.json
```

完整流程已生成主评估文件。对于已完成的评估阶段，程序会保护 `ensemble_metrics.json`，避免局部评估覆盖完整的 12 组记录。

## 4. 翼型优化与 SU2 验证

### 4.1 直接 SU2 参考

直接优化独立于代理模型。计算需要 `SU2_CFD_AD.exe`、`SU2_DOT_AD.exe` 及 SU2 Python 包，可用 `--reference-su2-python` 指定 `SU2_PY` 的位置。已有 `reference_su2_8starts/` 完整结果时可直接画图。

```powershell
python -m script.NACA.optimize_risk --reference --reference-dry-run
python -m script.NACA.optimize_risk --reference
```

直接搜索分别使用半宽 0.0025 和 0.005 的参数区间，每个区间有 8 个初值。论文图只使用 `box_0.0025` 中通过 SU2 质量检查并满足真实约束的最低阻力设计。

### 4.2 代理模型优化

各方法在每档训练预算下使用五个独立训练的模型。对 $q\in\lbrace d,l,m_z\rbrace$，记第 $k$ 个模型预测的气动系数为 $C_q^{(k)}(\boldsymbol{\alpha})$。集成均值和样本标准差为

```math
\begin{aligned}
\overline C_q(\boldsymbol{\alpha})
&=\frac{1}{5}\sum_{k=1}^{5} C_q^{(k)}(\boldsymbol{\alpha}),\\
\sigma_q(\boldsymbol{\alpha})
&=\left[\frac{1}{4}\sum_{k=1}^{5}
\bigl(C_q^{(k)}(\boldsymbol{\alpha})-\overline C_q(\boldsymbol{\alpha})\bigr)^2\right]^{1/2}.
\end{aligned}
```

最大厚度为 $d_{\max}(\boldsymbol{\alpha})=\max_s\bigl(g_u(s;\boldsymbol{\alpha})-g_l(s;\boldsymbol{\alpha})\bigr)$。代理优化问题为

```math
\begin{aligned}
\min_{\boldsymbol{\alpha}\in[-0.0025,0.0025]^{38}}\quad
&\overline C_d(\boldsymbol{\alpha})+3\sigma_d(\boldsymbol{\alpha})\\
\text{subject to}\quad
&\overline C_l(\boldsymbol{\alpha})-3\sigma_l(\boldsymbol{\alpha})\geq0.327,\\
&\overline C_{m_z}(\boldsymbol{\alpha})-3\sigma_{m_z}(\boldsymbol{\alpha})\geq0,\\
&d_{\max}(\boldsymbol{\alpha})\geq0.12.
\end{aligned}
```

阻力目标除以固定尺度 0.02 改善数值条件。俯仰力矩参考点为四分之一弦长。每组从零向量和 7 个固定的 scrambled Sobol 点开始，用 SLSQP 搜索。代理搜索不调用 SU2。三倍标准差用于惩罚成员预测分歧，未经过置信度校准。

```powershell
python -m script.NACA.optimize_risk search --device cuda --dry-run
python -m script.NACA.optimize_risk search --device cuda
```

### 4.3 全部终点的真实验证

```powershell
# 首次验证或从已保存的进度继续
python -m script.NACA.verify_all_candidates

# 只核验已完成的全部候选，不调用 SU2
python -m script.NACA.verify_all_candidates --verify-only
```

冻结全部搜索结果后，对 12 组各 8 个终点共 96 个候选逐一验证，包括优化器未报告收敛或代理约束未通过的终点。真实约束为 $C_l\geq0.327$、$C_{m_z}\geq0$、$d_{\max}\geq0.12$，各约束裕量采用 $10^{-4}$ 容差。最大厚度由真实 SU2 表面坐标计算，上下表面各插值到 8192 个位置。

每组选出求解质量和真实约束均合格的最低阻力设计，阻力相同时按起点编号选择。没有可行终点则记录 `no_feasible_candidate`。进度和结果分别写入 `selection_all_candidates_su2/status.json` 和 `selection_all_candidates_su2/selection_report.json`。

## 5. 论文插图与训练数据基准

### 5.1 生成正文中的三张 NACA 图

已有主实验结果时，在仓库根目录分别运行下面三条命令。只重画一张图时，运行对应的一条即可。三条命令都不需要重新训练或做优化。

```powershell
# 翼型样本和压力场
python -m script.NACA.plot_results --visualization-sample

# 测试误差
python -m script.NACA.plot_results --test-error

# 优化结果
python -m script.NACA.plot_results --optimization
```

默认输出到 `$D/figures/`。可用 `--output-dir` 指定其他目录。三张 PNG 与 `Paper/figs/` 中的文件同名，绘图不会修改论文目录。

### 5.2 数据与核对方法

**翼型样本** `NACA_visualization_sample.png` 展示两个测试翼型的几何、表面 $C_p$ 和 SU2 压力场。脚本使用固定种子 `20261119` 抽样，样本行号和流场路径见 `NACA_visualization_sample.json`。

**测试误差** `NACA_test_error_mean_std.png` 展示 FNO 和 DIOL-FNO（`diol_dt`）的 $C_p$、$C_d$ 和 JVP 误差。`NACA_test_error_statistics.csv` 中的 `mean_percent` 和 `sample_std_percentage_points` 分别为五次训练的均值和样本标准差。完整实验还包含补充材料使用的 `diol` 行。

**优化结果** `NACA_optimization.png` 比较 `reference_su2_8starts/box_0.0025/` 的直接 SU2 优化和 `x8/diol_dt` 的代理优化。图中两个设计的系数见 `NACA_optimization_displayed_metrics.csv`。正文表格使用 `NACA_optimization_metrics.csv` 中 `output` 和 `diol_dt` 的 `su2_cd`、`su2_cl` 和 `su2_cmz` 列。

若 `$D/ensemble_metrics.json` 不存在，默认命令可读取 `$D/pipeline/paper/` 中的 `output` 和 `diol_dt` 结果。翼型样本和优化结果优先复用已验证的流场缓存，缺少匹配缓存时会调用 SU2。

### 5.3 可选核对正文中的训练集最低阻力

只画图时可跳过本节。以下命令只输出数值，不生成图片。

```powershell
python -m script.NACA.plot_results --optimization-data
```

脚本读取 `fno/raw/train/` 和 `$D/shards/train_*/raw/train/` 中已有的 SU2 记录，分别从 24576 个 FNO 独立样本和 24576 个 DIOL 邻点中筛选满足约束的最低阻力设计。两个 DIOL 变体共用同一训练集，只计一次。验证集和测试集不参与筛选。

正文中的训练集基准使用完整采样范围 $[-0.005,0.005]^{38}$。在 `$D/figures/NACA_optimization_data.csv` 中查看 `pool=All` 对应的 `drag`，即两个训练集合并后的最低可行阻力系数。对应的设计参数和原始文件路径见 `NACA_optimization_data.json`。
