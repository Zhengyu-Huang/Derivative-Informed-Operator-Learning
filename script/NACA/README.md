# NACA0012 跨声速翼型优化

学习从翼型表面几何 $g$ 到表面压力系数 $C_p$ 的映射，利用代理模型优化翼型，再用 SU2 验证候选设计。主实验比较三种方法。**论文图中 DIOL-FNO 使用有 $DT$ 的 `diol_dt`**，完整统计表同时保留无 $DT$ 的 `diol` 和普通 FNO。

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

SU2 求解稳态无黏 Euler 方程，来流 Mach 数为 0.8，迎角为 $1.25^\circ$，弦长为 1。以 NACA0012 为基准，在上下表面各用 19 个 Hicks–Henne 系数改变几何。38 维参数按下表面、上表面的顺序排列，每个系数的训练范围为 $[-0.005,0.005]$。

两种 DIOL 共用 $M=3$ 个 OU 邻点，$t=0.0025$。以 scrambled Sobol 点经正态分位数映射构造潜变量，令

$$
z_j=e^{-t}z_0+\sqrt{1-e^{-2t}}\,\varepsilon_j,\qquad
\alpha_j=0.005\,[2\Phi(z_j)-1],\quad j=1,2,3.
$$

每组仅在三个邻点求解 SU2。共享中心 $z_0$ 不需要压力标签，也不参与归一化。训练归档的 `center/minus/plus` 对应三个邻点。测试归档的同名后缀分别表示真实中心和两个对称端点。普通 FNO 采用独立的 scrambled Sobol 设计。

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

测试时使用正态分布函数映射的导数将潜变量方向变换到 38 维设计系数空间，按欧氏范数归一化为 $v$。两个端点为 $\alpha_\pm=\alpha\pm0.0005v$，间距为 $10^{-3}$。所有方法都在相同的 512 个中心评估 $C_p,C_D,C_L$ 和 JVP。两侧的压力标签用于构造中心差分参考值。

### 1.3 单独生成和划分

已运行完整流程时跳过这一步。分步实验需要先定义第 0 节的 `$su2`。将下列两条命令用于未生成数据的新环境，已有 `subsets/` 时直接复用。划分命令会拒绝覆盖已有目录。

```powershell
python -m script.NACA.generate_data @su2
python -m script.NACA.data_utility subsets
```

自定义实验需要给生成命令加 `--output-dir $D`，给划分命令加 `--data-root $D`。两种 DIOL 读取同一个 `diol/` 子集。FNO 读取 `output/` 子集。程序会自动选择相应验证文件，并核对各集合之间的设计参数是否重复。

| `--scale` | 每种 DIOL 的组数 | FNO 独立样本数 | 每个模型的训练标签数 |
|---:|---:|---:|---:|
| 1 | 1024 | 3072 | 3072 |
| 2 | 2048 | 6144 | 6144 |
| 4 | 4096 | 12288 | 12288 |
| 8 | 8192 | 24576 | 24576 |

各规模按候选顺序取合格训练池的前缀。同一方法的小规模子集完全包含在大规模子集中。验证和测试标签不计入训练预算。

## 2. 训练三种模型

### 2.1 修正中点和训练损失

设 $g_j=T(z_j)$ 为第 $j$ 个翼型，$Y_j$ 为 SU2 给出的表面压力系数。几何映射为 $T(z)=b+B\{0.005[2\Phi(z)-1]\}$，其中 $b$ 是零振幅的基准翼型，也是对称振幅分布下的平均几何。[transport.py](transport.py) 从训练参数和几何重建仿射映射，检查秩与重建误差，并解析计算 $DT$。

对三个邻点的每一对 $j<k$，记

$$
q_t=\sqrt{\frac{1+e^{-2t}}{2}},\qquad
z_{jk}^*=\frac{z_j+z_k}{2q_t},\qquad
\Delta Y_{jk}=Y_k-Y_j.
$$

| 训练参数 | 计算 JVP 的位置 $r_{jk}$ | 输入方向 $v_{jk}$ |
|---|---|---|
| `--arm output` | 普通 FNO，仅拟合独立样本的压力 | 不使用 JVP |
| `--arm diol` | $b+((g_j+g_k)/2-b)/q_t$ | $g_k-g_j$ |
| `--arm diol_dt` | $T(z_{jk}^*)$ | $DT(z_{jk}^*)[z_k-z_j]$ |

修正系数 $1/q_t$ 作用于中点。两种 DIOL 都使用完整的方向和压力差。设 $E_g(p,y)$ 为在几何 $g$ 上的表面加权相对 $L^1$ 误差，

$$
E_g(p,y)=
\frac{\sum_i w_i(g)\lvert p_i-y_i\rvert}
     {\max\{\sum_i w_i(g)\lvert y_i\rvert,\epsilon\}},
$$

其中 $w_i(g)$ 为表面弧长积分权重。DIOL 每组损失为

$$
\ell_\theta=
\frac13\sum_{j=1}^{3} E_{g_j}(G_\theta(g_j),Y_j)
+\frac13\sum_{j<k} E_{r_{jk}}
\bigl(DG_\theta(r_{jk})[v_{jk}],\Delta Y_{jk}\bigr).
$$

两项权重相同，均不平方。训练只需要 SU2 的压力标签。FNO 使用独立数据的平均压力相对误差。

### 2.2 网络与训练设置

三种方法都使用 [FNO1d](../../src/fno1d.py)，包含 1074050 个可训练参数。

| 项目 | 设置 |
|---|---|
| 输入、输出 | 输入 $3\times256$，含上下表面纵坐标和弦向坐标。输出 $2\times256$，含上下表面的 $C_p$ |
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

`--test-error` 从每个成员的 `metrics.json` 读取测试误差。先对 512 个中心逐样本计算相对误差并取均值，再对五个成员的结果取均值和样本标准差（`ddof=1`）。$C_p$ 和 JVP 用表面加权相对 $L^1$ 误差，$C_D$ 和 $C_L$ 用逐样本绝对相对误差。图中显示 $C_p$、$C_D$ 和 JVP。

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

每种方法和训练预算各组成一个五成员集成。记 $\overline C$ 和 $s(C)$ 为五个成员的均值与样本标准差。设计空间为 $[-0.0025,0.0025]^{38}$，优化问题为

$$
\begin{aligned}
\min_{\alpha}\quad &\overline C_D+3s(C_D),\\
\text{s.t.}\quad &\overline C_L-3s(C_L)\geq0.327,\\
&\overline C_{M_z}-3s(C_{M_z})\geq0,\\
&h_{\max}/c\geq0.12.
\end{aligned}
$$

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

冻结全部搜索结果后，对 12 组各 8 个终点共 96 个候选逐一验证，包括优化器未报告收敛或代理约束未通过的终点。真实约束为 $C_L\geq0.327$、$C_{M_z}\geq0$、$h_{\max}/c\geq0.12$，各约束裕量采用 $10^{-4}$ 容差。最大厚度由真实 SU2 表面坐标计算，上下表面各插值到 8192 个位置。

每组选出求解质量和真实约束均合格的最低阻力设计，阻力相同时按起点编号选择。没有可行终点则记录 `no_feasible_candidate`。进度和结果分别写入 `selection_all_candidates_su2/status.json` 和 `selection_all_candidates_su2/selection_report.json`。

## 5. 论文插图与训练数据基准

### 5.1 生成正文中的三张 NACA 图

已有主实验结果时，在仓库根目录分别运行下面三条命令。只重画一张图时，运行对应的一条即可。三条命令都不需要重新训练或做优化。

```powershell
# 图 4  两个测试翼型、表面压力系数和流场压力
python -m script.NACA.plot_results --visualization-sample

# 图 5  FNO 与 DIOL-FNO 的测试误差
python -m script.NACA.plot_results --test-error

# 图 6  直接 SU2 优化与 DIOL-FNO 优化得到的翼型和压力场
python -m script.NACA.plot_results --optimization
```

图片默认保存在 `data/NACA/data/m3_t2p5e-3_val512_test512_d1e-3/figures/`（即 `$D/figures/`）。如需保留现有图片，可在相应命令末尾加 `--output-dir data/NACA/checks/paper_figures`。

| 正文插图 | 脚本生成的 PNG | `ex_article.tex` 在 `Paper/figs/` 中引用的文件 |
|---|---|---|
| 图 4　翼型样本 | `NACA_visualization_sample.png` | `NACA_visualization_sample.png` |
| 图 5　测试误差 | `NACA_test_error_mean_std.png` | `NACA_test_error_mean_std_chord.png` |
| 图 6　优化结果 | `NACA_optimization.png` | `NACA_optimization_chord.png` |

**当前脚本中的 DIOL-FNO 使用有 $DT$ 的 `diol_dt` 模型。** 图 5 和图 6 的论文文件名沿用了旧的 `_chord` 后缀。绘图命令不会更新 `../Paper/figs/`。更新论文时，先按下节核对正文和表格中的数值，再将三张 PNG 按表格最后一列的文件名复制到该目录。

### 5.2 每张图使用的数据与核对方法

**图 4　翼型样本。** 脚本用固定随机种子 `20261119` 从 `$D/test.npz` 的 512 个测试中心中抽取两个翼型。上排展示几何和表面 $C_p$，其中实线对应上表面，虚线对应下表面。下排展示两个翼型的 SU2 压力场，共用同一色标。可在 `NACA_visualization_sample.json` 中查看样本行号和流场文件路径。

**图 5　测试误差。** 脚本核对 `test.npz`、`ensemble_metrics.json` 及三种方法共 60 个模型的权重和测试记录。图中只显示 FNO 和 DIOL-FNO，横轴为 3072、6144、12288 和 24576 个训练标签。左图展示 $C_p$（实线）和 $C_D$（虚线）的相对误差，右图展示 $C_p$ 的 JVP 相对误差。每个点为五次独立训练的平均测试误差，误差棒为一个样本标准差。

核对图 5 时，打开 `NACA_test_error_statistics.csv`，按 `training`（`output` 或 `diol_dt`）、`labels` 和 `metric`（`cp_l1`、`cd` 或 `jvp_l1`）筛选。绘图使用 `mean_percent` 和 `sample_std_percentage_points`。这一步只读取已有记录，无需调用 SU2。

**图 6　优化结果。** 需要第 4 节的直接 SU2 优化、代理搜索和候选验证结果。脚本比较 `reference_su2_8starts/box_0.0025/` 的直接优化结果与 `x8/diol_dt`（24576 个训练标签）的代理优化结果。两种方法各从 8 个初值中选出通过 SU2 验证且满足约束的最低阻力设计。上排展示翼型几何和表面 $C_p$，其中几何图还标出 NACA0012 基准翼型。下排展示两个优化翼型的 SU2 压力场。

核对图 6 中的两个设计时，查看 `NACA_optimization_displayed_metrics.csv`。核对正文优化表的四档训练预算时，查看 `NACA_optimization_metrics.csv` 中 `output` 和 `diol_dt` 的 `su2_cd`、`su2_cl` 和 `su2_cmz` 列。

**图 4 和图 6 的流场缓存。** 两条命令都会依据 `$D/config.input.json` 检查 SU2 可执行文件、模板和网格。图 4 复用 `$D/visualization_sample/`，图 6 复用 `$D/optimization_visualization/`。缺少匹配的流场缓存时，脚本会调用 SU2 补算相应翼型的压力场。

### 5.3 可选核对正文中的训练集最低阻力

只画图时可跳过本节。以下命令只输出数值，不生成图片。

```powershell
python -m script.NACA.plot_results --optimization-data
```

脚本读取 `fno/raw/train/` 和 `$D/shards/train_*/raw/train/` 中已有的 SU2 记录，分别从 24576 个 FNO 独立样本和 24576 个 DIOL 邻点中筛选满足约束的最低阻力设计。两个 DIOL 变体共用同一训练集，只计一次。验证集和测试集不参与筛选。

正文中的训练集基准使用完整采样范围 $[-0.005,0.005]^{38}$。在 `$D/figures/NACA_optimization_data.csv` 中查看 `pool=All` 对应的 `drag`，即两个训练集合并后的最低可行阻力系数。对应的设计参数和原始文件路径见 `NACA_optimization_data.json`。
