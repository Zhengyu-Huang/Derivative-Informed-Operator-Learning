# NACA0012：从 SU2 标签到带风险优化

当前采用 **M=3、训练 OU 时间步长 `t=0.0025`**。base 仅用于定义三点共享的局部采样中心，不调用 SU2 求它的训练标签，不进入 Cp/JVP 损失或归一化统计。同时保留 **FNO、DIOL-chord、DIOL-DT** 三组；两种 DIOL 共用三邻点标签，三对邻点全部参与训练。`t` 是 OU 采样时间步长，`DT` 表示几何映射的导数。

以下命令均在仓库根目录 `Derivative-Informed-Operator-Learning` 用 PowerShell 运行。推荐使用下面的完整实验入口，本轮所有产物位于 Git 忽略的 `data/NACA/data/m3_t2p5e-3/`。生成、子集提取、训练、评估、搜索和绘图的默认路径均使用该实验目录；显式命令行参数仍可指定另一套完整实验。最终选择使用全部终点的真实 SU2 筛选报告。

## 0. 环境和 SU2 输入

```powershell
python -m venv .venv
python -m pip install -r requirements.txt
```

完整实验需要足够的磁盘、SU2 求解时间和 60 次 500-epoch FNO 训练，建议使用 CUDA。请另外安装 SU2 8.5.0，准备同一版本的 NACA0012 优化算例 `inv_NACA0012_adv.cfg` 和网格 `mesh_NACA0012_inv.su2`。这两个文件来自 SU2 的算例/网格目录，**不在**包含 `SU2_CFD.exe`、`SU2_DEF.exe` 的 `bin` 目录中。下面的路径只是本机示例，单独克隆仓库后须改成实际位置。生成器会记录 SU2 可执行文件、配置和网格哈希。

## 完整实验入口

```powershell
python -m script.NACA.run_experiment `
  --root data/NACA/data/m3_t2p5e-3 `
  --config data/NACA/config.input.json `
  --su2-bin-dir C:\Users\Public\SU2\v8.5.0-ad\bin `
  --su2-template ..\tools\su2-ad-source\TestCases\optimization_euler\steady_naca0012\inv_NACA0012_adv.cfg `
  --su2-mesh ..\tools\su2-ad-source\QuickStart\mesh_NACA0012_inv.su2 `
  --device cuda
```

加 `--dry-run` 可先核对路径、配置和 SU2 资产，不运行求解器。正式入口依次完成数据生成、四档子集、三方法五种子共 **60 个模型**、测试评估和误差图、小盒 **±0.0025** 内的 3σ 优化、全部 **96 个搜索终点**的 SU2 验证与真实可行最小阻力筛选。数据阶段包含 **49,152 个训练标签＋1,728 个验证/测试标签＝50,880 个合格标签**；拒绝候选的求解另计。完整入口不运行大盒搜索或直接 SU2 参考优化；最终优化翼型与压力场图通过下文的 `plot_results --optimization` 独立生成。

中断后重新执行同一命令。未完成流程严格核对已固化的配置、代码、求解资产及阶段产物哈希；已完成阶段通过校验后跳过，未完成阶段使用自己的分片、checkpoint 或候选记录续跑。修改未完成实验的配置或源代码时应使用新的实验目录。

整个流程已完成后，再次执行会只读核验数据、模型、测试汇总、冻结搜索、全部候选原始 SU2 证据及真实筛选结果，然后复用已完成的数值实验阶段。此时允许整理读取代码、重新调整图的字体和布局；原始代码哈希继续作为生成时的记录保留，不重写冻结计划或完成标记，也不把重画后的 PNG 声称为原图。科学参数、阶段命令、数据、模型或求解资产发生改变仍会报错。单独重跑 `verify_all_candidates` 对完整结果采用同样的只读核验；未完成候选验证仍要求代码哈希一致。

本轮主要输出均相对 `data/NACA/data/m3_t2p5e-3/`：`experiment_status.json` 为总流程状态，`pipeline_logs/` 为分阶段日志，`pipeline_status.json` 为数据生成进度；`train.npz`、`fno_train.npz`、`validation.npz`、`test.npz` 为原始标签，`subsets/` 为四档数据，`training/` 为 60 个模型，`ensemble_metrics.json` 为测试汇总，`figures/NACA_test_error_mean_std.png` 为测试误差图，`optimization_risk_8starts_3sigma/` 为冻结的代理搜索，`selection_all_candidates_su2/selection_report.json` 为最终物理筛选。独立运行 `plot_results --optimization` 生成的优化图和指标表位于 `figures/`；缺少可行候选的组保留 `no_feasible_candidate`，阻力留空。

## 1. 生成、划分数据

```powershell
python -m script.NACA.generate_data `
  --su2-bin-dir C:\Users\Public\SU2\v8.5.0-ad\bin `
  --su2-template ..\tools\su2-ad-source\TestCases\optimization_euler\steady_naca0012\inv_NACA0012_adv.cfg `
  --su2-mesh ..\tools\su2-ad-source\QuickStart\mesh_NACA0012_inv.su2 `
  --output-dir data/NACA/data/m3_t2p5e-3
```

默认配置生成 **8,192 组质量合格的 DIOL 三邻点**和 **24,576 个独立 FNO 单点**。翼型均由 38 维 Hicks–Henne 参数表征，物理参数范围为 `[-0.005,0.005]^38`。DIOL 的 base 和扰动由固定 scrambled Sobol 序列经正态分位数映射生成。在高斯潜变量中，对每组使用

\[
z_j=e^{-t}z_0+\sqrt{1-e^{-2t}}\,\varepsilon_j,\qquad
a_j=0.005\,[2\Phi(z_j)-1],\qquad j=1,2,3,\quad t=0.0025.
\]

三个扰动使用条件独立的创新构造；base 和第一个创新沿用主 Sobol 计划（种子 `20261025`），第二、第三个创新的种子分别为 `21261028`、`20261101`。每组只为三个邻点调用 SU2，得到 Cp、CL、CD、CMz 及质量记录，**每组恰好包含三个成功的训练压力标签**。三对邻点的潜变量相关系数均为 `exp(-2*t)`。FNO 则从种子 `20261102` 的独立 scrambled Sobol 序列直接生成均匀物理单点，并独立求 SU2 标签。

程序预先固定最多 **16,384 组 DIOL 候选**和 **32,768 个 FNO 候选**，按候选顺序取足目标数量。任一 DIOL 邻点几何自交、网格变形失败或残差不达标，整组拒绝；FNO 按单点拒绝，均保存候选编号和失败原因。候选耗尽时报错，不自动扩充。质量筛选后不能声称仍保留完整 Sobol 网的平衡性质。DIOL 每 1,024 组提交分片，生成的训练源集为 `data/NACA/data/m3_t2p5e-3/train.npz`，独立 FNO 池为同目录的 `fno_train.npz`。两者合计 **49,152 个成功的训练压力标签**；拒绝尝试另计。预检要求至少 25 GiB 可用磁盘，重跑同一协议可复用已提交产物和端点缓存。

训练归档用 `training_layout="three_neighbors_without_base"` 和 `endpoint_roles=["neighbor_1","neighbor_2","neighbor_3"]` 明确标记含义。训练文件的 `center/minus/plus` 三个存储后缀在该训练布局中依次代表三个邻点，**`geometry_center` 不是 base**。`latent_base`、`amplitude_base` 仅是采样元数据。

验证集和测试集**单独生成，不从训练源集截取**：512 个 `t=0.00125` 的局部 OU 三点（仍为 base＋两个邻点，中心 Sobol 种子 20261021）用于选模型；64 个 `t=0.005` 的中心对称三点（种子 20261022）用于测试。Cp/CD/CL 统计这 64 组三点的全部 192 个翼型，JVP 统计 64 个中心方向。两者各有独立候选计划和质量筛选，产物为 `data/NACA/data/m3_t2p5e-3/validation.npz` 与同目录的 `test.npz`。测试三点的正、负扰动构成对称差分，JVP 标签来自两端点 Cp 差分；生成器核对训练、验证、测试之间没有完全相同的翼型参数。`heldout_plan.json`、`manifest.json`、分片元数据和原始 SU2 尝试可用于检查协议、拒绝及哈希。验证/测试的 SU2 标签**不计入下表训练预算**。



从 DIOL 三邻点源集和独立 FNO 单点池提取四种规模：

```powershell
python -m script.NACA.data_utility subsets `
  --source-triples data/NACA/data/m3_t2p5e-3/train.npz `
  --fno-pool data/NACA/data/m3_t2p5e-3/fno_train.npz `
  --validation-npz data/NACA/data/m3_t2p5e-3/validation.npz `
  --test-npz data/NACA/data/m3_t2p5e-3/test.npz `
  --config data/NACA/data/m3_t2p5e-3/config.input.json `
  --output-root data/NACA/data/m3_t2p5e-3/subsets
```

`subsets/` 包含各个规模的三邻点 DIOL 训练集、独立 FNO 单点训练集及共用验证/测试文件：

| 规模 | 每个 DIOL 方法的三邻点组数 | 普通 FNO 独立单点 | 每种方法的训练压力标签 |
| --- | ---: | ---: | ---: |
| x1 | 1,024 | 3,072 | 3,072 |
| x2 | 2,048 | 6,144 | 6,144 |
| x4 | 4,096 | 12,288 | 12,288 |
| x8 | 8,192 | 24,576 | 24,576 |

例如 x1 DIOL 用前 1,024 组三邻点，output 用独立 FNO 池的前 3,072 个单点。各方法内部的规模逐级包含，x1 的训练点也在 x2/x4/x8 中；FNO 与 DIOL 之间不共享 base 或训练标签；DIOL-chord 与 DIOL-DT 共用同一份三邻点数据，控制的是**每种方法的训练压力标签数量**。文件存于 `data/NACA/data/m3_t2p5e-3/subsets/x{1,2,4,8}/{diol,output}/`，每组都有 `train.npz`、同一份 `validation.npz`、`test.npz` 和配置；`subset_plan.json` 记录来源哈希、端点布局、顺序和重合检查。

## 2. 训练三种 FNO

`src/fno1d.py` 是可复用的模型；NACA 的三种数值训练方法在 `script/NACA/train_utility.py`，统一入口是 `train_fno.py`。`diol` 表示 DIOL-chord，`diol_dt` 表示 DIOL-DT，`output` 表示普通 FNO。两种 DIOL 都在三个邻点处计算 Cp 拟合损失，并使用 `(1,2)`、`(1,3)`、`(2,3)` 三条边的 JVP 损失（`lambda_DF=1`）；FNO 对独立单点仅做 Cp 拟合（`lambda_DF=0`）。三组架构、训练 epoch 和随机种子计划相同。每组五个种子为 20260920–20260924，每个模型训练 500 epoch。

设邻点的模型输入为 $u_j$、SU2 压力为 $Y_j$，中心差分 chord 在 $(u_j+u_k)/2$ 计算 $D\mathcal{G}_\theta[(u_j+u_k)/2](u_j-u_k)$，与 $Y_j-Y_k$ 配对。代码沿用全差分方向和标签；若两者同时除以 2，在分母下限未激活时，相对 L1 损失相同。三个邻点都参与 Cp 项和归一化，base 元数据不会被数据加载器作为训练张量读取。

DIOL-DT 使用潜变量中点 $\bar z_{jk}=(z_j+z_k)/2$，在 $T(\bar z_{jk})$ 计算网络 JVP，方向为 $DT(\bar z_{jk})(z_j-z_k)/2$，标签为 $(Y_j-Y_k)/2$。这与 chord 的物理几何中点不同。$T(z)=b+B\{0.005[2\Phi(z)-1]\}$ 中，$b,B$ 是固定 SU2 表面网格经过相同插值后的离散仿射几何映射；代码从已有训练参数及几何重建该映射，检查满秩和重建误差，然后解析计算正态 CDF 的导数。无需新增 SU2 导数标签或 base 压力标签，也不使用测试数据拟合映射。


这里的 **Cp 拟合损失和 JVP 损失都是逐翼型的表面加权 L1 相对误差**：先对每个翼型计算 $\sum_i w_i|\hat q_i-q_i|/\max(\sum_i w_i|q_i|,\epsilon)$，再对样本取平均；$w_i$ 是表面弧长积分权重，$\epsilon$ 为数值分母下限。Cp 项的 $q$ 是三个端点各自的 SU2 压力；JVP 项的 $q$ 是对应邻点的 SU2 压力差，与所选 chord/DT 方向使用一致的缩放。`diol` 与 `diol_dt` 将两项相加，`output` 只使用 Cp 项；这里采用的不是 L2 相对误差。

三种方法使用生成时固化到 `data/NACA/data/m3_t2p5e-3/config.input.json` 的同一套 FNO 结构参数（默认来自 `data/NACA/config.input.json`）；**每个模型均有 1,074,050 个可训练参数**，并非分别调整网络大小：

| 结构 | 三种 FNO 的共同设置 |
|---|---|
| 输入与输出 | 输入为 `3×256`：上表面纵坐标、下表面纵坐标、弦向坐标；输出为 `2×256`：两表面的 Cp（每个表面 256 个采样位置）。 |
| 主干 | 先用 `1×1` 卷积将 3 通道升至宽度 64，再接 4 个 FNO 块。每块将保留最低 32 个 rFFT 模态的频谱卷积与 `1×1` 局部卷积相加；前 3 块后使用 GELU。 |
| 边界与投影 | 主干右侧补 16 个网格点，输出投影前裁掉；最后用 `1×1` 卷积按 `64→128→2` 投影，中间使用 GELU。 |

输入与 Cp 按各自**训练集**的逐通道统计量标准化，并把统计量保存到权重中：DIOL 使用三点的全部端点，output 使用所选单点。优化器均为 Adam（权重衰减 `1e-4`），逐批采用 OneCycleLR（最高学习率 `1e-3`，`div_factor=2`、`final_div_factor=100`、升温阶段占 20%）。DIOL 每批 16 组三点，output 每批 48 个单点，对应相同的 48 个压力标签预算；`best.pt` 分别按各自验证总损失最低的 epoch 选取（DIOL 含 Cp 与 JVP，output 仅含 Cp）。

如果只试 x1 的每种方法各一个模型：

```powershell
python -m script.NACA.train_fno --scale 1 --arm diol --seed 20260920 --device cuda
python -m script.NACA.train_fno --scale 1 --arm diol_dt --seed 20260920 --device cuda
python -m script.NACA.train_fno --scale 1 --arm output --seed 20260920 --device cuda
```

完整实验直接串行运行全部 4 规模 × 3 方法 × 5 种子，共 **60 个模型**；无需先执行上面三条示例：

```powershell
python -m script.NACA.train_fno --all --device cuda
```

默认读取 `data/NACA/data/m3_t2p5e-3/subsets/`；`diol_dt` 与 `diol` 读取同一份 `diol/` 数据，模型分别写入 `data/NACA/data/m3_t2p5e-3/training/x{规模}/{diol,diol_dt,output}/seed{种子}/{diol,diol_dt,output}/` 对应方法目录。每个模型的 `best.pt` 按验证损失选出供评估和优化，`last.pt` 用于相同协议的中断续训，`metrics.json` 包含测试误差。其中本文使用的 Cp/JVP 主指标是逐翼型表面 L1 相对误差的平均，CD/CL 是逐样本绝对相对误差的平均；另存的 L2 指标仅用于诊断。第二步结束后，**这些新 `best.pt` 就是第三、四步直接读取的权重**。

## 3. 评估 ensemble

```powershell
python -m script.NACA.evaluate_ensembles --device cuda
```

评估器读取十二组 ensemble 的 60 个 `best.pt`，要求十二组使用同一测试文件哈希，并核对每个权重与对应训练文件的哈希，输出 `data/NACA/data/m3_t2p5e-3/ensemble_metrics.json`。`test_metrics` 给出五成员**均值预测**的相对 Cp/JVP/CD/CL 误差；`test_member_prediction_std` 给出同一测试输入上五成员**预测分歧**：对每个预测量先计算样本标准差 $s_q=\sqrt{\sum_{m=1}^{5}(q_m-\bar q)^2/4}$。Cp/JVP 在各表面点计算 $s_q$ 后，按逐翼型的表面相对 L1 归一化并平均；CD/CL 先分别积分每个成员的 Cp，再将系数的 $s_q$ 除以对应 SU2 真值的绝对值（数值上以机器精度为分母下限）并逐样本平均。分歧不是单模型误差的标准差，也不是校准置信区间。测试集不用于选择训练轮数、风险系数或候选翼型。JVP 是沿测试三点的对称差分方向比较，不能仅凭较小 Cp 误差断言优化一定更好。

## 4. 三倍标准差的翼型优化

十二组各用本次训练的五成员 ensemble，在 38 维 `[-0.0025,0.0025]^38` 小盒中搜索。每组从零向量和 7 个固定种子的 scrambled Sobol 点初始化，即 8 次 SLSQP 局部搜索。目标为 `mean(CD)+3×sample_std(CD)`；实现中除以固定正尺度 `0.02` 改善数值条件，不改变数学极小点。代理约束为 `mean(CL)-3×sample_std(CL)≥0.327`、`mean(CMz)-3×sample_std(CMz)≥0`、最大厚度/弦长 `≥0.12`。五成员标准差表示模型分歧，并非经过校准的置信界。

先完成纯代理搜索，不调用 SU2；全部十二组搜索及输入权重哈希冻结后，验证每组 **全部 8 个终点，共 96 个**。即使某终点的优化器未报告收敛或代理约束未通过，也按相同规则进行真实求解。最终从 SU2 求解质量合格、真实物理约束合格的候选中选择 `(CD, 起点编号)` 最小者。若 8 个都不合格，记录 `no_feasible_candidate` 和空数值。

```powershell
python -m script.NACA.optimize_risk search `
  --data-root data/NACA/data/m3_t2p5e-3 `
  --risk-multiplier 3 `
  --output-root data/NACA/data/m3_t2p5e-3/optimization_risk_8starts_3sigma --device cuda
python -m script.NACA.verify_all_candidates `
  --data-root data/NACA/data/m3_t2p5e-3 `
  --search-root data/NACA/data/m3_t2p5e-3/optimization_risk_8starts_3sigma `
  --output-root data/NACA/data/m3_t2p5e-3/selection_all_candidates_su2
```

验证使用数据生成时固化的 SU2 配置及资产。真实约束为 `CL≥0.327`、`CMz≥0`、最大厚度/弦长 `≥0.12`，原始约束裕量采用 `1e-4` 数值容差；厚度按真实 SU2 表面在每支 8,192 点插值后计算。质量未通过的候选不可入选。`selection_all_candidates_su2/status.json` 记录进度，`selection_report.json` 保存每组所有终点和最终选择。这个选择是固定八个搜索终点中的最佳可行结果，不保证全局最优。

## 5. 作图

### 问题设置展示图

```powershell
python -m script.NACA.plot_results --visualization_sample
```

这个独立模式用固定种子 `20261009` 从 `data/NACA/data/m3_t2p5e-3/test.npz` 随机选两个不同的中心翼型，按 **2×2** 画：上排为 Airfoil 0/1 翼型（两色）及两者的表面 Cp（两色；实线为上表面、虚线为下表面），下排分别为 Airfoil 0、Airfoil 1 的二维 SU2 pressure。两个流场共用色标和视窗。现有测试文件只含表面 Cp，因此脚本会在该实验目录的 `visualization_sample/` 独立缓存中按原配置为这两个翼型补跑 SU2 并保存真实体场；需要 `config.input.json` 所指的 SU2 程序、模板和网格。它会核对重算的翼型及 Cp 与测试文件一致，不修改原测试标签或训练数据；再次运行可复用完整缓存。图片和含抽样索引、哈希的记录分别写入 `data/NACA/data/m3_t2p5e-3/figures/NACA_visualization_sample.{png,svg,json}`。

### 神经算子误差展示图

现有数据规模为 **x1、x2、x4、x8**。以每组五个独立网络各自的锁定测试误差为五个样本，绘制两个 **log-log** 面板：左图仅显示 Cp 相对 $L^1$ 与 $C_D$ 相对误差，右图仅显示 Cp 的 JVP 相对 $L^1$。图中仅比较红色 FNO 与蓝色 DIOL-DT（显示为 DIOL-FNO）；FNO 用实心圆，DIOL-FNO 用空心圆。左图 Cp 用实线、CD 用虚线，标题、图例、轴标签和刻度字号均为 12。曲线点是五成员误差的算术均值，error bar 是五成员误差的样本标准差；CSV 仍保存 FNO、DIOL-chord、DIOL-DT 三组的样本方差（`ddof=1`）、均值、标准差及五个原值。

```powershell
python -m script.NACA.plot_results --test_error
```

脚本默认从 `data/NACA/data/m3_t2p5e-3/` 读取 `ensemble_metrics.json`、锁定 `test.npz` 和 `training/`，核对 60 个 `best.pt` 与对应 `metrics.json` 的哈希，只读取各网络已保存的 Cp、CD 和 Cp-JVP 测试误差，**不加载模型、不重新训练或调用 SU2**。Cp/JVP 的 $L^1$ 是逐翼型表面加权相对误差再平均，CD 是逐翼型绝对相对误差再平均。输出为 `data/NACA/data/m3_t2p5e-3/figures/NACA_test_error_mean_std.png` 和 `NACA_test_error_statistics.csv`。CSV 只包含这三项指标；均值/标准差同时给出原始比例和百分数，方差给出比例平方和百分点平方。这些误差条不是 ensemble 均值预测的误差、模型预测分歧、标准误或置信区间。

### 最终优化翼型与压力场

此入口比较 **SU2 直接优化**与 **x8 DIOL-DT 优化**，需要预先完成的直接 SU2 参考优化结果，不由完整控制器自动执行。SU2 使用小盒 `±0.0025` 内八次直接搜索中质量合格、满足物理约束且 CD 最低的设计，标为 `SU2`；DIOL-DT 读取本轮 `selection_all_candidates_su2/selection_report.json`，使用其八个终点中真实可行且 CD 最低的设计。SU2 直接搜索不依赖训练样本或 base input，图中的 SU2 翼型、Cp 和压力场全部来自该直接搜索的最优候选。

优化图的图例和压力场标题将 DIOL-DT 显示为 **DIOL-FNO**；来源数据、缓存与 CSV 中仍保留 `DIOL-DT` / `diol_dt` 标识。

```powershell
python -m script.NACA.plot_results --optimization
```

此独立模式采用 **2×2 布局**：左上叠加 NACA0012 基线、SU2 和 DIOL-DT 的最终选中翼型；右上比较两个选中设计的表面 Cp；下排分别显示 SU2 和 DIOL-DT 选中翼型的真实二维 SU2 pressure。绘图格式与 `visualization_sample` 一致：画布为 `12.8×7.4`，全部文字及坐标轴、色条刻度字号为 15，采用蓝橙配色、实线翼型、带边框的双列图例、宽高比 0.5 的 Cp 面板和无标签共享色条。图中不展示 FNO 或 DIOL-chord。基线几何取自本轮 `test.npz` 的 `baseline_geometry`，并核对来源哈希；测试标签不参与优化或候选选择。两个体场共用视窗和色标；当前算例使用 `REF_DIMENSIONALIZATION=FREESTREAM_PRESS_EQ_ONE`，Pressure 以远场压力为 1，无量纲。SU2 直接搜索默认从本轮目录下的 `reference_su2_8starts/` 读取，可用 `--reference-root` 覆盖；DIOL-DT 的真实筛选目录由 `--selection-root` 指定，其他路径需与对应实验保持一致。

原有候选验证仅保存表面 Cp，脚本核对筛选报告、冻结搜索、直接 SU2 搜索的八个终点与最优记录、物理设置及 SU2 资产后，对图中的两个已选设计在 `data/NACA/data/m3_t2p5e-3/optimization_visualization/` 独立缓存补跑 SU2，以 `PARAVIEW_ASCII` 保存真实体 pressure。复算的几何、Cp、CD/CL/CMz 必须与原验证一致；已完成且来源一致的体场可复用，失败记录保留，不覆盖冻结优化结果或重新选择候选。输出为 `data/NACA/data/m3_t2p5e-3/figures/NACA_optimization.{png,svg,json}`。`NACA_optimization_displayed_metrics.csv` 仅记录图中的 SU2 和 DIOL-DT，SU2 不标注训练规模，DIOL-DT 对应 x8、24,576 个训练样本。另存的 `NACA_optimization_metrics.csv` 仍列出四档规模 × 三种神经算子方法共 12 组真实筛选结果的代理均值/标准差、SU2 系数、厚度及质量/可行性状态；无可行候选的组保留状态及空数值。

### 训练数据中的最小可行阻力

```powershell
python -m script.NACA.plot_results --optimization-data
```

此独立模式从完整、质量合格的训练池中，按真实物理约束筛选 CD 最小的已有翼型。FNO 读取 `fno_train.npz` 的 **24,576 个单点**；DIOL-DT 读取 `train.npz` 的 **8,192 组三邻点，共 24,576 个翼型**，仅使用 `center/minus/plus` 对应的三个邻点，不包含 base、验证集或测试集。x1/x2/x4/x8 逐级嵌套，因此每个完整训练池只统计一次，不累加四档规模，也不重复计入共用三邻点标签的 DIOL-chord。

默认**不加小盒限制**，使用训练采样范围 `[-0.005,0.005]^38` 内的全部训练点；这与上文优化搜索的 `[-0.0025,0.0025]^38` 范围不同。物理约束沿用 `CL≥0.327`、`CMz≥0`、最大厚度/弦长 `≥0.12`，原始约束裕量采用 `1e-4` 数值容差。CD/CL/CMz 使用已保存的真实 SU2 标签；FNO 归档缺少 CMz 时从对应原始求解摘要读取。厚度从已有 `surface_flow.csv` 离线计算，与优化验证一致，在上下表面每支 8,192 点插值后取最大厚度；**不重新训练或调用 SU2 求解**。

默认读取 `data/NACA/data/m3_t2p5e-3/`，可用 `--data-root` 指定实验目录、`--output-dir` 指定输出目录。输出 `figures/NACA_optimization_data.csv` 和 `figures/NACA_optimization_data.json`，分别列出 `FNO`、`DIOL-DT` 及两池合并的 `All` 三行结果，保留样本数量、`selection_status`、选中设计的 `source_method`、`candidate_index`、`endpoint`，以及 `drag`、`lift`、`moment_z`、`maximum_thickness`。若某组没有物理可行样本，保留 `no_feasible_candidate` 状态，CSV 数值留空、JSON 使用 `null`。该结果是已有训练样本中的最佳可行设计，不代表连续设计空间的全局最优。
