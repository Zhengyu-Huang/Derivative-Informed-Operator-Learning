# NACA0012：从 SU2 标签到带风险优化

以下命令均在仓库根目录 `Derivative-Informed-Operator-Learning` 用 PowerShell 运行。仓库只提供代码。所有新产物写入 Git 忽略的 `data/NACA/data/`。按第 1–5 步顺序运行，才能得到自己的 x1/x2/x4/x8 比较。

## 0. 环境和 SU2 输入

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

完整实验需要足够的磁盘、SU2 求解时间和 40 次 500-epoch FNO 训练，建议使用 CUDA。请另外安装 SU2 8.5.0，准备同一版本的 NACA0012 优化算例 `inv_NACA0012_adv.cfg` 和网格 `mesh_NACA0012_inv.su2`。这两个文件来自 SU2 的算例/网格目录，**不在**包含 `SU2_CFD.exe`、`SU2_DEF.exe` 的 `bin` 目录中。下面的路径只是本机示例，单独克隆仓库后须改成实际位置。生成器会记录 SU2 可执行文件、配置和网格哈希。

## 1. 生成、划分数据

```powershell
.\.venv\Scripts\python.exe -m script.NACA.generate_data `
  --su2-bin-dir C:\Users\Public\SU2\v8.5.0-ad\bin `
  --su2-template ..\tools\su2-ad-source\TestCases\optimization_euler\steady_naca0012\inv_NACA0012_adv.cfg `
  --su2-mesh ..\tools\su2-ad-source\QuickStart\mesh_NACA0012_inv.su2 `
  --output-dir data/NACA/data
```

默认配置生成 **24,576 个质量合格的训练三点样本**。每个样本有一个中心翼型和两个条件独立的 Ornstein–Uhlenbeck（OU）邻点，均由 38 维 Hicks–Henne 参数表征。中心由 scrambled Sobol 序列映射到 `[-0.005,0.005]^38`；该序列的实际种子是 `20261025`。邻点在高斯潜变量中按 `z_i = exp(-t) z_c + sqrt(1-exp(-2t)) ε_i` 生成，训练和验证的 `t=0.00125`。每个三点的三个翼型分别调用 SU2，得到 Cp、CL、CD、CMz 及网格、流场质量记录；**一次三点样本消耗三个成功的 SU2 压力标签**。任一端点几何自交、网格变形失败或残差不达标时，整组三点拒绝，保留候选编号和失败原因，再试下一个。程序预先固定最多 32,768 个训练候选，按顺序取前 24,576 个合格样本；被拒绝后，合格数据不再是完整未筛选的 Sobol 前缀。如果候选耗尽仍不足 24,576 个，运行会报错并保留失败记录，不会悄悄扩充候选池。每 1,024 个合格样本提交一个可核对分片，重跑相同命令会复用完成的分片和端点记录，最后合并为 `data/NACA/data/train.npz`，共 73,728 个成功的训练端点标签。预检要求至少 25 GiB 可用磁盘；实际消耗还受 SU2 原始文件和拒绝次数影响。

验证集和测试集**单独生成，不从训练源集截取**：512 个局部 OU 三点（中心 Sobol 种子 20261021）用于选模型；64 个 `t=0.005` 的中心对称三点（种子 20261022）用于测试。Cp/CD/CL 统计这 64 组三点的全部 192 个翼型，JVP 统计 64 个中心方向。两者各有独立候选计划和质量筛选，产物为 `data/NACA/data/validation.npz` 与 `test.npz`。测试三点的正、负扰动构成对称差分，JVP 标签来自两端点 Cp 差分；生成器核对训练、验证、测试之间没有完全相同的翼型参数。`heldout_plan.json`、`manifest.json`、分片元数据和原始 SU2 尝试可用于检查协议、拒绝及哈希。验证/测试的 SU2 标签**不计入下表训练预算**。



用 `train.npz` 提取单点池及四种规模：

```powershell
.\.venv\Scripts\python.exe -m script.NACA.data_utility pool `
  --source-triples data/NACA/data/train.npz `
  --output data/NACA/data/center_pool_24576.npz
.\.venv\Scripts\python.exe -m script.NACA.data_utility subsets `
  --source-triples data/NACA/data/train.npz `
  --center-pool data/NACA/data/center_pool_24576.npz `
  --validation-npz data/NACA/data/validation.npz `
  --test-npz data/NACA/data/test.npz `
  --config data/NACA/data/config.input.json `
  --output-root data/NACA/data/subsets
```

`center_pool_24576.npz` 取训练源集前 24,576 个合格三点样本的**中心**及其已有 Cp 标签；`subsets/` 包含各个规模训练集及共用验证/测试文件：

| 规模 | DIOL 完整三点 | 普通 FNO 中心单点 | 每种方法的训练压力标签 |
| --- | ---: | ---: | ---: |
| x1 | 1,024 | 3,072 | 3,072 |
| x2 | 2,048 | 6,144 | 6,144 |
| x4 | 4,096 | 12,288 | 12,288 |
| x8 | 8,192 | 24,576 | 24,576 |

例如 x1 DIOL 用前 1,024 组三点，output 用前 3,072 组的中心；前 1,024 个中心标签在两组间共享。各规模逐级包含，x1 的训练点也在 x2/x4/x8 中。因此这里控制的是**训练标签数量**，不是两种方法输入位置完全相同或独立。文件存于 `data/NACA/data/subsets/x{1,2,4,8}/{diol,output}/`，每组都有 `train.npz`、同一份 `validation.npz`、`test.npz` 和配置；`subset_plan.json` 记录来源哈希、顺序和重合检查。

## 2. 训练两种 FNO

`src/fno1d.py` 是可复用的模型；NACA 的两种数值训练方法在 `script/NACA/train_utility.py`，统一入口是 `train_fno.py`。`diol` 在每组三点的中心及两个邻点处计算 Cp 拟合损失，并在三条两两割线的中点计算方向导数/JVP 损失（`lambda_DF=1`）；`output` 对单点仅做 Cp 拟合（`lambda_DF=0`）。两者均不另加拖曳监督（`lambda_drag=0`），架构、训练 epoch 和随机种子计划相同。每组五个种子为 20260920–20260924，每个模型训练 500 epoch。

这里的 **Cp 拟合损失和 JVP 损失都是逐翼型的表面加权 L1 相对误差**：先对每个翼型计算 $\sum_i w_i|\hat q_i-q_i|/\max(\sum_i w_i|q_i|,\epsilon)$，再对样本取平均；$w_i$ 是表面弧长积分权重，$\epsilon$ 为数值分母下限。Cp 项的 $q$ 是三个端点各自的 SU2 压力；JVP 项的 $q$ 是对应割线的 SU2 压力差，网络方向导数在该割线中点计算。`diol` 将两项相加，`output` 只使用 Cp 项；这里采用的不是 L2 相对误差。

两种方法使用同一套 `data/NACA/config.input.json` 中的 FNO 结构参数；**每个模型均有 1,074,050 个可训练参数**，并非分别调整网络大小：

| 结构 | 两种 FNO 的共同设置 |
|---|---|
| 输入与输出 | 输入为 `3×256`：上表面纵坐标、下表面纵坐标、弦向坐标；输出为 `2×256`：两表面的 Cp（每个表面 256 个采样位置）。 |
| 主干 | 先用 `1×1` 卷积将 3 通道升至宽度 64，再接 4 个 FNO 块。每块将保留最低 32 个 rFFT 模态的频谱卷积与 `1×1` 局部卷积相加；前 3 块后使用 GELU。 |
| 边界与投影 | 主干右侧补 16 个网格点，输出投影前裁掉；最后用 `1×1` 卷积按 `64→128→2` 投影，中间使用 GELU。 |

输入与 Cp 按各自**训练集**的逐通道统计量标准化，并把统计量保存到权重中：DIOL 使用三点的全部端点，output 使用所选单点。优化器均为 Adam（权重衰减 `1e-4`），逐批采用 OneCycleLR（最高学习率 `1e-3`，`div_factor=2`、`final_div_factor=100`、升温阶段占 20%）。DIOL 每批 16 组三点，output 每批 48 个单点，对应相同的 48 个压力标签预算；`best.pt` 分别按各自验证总损失最低的 epoch 选取（DIOL 含 Cp 与 JVP，output 仅含 Cp）。

如果只试 x1 的各一个模型：

```powershell
.\.venv\Scripts\python.exe -m script.NACA.train_fno --scale 1 --arm diol --seed 20260920 --device cuda
.\.venv\Scripts\python.exe -m script.NACA.train_fno --scale 1 --arm output --seed 20260920 --device cuda
```

完整实验直接串行运行全部 4 规模 × 2 方法 × 5 种子，共 **40 个模型**；无需先执行上面两条示例：

```powershell
.\.venv\Scripts\python.exe -m script.NACA.train_fno --all --device cuda
```

默认读取 `data/NACA/data/subsets/`，写入 `data/NACA/data/training/x{规模}/{diol,output}/seed{种子}/{diol,output}/`。每个模型的 `best.pt` 按验证损失选出供评估和优化，`last.pt` 用于相同协议的中断续训，`metrics.json` 包含测试误差。其中本文使用的 Cp/JVP 主指标是逐翼型表面 L1 相对误差的平均，CD/CL 是逐样本绝对相对误差的平均；另存的 L2 指标仅用于诊断。第二步结束后，**这些新 `best.pt` 就是第三、四步直接读取的权重**。

## 3. 评估 ensemble

```powershell
.\.venv\Scripts\python.exe -m script.NACA.evaluate_ensembles --device cuda
```

评估器读取刚生成的八组测试子集和 40 个 `best.pt`，要求八组使用同一测试文件哈希，并核对每个权重与对应训练文件的哈希，输出 `data/NACA/data/ensemble_metrics.json`。`test_metrics` 给出五成员**均值预测**的相对 Cp/JVP/CD/CL 误差；`test_member_prediction_std` 给出同一测试输入上五成员**预测分歧**：对每个预测量先计算样本标准差 $s_q=\sqrt{\sum_{m=1}^{5}(q_m-\bar q)^2/4}$，不再除以 $\sqrt5$。Cp/JVP 在各表面点计算 $s_q$ 后，按逐翼型的表面相对 L1 归一化并平均；CD/CL 先分别积分每个成员的 Cp，再将系数的 $s_q$ 除以对应 SU2 真值的绝对值（数值上以机器精度为分母下限）并逐样本平均。作图步骤的 `accuracy.csv` 同时列出误差和分歧（均为百分数）。分歧不是单模型误差的标准差，也不是校准置信区间。测试集不用于选择训练轮数、风险系数或候选翼型。JVP 是沿测试三点的对称差分方向比较，不能仅凭较小 Cp 误差断言优化一定更好。

## 4. 三倍标准差的翼型优化

八组各用本次训练的五成员 ensemble，在 38 维 `[-0.0025,0.0025]^38` 小盒中搜索。每组从零向量（原始翼型）和 7 个固定种子的 scrambled Sobol 点初始化，即 8 次 SLSQP 局部搜索。目标是最小化 `mean(CD)+3×sample_std(CD)`；实现中除以预先固定的正尺度 `0.02` 仅为 SLSQP 数值条件化，不改变数学极小点；`sample_std` 是五成员样本标准差。代理约束为 `mean(CL)-3×sample_std(CL)≥0.327`、`mean(CMz)-3×sample_std(CMz)≥0`、最大厚度/弦长 `≥0.12`。在满足代理约束的结果中优先选择收敛者，再按风险目标选最小者；没有可行点就记录“未找到”，不虚构候选。

先做**纯代理搜索**，它不调用 SU2，也不查最近训练点；八组搜索、候选和输入权重哈希全部冻结后，才允许事后物理验证：

```powershell
.\.venv\Scripts\python.exe -m script.NACA.optimize_risk search `
  --risk-multiplier 3 `
  --output-root data/NACA/data/optimization_risk_8starts_3sigma --device cuda
.\.venv\Scripts\python.exe -m script.NACA.optimize_risk verify `
  --risk-multiplier 3 `
  --output-root data/NACA/data/optimization_risk_8starts_3sigma `
  --su2-bin C:\Users\Public\SU2\v8.5.0-ad\bin `
  --su2-template ..\tools\su2-ad-source\TestCases\optimization_euler\steady_naca0012\inv_NACA0012_adv.cfg `
  --su2-mesh ..\tools\su2-ad-source\QuickStart\mesh_NACA0012_inv.su2
```

本组结果存于 `data/NACA/data/optimization_risk_8starts_3sigma/`。物理验证每组至多调用一个**已冻结选中**的翼型，不因 SU2 阻力或网格/收敛失败替换候选；零向量基准若求解也仅用于事后对照。应同时看预测 CD、SU2 实测 CD/CL/CMz、厚度、求解质量和是否真正满足物理约束。五成员不确定性只是模型分歧，**不是**经过校准的置信界；8 起点中的最佳值也不是全局最优证明。

若需要同样八个初值的 2σ 对照，在独立目录运行 `search` 和 `verify`，两次都指定 `--risk-multiplier 2 --output-root data/NACA/data/optimization_risk_8starts_2sigma`；`verify` 仍需上面的三个 SU2 路径参数。2σ 搜索须独立运行，不依赖其他起点数量的搜索。

### SU2 直接优化参考

直接以 SU2 最小化确定性的 CD，分别在 `[-0.0025,0.0025]^38` 和 `[-0.005,0.005]^38` 盒子中运行。两个盒子**复用同一组物理初值**：零向量和上述固定 Sobol 序列的前 7 点，共 8 个起点；约束为 `CL≥0.327`、`CMz≥0`、最大厚度/弦长 `≥0.12`。这不是五成员 `3σ` 风险目标，而是独立的直接求解参考。

```powershell
.\.venv\Scripts\python.exe -m script.NACA.optimize_risk --reference
```

每个起点的求解记录及两个盒子各自质量合格、满足约束且 CD 最低的设计保存在 `data/NACA/data/reference_su2_8starts/`；若某盒没有可行结果，明确记录未找到。8 起点中的最佳设计不保证是全局最优。

## 5. 作图

### 问题设置展示图

```powershell
.\.venv\Scripts\python.exe -m script.NACA.plot_results --visualization_sample
```

这个独立模式用固定种子 `20261009` 从 `data/NACA/data/test.npz` 随机选两个不同的中心翼型，按 **2×2** 画：上排为 Airfoil 0/1 翼型（两色）及两者的表面 Cp（两色；实线为上表面、虚线为下表面），下排分别为 Airfoil 0、Airfoil 1 的二维 SU2 pressure。两个流场共用色标和视窗。现有测试文件只含表面 Cp，因此脚本会在 `data/NACA/data/visualization_sample/` 的独立缓存中按原配置为这两个翼型补跑 SU2 并保存真实体场；需要 `config.input.json` 所指的 SU2 程序、模板和网格。它会核对重算的翼型及 Cp 与测试文件一致，不修改原测试标签或训练数据；再次运行可复用完整缓存。图片和含抽样索引、哈希的记录分别写入 `data/NACA/figures/NACA_visualization_sample.{png,svg,json}`。

### 神经算子误差展示图

现有数据规模为 **x1、x2、x4、x8**。以每组五个独立网络各自的锁定测试误差为五个样本，绘制两个 **log-log** 面板：左图仅显示 Cp 相对 $L^1$ 与 $C_D$ 相对误差，右图仅显示 Cp 的 JVP 相对 $L^1$。红色为 FNO，蓝色为 DIOL-FNO；左图 Cp 用实线、CD 用虚线，所有数据点均为圆圈。曲线点是五成员误差的算术均值，error bar 是五成员误差的样本标准差；样本方差（`ddof=1`）及五个原值另存 CSV。

```powershell
.\.venv\Scripts\python.exe -m script.NACA.plot_results --test_error
```

脚本核对 `ensemble_metrics.json`、锁定 `test.npz`、40 个 `best.pt` 与对应 `metrics.json` 的哈希，只读取各网络已保存的 Cp、CD 和 Cp-JVP 测试误差，**不加载模型、不重新训练或调用 SU2**。Cp/JVP 的 $L^1$ 是逐翼型表面加权相对误差再平均，CD 是逐翼型绝对相对误差再平均。输出为 `data/NACA/figures/NACA_test_error_mean_std.png` 和 `NACA_test_error_statistics.csv`。CSV 只包含这三项指标；均值/标准差同时给出原始比例和百分数，方差给出比例平方和百分点平方。这些误差条不是 ensemble 均值预测的误差、模型预测分歧、标准误或置信区间。

### 神经算子优化
```powershell
.\.venv\Scripts\python.exe -m script.NACA.plot_results `
  --optimization-root data/NACA/data/optimization_risk_8starts_3sigma
```

作图器只读取本次 `ensemble_metrics.json` 与 `optimization_risk_8starts_3sigma/` 的冻结搜索和 SU2 验证结果，默认将全部 PNG 和 CSV 输出到 `data/NACA/figures/`。精度图比较 x1/x2/x4/x8 的 DIOL 与 output，优化图和 CSV **只展示加风险项的候选**，不插入 mean-only 控制。SU2 验证失败、无可行候选和负面结果也保留，不以其他候选补位。

### 最终优化翼型与压力场

```powershell
.\.venv\Scripts\python.exe -m script.NACA.plot_results --optimization
```

此独立模式画 **2×2 四面板**：左上先画灰色实线 NACA0012 基线，再用虚线叠加小盒 `[-0.0025,0.0025]^38` 的直接 SU2 最优翼型、x8 FNO（`output`）和 x8 DIOL-FNO（`diol`）的冻结选中翼型；右上显示直接 SU2 翼型周围的 pressure，左下显示 FNO 翼型的 pressure，右下显示 DIOL-FNO 翼型的 pressure。NACA0012 基线取自已生成的 `test.npz` 中 `baseline_geometry`，并核对其来源哈希；不使用测试标签进行优化或选择。三个体场使用相同视窗和色标；当前 SU2 算例采用 `REF_DIMENSIONALIZATION=FREESTREAM_PRESS_EQ_ONE`，所画 Pressure 是以远场压力为 1 的无量纲值，并非 Pa。FNO/DIOL-FNO 设计来自 `optimization_risk_8starts_3sigma/x8/` 的 **3σ、8 初值**搜索及其事后 SU2 验证；直接 SU2 设计来自 `reference_su2_8starts/box_0.0025/best_design.json`，其目标为确定性的 CD，而不是 3σ 风险。

原有优化验证仅保存表面 Cp、没有二维体场，因此脚本核对冻结搜索、参考报告、设计参数、源 SU2 表面结果及求解资产后，只对这三个**已选中的设计**在 `data/NACA/data/optimization_visualization/` 的独立缓存补跑 SU2，开启 `PARAVIEW_ASCII` 输出真实体 pressure；复算的几何、Cp、CD/CL/CMz 必须与原验证一致。已完成且来源一致的体场可复用；失败或来源不符的尝试保留，不覆盖冻结优化结果，也不根据复算结果重新挑选设计。图片及含来源哈希、压力范围和复算差异的记录写入 `data/NACA/figures/NACA_optimization.{png,svg,json}`。同时生成 `data/NACA/figures/NACA_optimization_metrics.csv`，逐行列出 x1/x2/x4/x8 的 FNO 与 DIOL-FNO 共 8 个选中设计：冻结搜索预测的 CD、CL、CMz 五成员均值和样本标准差，以及事后 SU2 验证的 CD、CL、CMz、最大厚度/弦长和质量/可行性状态。未选中或质量验证失败时保留该行与状态，无法可信报告的数值留空，不改选其他设计。默认无选项的旧精度/风险图入口不变。
