# ipcHD · 高维独立性检验

`ipcHD` 是针对 Zhang 和 Zhu（2024）*Biometrika* 论文中改进投影相关（IPC）及其两种高维独立性检验（全样本 IPC 检验与带变量对筛选的 IPC-RCV 检验）的**非官方 R 包实现**。统计方法与理论均归属于原论文作者（DOI: [10.1093/biomet/asad070](https://doi.org/10.1093/biomet/asad070)），本课程项目组仅负责算法的代码实现、筛选加速与并行优化、R 包封装及模拟实验复现。输入数据每行是一对独立抽样的观测，`x`、`y` 可有不同的列数。

0.1.1 版将 IPC-RCV 的默认自动筛选尺度设为 `screening_scale = "joint"`。在每个训练半样本内，用整组 X、Y 行平方范数的中位数分别作为该侧所有边际评分的尺度。留出估计按所选列重算尺度。设置 `screening_scale = "marginal"` 可复现 0.1.0 版的逐变量尺度。显式指定的 `sigma2_x/y` 在对应侧的筛选和留出阶段均生效。这个默认值调整来自项目的尺度对照实验，作者原始模拟中的具体尺度约定仍待核实。

## 安装与示例

使用 R ≥ 4.1、可编译 R 源码包的 C++ 工具链及 `Rcpp`、`RcppArmadillo`。Windows 请使用与 R 版本相匹配的 Rtools。本次验证环境为 Windows 11、R 4.6.1、Rtools 4.5（GCC 14.3.0）、Rcpp 1.1.2 和 RcppArmadillo 15.6.0-1。

```r
install.packages(c("Rcpp", "RcppArmadillo"))
```

在项目根目录执行：

```sh
R CMD INSTALL .
R CMD build .
R CMD check --no-manual ipcHD_0.1.1.tar.gz
```

本机 PowerShell 中 R 未加入 PATH 时，可用完整路径执行。例如在项目根目录运行：

```powershell
& 'C:/Program Files/R/R-4.6.1/bin/R.exe' CMD INSTALL .
```

```r
library(ipcHD)
set.seed(17)
x <- matrix(rnorm(240), 30, 8)
y <- matrix(rnorm(180), 30, 6)
y[, 1] <- x[, 1]^2 + y[, 1]

ipc_estimate(x, y)$ipc2
ipc_test(x, y)
fit <- ipc_rcv_test(x, y, s = 3, seed = 42, threads = 2)
fit$details$fold1$selected$pairs
fit$details$fold1$selected$screening
fit$details$screening_scale
```

`ipc_rcv_test()` 的 `threads` 默认为 1。启用 OpenMP 的工具链可用多个线程评分，实际线程数记录在每折的 `threads_used` 中。缺少 OpenMP 时以单线程运行。设置 `screening = "reference"` 可运行原串行筛选；设置 `max_memory_mb` 可控制估算的工作内存预算。预算不足以容纳全部缓存时，先尝试分块，容不下最小缓存时退回原串行筛选。该预算覆盖估算的工作区，并非 R 进程峰值内存。

## 算法与验证

- `ipc_estimate()` 用角度矩阵的 U 中心化内积估计改进投影协方差与相关。有限样本的 `ipc2` 可以为负；常量输入等退化情形会报错。
- `ipc_test()` 和 `ipc_rcv_test()` 按论文定理 2 和定理 6 做右尾正态校准。低维、较小样本或筛选概率条件欠佳时，校准可能偏离名义水平。仅通过交互出现的依赖可能逃过边际筛选。
- 新筛选把每列的中心化角度矩阵压缩为严格下三角，并缓存归一化系数。原始循环在比较不同变量对时重建内层变量的矩阵；缓存放得下时，每列每折只需构造一次。筛选依然遍历所有变量对，点积成本仍为 \(O(pq(n/2)^2)\)。
- 并行路径把变量对分给多个线程，每个线程维护自己的前 `s` 对，再统一合并。相等分数按 x、y 列号依次升序。与原串行路径相比，浮点求和顺序不同，极接近的分数可能交换顺序。
- `tests/` 保留队友的小样本定义式和检查，另覆盖安装后接口、分块、并行、并列、内存回退及错误输入。直接运行测试时，先安装包，再从 `tests/` 执行 `Rscript check_functions.R`。

## 复现实验

### 包内基准与模拟

安装后在项目根目录执行。指定新的输出目录可以保留已有结果。

```sh
Rscript experiments/benchmark.R results/benchmark-new
Rscript experiments/simulate_paper.R quick 4 results/simulation-quick
Rscript experiments/simulate_paper.R full 4 results/simulation-full-new
```

计时脚本使用固定种子及固定样本分割，对原串行、缓存串行、2/4 线程和小内存分块设置预热后分别重复 10 次。计时覆盖整个 IPC-RCV 调用，数据生成、编译、绘图及正确性检查均在计时区间之外。脚本保存每一次测量、组内中位数与四分位数、实际线程数及缓存工作区的估算。

模拟脚本使用完全合成的数据。`full` 使用论文第 4.3 节的五组维数及每组 200 次重复，`course` 使用前四组维数，`quick` 用于检查执行。模拟报告两种 IPC 检验的拒绝率、Monte Carlo 标准误和 Wilson 区间。模型 II、III 按前 3 列有信号、其余为噪声解释，筛选数量取正文明确报告的 `s = 6`。完整模拟包含 4 种模型和 5 组维数，共有 4,000 组模拟数据、8,000 次检验调用。同一配置可从保留的原始记录续跑，脚本核对已安装包、脚本及设置的指纹。

0.1.1 默认整组尺度的基准和完整模拟位于 `results/benchmark-joint/`、`results/simulation-full-joint/`。旧版逐变量尺度汇总位于 `results/simulation-full/`，用于尺度对照。以下命令核对存档中的 8,000 条记录，并重建报告的表 2–3、图 1 及展示的功效图。

```sh
Rscript experiments/validate_scale_revision.R
Rscript experiments/render_tables.R
```

如果已经运行上面写入新目录的基准和完整模拟，可显式选择新结果。重新制表会更新报告和展示所用的图表文件。

```sh
Rscript experiments/validate_scale_revision.R results/simulation-full-new
Rscript experiments/render_tables.R results/benchmark-new results/simulation-full-new
```

验证汇总写入所选模拟目录下的 `validation.csv`。核对内容包括 8,000 条记录的数据及分割种子、4,000 条基础 IPC 结果，以及 600 条 500 维 IPC-RCV 结果与独立尺度诊断的一致性。完整主模拟在报告所列机器上用 4 个评分线程约需 3.8 分钟。0.1.1 的包检查见 `results/package-check-0.1.1.txt`。

### 筛选尺度核查

以下核查保留了旧版尺度的分析过程。旧版在模型 III、$d=500$ 时的 IPC-RCV 经验功效为 8.0%，论文表 2 为 88%。运行 `Rscript experiments/diagnose_screening.R` 可重做漏选诊断和一个高维样本的原串行核对，脚本显式使用 `screening_scale="marginal"`。诊断逐折记录真实匹配分数、前六名的最低分、真实信号入选情况和已知信号时的留出检验结果，记录见 `results/screening-diagnosis/`。

运行 `Rscript experiments/audit_screening.R` 可独立复核筛选。纯 R 参考实现按论文的互异索引求和计算得分，分别核对 16 个已存档模拟、32 折的全部候选得分、前六对、尺度、留出统计量和最终 p 值。模型 III、IV 在 500 维的首个样本另用原串行筛选核对。结果见 `results/screening-audit/`。复核验证的是项目所记录的模拟设置和实现，作者的完整实验设置仍待查证。

运行 `Rscript experiments/audit_simulation.R` 可核对模拟生成与汇总。脚本从仓库内存档的原始模拟脚本 `experiments/reference_simulate_paper.R` 提取实际生成器，以独立 AR(1) 递推生成相同随机输入下的 40 组数据，并核对全部 8,000 条拒绝标记、40 格汇总和种子唯一性。结果见 `results/simulation-audit/`。在本次明确记录的模型设定下，检查通过。

运行 `Rscript experiments/audit_preprocessing.R 新目录` 可做预处理敏感性实验。使用原实验中模型 I、III、IV 在 500 维的前 50 次数据和分割，比较原始数据、按已知总体均值中心化、样本中心化及样本标准化，共 600 次 IPC-RCV 调用。模型 III 的经验功效依次为 4%、6%、12%、8%，模型 IV 为 38%、28%、42%、44%。原始数据一列是这 50 次子样本的结果，与 200 次完整模拟的结果须分别解读。替代预处理采用全样本操作，作为探索性设置对照；作者实际预处理仍待核实。原始记录和 Wilson 区间见 `results/preprocessing-audit/`。

运行 `Rscript experiments/audit_conventions.R 新目录 20` 可对照 U/V 筛选、固定尺度与整组尺度。V 统计量只替换筛选得分，留出估计仍使用 U 统计量。该 20 次诊断没有发现 V 筛选或固定尺度 1 能解释功效差距，但发现整组筛选尺度会显著改变结果。

运行 `Rscript experiments/audit_conventions.R results/pooled-scale-audit 200 pooled_screen` 可复现整组尺度对照。该设置对每个训练半样本，先分别计算整组 X、Y 的行平方范数中位数，将这两个尺度用于所有边际变量对评分；留出步骤按入选列重算尺度。数据、分割、前六对数量及检验校准与原始实验相同。在 500 维的相同 200 次重复中，模型 I 的拒绝率由 6% 变为 5%，模型 III 的功效由 8% 变为 96%，模型 IV 的功效由 47.5% 变为 90.5%。模型 III、IV 的 400 个训练半样本都至少选入一个真实匹配对。记录及 Wilson 区间位于 `results/pooled-scale-audit/`。

对照说明边际筛选使用逐变量尺度或整组尺度是一个会改变统计结果的实现约定。原始代码用的是逐变量尺度。对一维观测，角度核可写为两个 `atan(z/sigma)` 之差的绝对值；当尺度很大时，它趋近于缩放的绝对距离，因此可能显著改变非线性变量对的排名。运行 `Rscript experiments/verify_pooled_scale.R` 用包的原有角度核重新核对三个模型的首尾样本，六例的 p 值最大差为约 `2.22e-16`。诊断用 C++ 核心还通过了小样本的独立 U/V 得分核对。

整组尺度结果与论文表 2 的模型 III 88%、模型 IV 83% 仍有差距。2026 年 11 月 20 日查阅期刊目录和作者主页时，期刊补充材料入口返回访问错误，未取得作者原始实验代码。检索到的第三方 `Chia202/projCorr` 项目声明按正文重建方法，其作者与论文作者不同，采用逐变量尺度，未提供可确认原始实验设置的证据。此处对照结果用于定位差异，作者的实际尺度约定仍待核实。[期刊目录](https://academic.oup.com/biomet/issue/111/3) · [作者主页](https://zhangyaowucp.github.io/) · [第三方实现说明](https://github.com/Chia202/projCorr/blob/c2d751c1f5e91647260084beed465ab3e8233896/README.md)

### 独立加速原型

包内缓存和 OpenMP 评分对应报告表 2，独立原型对应报告第 8 节、图 2 和表 4。原型包含一维 `atan` 核、AVX2/FMA 矩阵乘微内核和 Huo–Székely 的 $O(m\log m)$ 筛选。第 7 阶段比较两种原型的分派边界，并在单独的 40 MiB 预算实验中记录工作区和耗时，第 8 阶段比较完整检验，第 9 阶段从主模拟存档的种子重建 400 组 500 维合成数据并逐次核对结果。第 9 阶段的耗时是每个配置对该批数据的一轮测量。

**从存档重制加速图表**。在仓库根目录运行以下命令。第一个脚本生成 `report/accel_table_rows.tex` 和 `report/accel_summary.pdf`，后两个在存档目录下生成各阶段的诊断图。

```sh
Rscript experiments/acceleration/render_report_accel_fig.R
Rscript experiments/acceleration/stage5_plots.R
Rscript experiments/acceleration/stage9_plots.R
```

**重新运行第 7–9 阶段**。先安装 `ipcHD 0.1.1`，再在仓库根目录执行。原型需要支持 OpenMP 和 `-march=native` 的 GCC 工具链，复查 AVX2/FMA 的实测性能需要支持这些指令的 CPU。存档环境为 Intel Core Ultra 9 285H、Windows 11、R 4.6.1、Rtools 4.5、GCC 14.3.0，使用系统默认参考版 Rblas。第 7 阶段网格中最大的一份角度核缓存约 857 MiB，运行时另需矩阵和 R 进程的内存。存档中第 9 阶段三种配置的纯检验时间依次约为 159、23 和 24 秒，另外执行一次共享数据生成及编译。

```powershell
$env:IPCHD_ACCEL_RESULTS = "results/acceleration-rerun"
$env:OMP_DYNAMIC = "FALSE"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
Rscript experiments/acceleration/stage7_2d_crossover.R
Rscript experiments/acceleration/stage7_lowmem.R
Rscript experiments/acceleration/stage8_e2e_adaptive.R
Rscript experiments/acceleration/stage9_real_sim.R
Rscript experiments/acceleration/render_report_accel_fig.R
Remove-Item Env:IPCHD_ACCEL_RESULTS
```

实验脚本默认把新结果写至 `results/acceleration-rerun/`，绘图脚本默认读取 `results/acceleration/`。设置 `IPCHD_ACCEL_RESULTS` 后，两类脚本使用指定的同一个目录。第 9 阶段读取随项目交付的 `results/simulation-full-joint/raw_results.csv` 获取固定种子。用新结果制表后，报告和展示中的存档耗时解读需同步更新。

如需重跑早期消融，在上述相同环境下执行下列命令。绘制新一轮的六张诊断图时，应在同一输出目录中备齐第 0–9 阶段记录，再运行 `stage5_plots.R` 和 `stage9_plots.R`。

```sh
Rscript experiments/acceleration/stage0_profile.R
Rscript experiments/acceleration/stage1_v1_v2.R O2
Rscript experiments/acceleration/stage1_v1_v2.R O3native
Rscript experiments/acceleration/stage2_v3_gemm.R
Rscript experiments/acceleration/stage3_v4_nlogn.R
Rscript experiments/acceleration/stage4_estimate.R
Rscript experiments/acceleration/stage6_v3_tuning.R O2portable
Rscript experiments/acceleration/stage6_v3_tuning.R O3native
```

### 编译报告和展示稿

从仓库根目录使用存档生成报告和展示的图表，再在 `report/` 运行 XeLaTeX。以下命令需要 TeX Live、`latexmk` 和 `ctex` 所用的中文字体。仓库版本的展示入口为 `report/slides.tex`。

```sh
Rscript experiments/render_tables.R
Rscript experiments/acceleration/render_report_accel_fig.R
cd report
latexmk -xelatex -interaction=nonstopmode -halt-on-error report.tex slides.tex
```

## 项目成员、分工、来源与 AI 使用声明

### 成员与分工

- **王安仪**（学号：`2026001423`，邮箱：`2026001423@ruc.edu.cn`）：负责核心统计函数（`ipc_estimate()`、`ipc_test()`、`ipc_rcv_test()`）的算法实现与 RcppArmadillo 串行核心、小样本纯 R 定义式参考与基础正确性检验，以及相关部分的report和ppt撰写。
- **秦兆莹**（学号：`2026001421`，邮箱：`2026001421@ruc.edu.cn`）：负责筛选阶段的角度核缓存与内存分块加速优化、OpenMP 多线程并行评分、性能基准与尺度敏感性等对照实验、 `ipcHD` R 包封装以及相关部分的report和ppt撰写。

### 外部代码、数据与许可说明

- 统计方法与模拟框架依据 Zhang 和 Zhu（2024）*Biometrika* 论文（DOI: `10.1093/biomet/asad070`），所有核心统计计算、筛选加速与实验脚本均为小组成员自行编写实现（未直接复用第三方 IPC 代码库），具体开发演进过程保留在 Git 提交历史中。
- 实验所用数据全部由脚本按固定随机种子合成生成，无外部隐私或受限数据。
- 包依赖的底层框架为 `Rcpp` 和 `RcppArmadillo`，各自遵循其相应开源许可；本项目源码采用 MIT 许可（见 [LICENSE](LICENSE)）。

### AI 工具使用声明

- **使用工具**：Codex。
- **主要用途**：辅助查阅与编写 R/C++ 代码、R 包结构封装与文档整理、实验与审计脚本编写及实验结果汇总分析。
- **验证方式**：所有核心代码与实验结论均由两位成员审查确认，并通过小样本纯 R 四重求和定义式核对、固定样本分割下原串行/缓存/分块/多线程路径逐项一致性测试、`R CMD check --no-manual` 实际编译检查进行验证。模拟部分使用 4,000 组模拟数据、8,000 次检验调用，并开展了尺度对照实验。两位成员均能独立解释所提交的核心代码与实验结果。

### 仓库信息

- **GitHub 仓库链接**：<https://github.com/qinzhaoy/ipcHD>
- **最终提交 Commit ID**：`53b4698`（代码、实验与报告定稿提交；其后仅于 `main` 分支补充本节仓库链接与 Commit ID 说明）
