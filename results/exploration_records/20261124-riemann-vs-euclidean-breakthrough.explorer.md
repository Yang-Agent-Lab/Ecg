# 下一轮探索建议｜干净 10 秒多导联 ECG 短记录上打破“仿射不变 vs 干净落后”与“黎曼与欧氏打平”双重几何瓶颈

本探索建议面向当前已定位的尖锐几何矛盾：一方面，真实 $8\times 8$ 协方差的记录内目标收缩 AIRM 虽已实现严格 $GL(8)$ 仿射不变（漂移 $10^{-14}\sim 6\times 10^{-10}$，扰动衰减 `+0.00 pp`）并在 INCART 创历史新高（AP `0.9695`，相对 RR `+3.73 pp, p=0.0004`），但无论低收缩（$\alpha=0.05$）还是强收缩/Huber 压缩（$\alpha=0.25/0.35$）在干净短记录深度融合上均落后既有 `corr40_le` `1.0–2.9 pp`（0/6 种子正）且相对同维欧氏跨零；另一方面，既有 `corr40_le` 在干净短记录最强（Inception1D `0.7665`、ResNet `0.7222`），却因强向单位阵收缩（$\alpha=0.15$）导致曲率平缓、在干净数据上与欧氏几乎打平（`+0.04 pp, p=0.84`），且在仿射导联混合下仍衰减 `-0.32 ~ -0.61 pp`。

以下 3 个候选方向严格避开在跑的 `GBWAtt-AIRM`（KDD 2026）与已证伪的 `SCORE` 及记录级 $\alpha=0.25$ Huber 压缩，分别对应**相邻微调、换机制、大胆架构尝试**，全部锚定 **2026-05-24 至 2026-11-24** 半年窗口内经原文核验的跨领域顶会/arXiv 文献，且均严格限定在冻结开发 T/V（7,112 条，E 与 Georgia 保持封存）上可执行与可证伪。本文件为探索研究员建议，采纳与否由 CEO 写入项目卡。

## 总览对比表

| 方向 | 类别 | 针对的核心病根 | 真实文献与精确日期（跨领域，均已核验） | LJ 48GB GPU 估算成本 | 预期收益 | 严格证伪条件 | 建议优先级 |
|---|---|---|---|---|---|---|---|
| **1. 全秩相关流形内蕴负曲率几何（PHCM 双曲 Cholesky + LSM/OLM 商流形度量）替代平坦 `logm(corr)`** | 相邻微调 | 病根 A：`corr40_le` 用 `logm(0.85R+0.15I)` 把 28 维相关流形拉出到 36 维 SPD 并强收缩平坦化，致干净数据与欧氏打平（`+0.04 pp`） | Ziheng Chen 等，*Riemannian Networks over Full-Rank Correlation Matrices*，**ICML 2026**（arXiv v1 `2026-05-18`，PMLR v306 正式发表 `2026-09-29`）；[arXiv:2605.19073](https://arxiv.org/abs/2605.19073) · [PMLR](https://proceedings.mlr.press/v306/chen26fb.html) | 复用双主干冻结缓存；CPU 特征 3–8 分钟 + GPU 10–25 分钟（显存 2–4 GB，单种子筛 5 分钟内） | 保留逐导联正增益严格不变（`0.00 pp` 衰减），借 Poincaré 边界负曲率拉伸在干净短记录超越 `corr40_le`（`+0.5~1.5 pp`）并相对同低收缩欧氏拉开统计正向差距（`≥ +0.8 pp`） | 在低收缩 $\alpha\in\{0.01,0.03,0.05\}$ 全扫下，PHCM/LSM/OLM 均未能相对同收缩欧氏提升 `≥ +0.5 pp` 或均落后既有 `corr40_le`（正向种子 `< 4/6`） | **1（立即可与 GBWAtt 并行快验）** |
| **2. 心脏偶极子低秩主子空间分解（$8\to r\in\{3,4\}$ 良态 SPD + Grassmann 偏转）与内蕴黎曼平行移动 QRS–ST-T 交叉协方差** | 换机制 | 病根 B：8×8 真协方差中位条件数 `27,567` 使 5 维噪声零空间经 AIRM 白化被“噪声除以噪声”放大（占 83% 切空间自由度）；且 QRS 与 ST-T 被割裂，丢失室早继发性反向复极耦合（难分绍宁高心率假阳性） | Carlos Soto 等，*Intrinsic Riemannian Cross-covariance for Manifold-valued Random Objects*，**NeurIPS 2026**（arXiv v1 `2026-06-08` / v2 `2026-06-10`）；[arXiv:2606.10212](https://arxiv.org/abs/2606.10212) | 复用双主干冻结缓存；CPU 16 核预计算 15–30 分钟 + GPU 20–40 分钟（显存 2–6 GB）；同步含 INCART 五折 CPU 5 分钟 | 消除 5 维噪声放大将条件数压至 $O(10^1)$，补齐 QRS–ST-T 继发性反相耦合，在干净三主队列汇总超越 `corr40_le`（目标 `+0.8~2.0 pp`）且重点改善绍兴＋宁波高心率假阳性，同时相对同低秩欧氏与无平行移动对照稳定胜出 | 在 $r\in\{3,4\}$ 下，良态偶极子 AIRM + 平行移动交叉协方差相对同低秩欧氏对照差 `≤ 0`（或正向种子 `< 4/6`），且相对无平行移动 / ST-T 搏错配对照均无正向增量 | **1（核心机制突破，与方向 1 并列首选）** |
| **3. Stiefel 跨注意力子空间路由双线性 SPD 网络（SCAP-SPDNet）＋ 内蕴黎曼变换与流形间隔对比学习** | 大胆架构尝试 | 病根 C：静态无监督几何特征提取器与单一投影滤波器存在跨患者/跨中心心脏电轴“容量天花板”，几何仅作静态输入未参与监督表示学习 | Isabella C. Maia 等，*Escaping the Capacity Ceiling: Routing on the Stiefel Manifold for Bilinear SPD Layers*（arXiv v1 `2026-05-29` / v2 `2026-10-02`），[arXiv:2605.31043](https://arxiv.org/abs/2605.31043)；配套内蕴层：Ziheng Chen，*Building Transformation Layers for Riemannian Neural Networks*，**NeurIPS 2026**（`2026-09-28` / `09-29`），[arXiv:2609.35436](https://arxiv.org/abs/2609.35436) · [RieTrans](https://github.com/GitZH-Chen/RieTrans) | 复用 GBWAtt 产出的 Inception1D 逐搏缓存 `hb` 与 `P_k`；6 种子 × 3 折 × 4 架构臂约 60–140 GPU 分钟（显存 4–10 GB） | 端到端学习 $K$ 组心脏偶极子 Stiefel 专家滤波器并对每条记录动态路由降维至良态 $3\times 3 / 4\times 4$ SPD，叠加流形间隔对比目标压紧窦速阴性簇、推远异位室早搏，力争同时超越 `corr40_le`、`GBWAtt-AIRM` 与同参欧氏路由（`≥ +1.0 pp`） | 路由未崩塌（归一化熵 `> 0.35`）且训练收敛条件下，6 种子汇总仍不优于同参欧氏路由投影 `scap_euc_proj`（差 `≤ 0` 或正向种子 `< 4/6`）或未超越 `corr40_le` / `GBWAtt-AIRM` | **2（紧接 GBWAtt-AIRM 判定后按其逐搏缓存无缝接入）** |

---

## 核心根因复盘：为何过去两批出现双重几何僵局

结合 [真实协方差 AIRM 判定](20261124-airm-record-targeted-cov-6seed.md#判定)、[SCORE 与强收缩 AIRM 判定](20261124-score-and-conditioned-airm-6seed.md#判定) 以及源码核对，过去两批的阴性结果并非说明“黎曼几何在干净短记录上无效”，而是精确暴露了三个结构性错配：

1. **平坦化的伪相关几何（解释矛盾 #2）**：现有 `corr40_le` 在 [riem_component_shrinkage_6seed_20261123.py](../../.scratch/riem_component_shrinkage_6seed_20261123.py#L115-L118) 中对 $8\times 8$ 相关矩阵执行 `logm(0.85 * R_k + 0.15 * I)`。然而全秩相关流形 $\mathrm{Cor}^+(8) \cong \mathcal{S}_{++}^8 / \mathrm{Diag}_+(8)$ 是 **28 维**带单位对角约束的商流形：`logm` 既破坏单位对角线（硬塞进 8 个伪对角自由度），又因 $\alpha=0.15$ 强向 $I_8$ 收缩将特征值压紧在单位阵附近，使 $\log(R_k) \approx R_k - I$ 退化为近似线性映射，因而与同收缩欧氏 Frobenius 距离几乎等价（`+0.04 pp, p=0.84`）。
2. **5 维噪声零空间的“噪声除以噪声”放大（解释矛盾 #1）**：7,112 条短记录的 QRS 8×8 真实协方差中位条件数达 **27,567**（p90=97,138）。物理上，12 导联体表心电由 3 维心脏电偶极子主导，其余 5 维近似为肌电、基线漂移与电极接触噪声零空间。在 8 维全空间执行 AIRM 白化 $M_{\mathrm{rec}}^{-1/2}\hat{C}_k M_{\mathrm{rec}}^{-1/2}$ 时，无论 $\alpha=0.05$ 还是 $\alpha=0.25$，5 个噪声方向都被 $M_{\mathrm{rec}}^{-1/2}$ 强行归一到单位量级（拿单搏噪声除以记录平均噪声），赋予噪声零空间与 3 维心脏主电轴完全等同的切空间权重（占 36 维对称切空间自由度的 $1 - 6/36 = 83.3\%$），直接淹没短记录中 1–2 个室早搏的真实电轴偏转；强行加 Huber 压缩又把仅存的真实室早离群峰一并削平（Inception1D 进一步跌至 `0.7377`，显著劣于 `corr40_le` `-2.88 pp, p=0.0486`）。
3. **QRS 与 ST-T 几何割裂 + 静态投影容量天花板**：既有 40 维与 43 维特征都将 QRS 和 ST-T 拆成两组互不交互的距离标量，丢失了室早最特异的电生理机制——**继发性 ST-T 反向复极耦合**（QRS 异常方向与 ST-T 异常方向强烈反向协同，恰可用于剥离绍兴＋宁波前 20 位高心率/高振幅窦速/房速假阳性，见 [airm_record_targeted_cov_6seed_20261124.py](../../.scratch/airm_record_targeted_cov_6seed_20261124.py#L813-L847) 诊断）；同时，静态无监督特征无法针对跨中心/跨患者旋转的心脏偶极子朝向自适应切换投影子空间。

---

## 方向 1（相邻微调）：全秩相关流形内蕴负曲率几何（PHCM 双曲 Cholesky + LSM/OLM 商流形度量）替代平坦 `logm(corr)`

### 1. 文献核验与跨领域迁移依据
- **核心文献**：Ziheng Chen, Xiaojun Wu, Bernhard Schölkopf, Nicu Sebe, *Riemannian Networks over Full-Rank Correlation Matrices*, **ICML 2026**（arXiv v1 首次公开：`2026-05-18`，[arXiv:2605.19073](https://arxiv.org/abs/2605.19073)；PMLR v306 正式发表：`2026-09-29`，[PMLR v306 `chen26fb`](https://proceedings.mlr.press/v306/chen26fb.html)）。论文原应用领域为骨架动作识别、视觉手势与通用雷达/图像协方差基准（非 ECG 任务），系统构建了全秩相关流形 $\mathrm{Cor}^+(n)$ 上 5 种内蕴黎曼度量（ECM、LECM、**PHCM**、**OLM**、**LSM**）及对应网络层，证明在归一化二阶矩阵上原生相关流形几何一致优于将其视作普通 SPD 的基准。
- **代码核验状态**：截至 2026-11-24，作者 GitHub 主页（`GitZH-Chen`）公开了同系列 NeurIPS 2026 仓库 [RieTrans](https://github.com/GitZH-Chen/RieTrans) 与 ICLR 2026 仓库 [PCM_BWCM](https://github.com/GitZH-Chen/PCM_BWCM)（均 HTTP 200），`CorNets` 独立仓库尚未公开（HTTP 404），但 [arXiv:2605.19073 §2 & §4.1](https://arxiv.org/html/2605.19073) 给出了 PHCM、OLM、LSM 的完整闭式定义与推导，纯 NumPy/SciPy 双精度实现不足 60 行。

### 2. 数学原理与信息流
本方向保留既有 40 维统计模板和 `SingleConcatHead`，**仅替换矩阵流形几何映射**，直击 `corr40_le` 在干净数据上因强收缩平坦化导致与欧氏打平的病根：

1. **低收缩保持边界高曲率**：对每搏去均值 8 独立导联窗计算相关矩阵 $R_k = \mathbb{D}(C_k)^{-1/2} C_k \mathbb{D}(C_k)^{-1/2}$，仅施加极小正定保护收缩 $\hat{R}_k = (1-\alpha) R_k + \alpha I_8$，扫描 $\alpha \in \{0.01, 0.03, 0.05\}$（对比原 $\alpha=0.15$）。由于相关矩阵天然固定对角线为 1，不会出现 8×8 真实协方差的量级跨度爆炸。
2. **主测几何 — Poly-Hyperbolic-Cholesky Metric（PHCM，恒定负曲率 $-1$ 非平坦几何）**：
   - 按 [arXiv:2605.19073 §4.1 Proposition 4.1](https://arxiv.org/html/2605.19073)，对 $\hat{R}_k \in \mathrm{Cor}^+(8)$ 做单位行范数下三角 Cholesky 分解 $\hat{R}_k = L_k L_k^\top$（$L_k \in \mathcal{L}_1^8$，第 $i$ 行 $h_{i-1} = (L_{i,1}, \dots, L_{i,i})^\top$ 严格落在开放单位半球 $\mathrm{H}\mathbb{S}^{i-1}$，$i=2,\dots,8$）。
   - 经双曲球极等距映射 $\Psi_m(x, x_{m+1}) = \frac{x}{1 + x_{m+1}} \in \mathbb{P}^m$（$m=1,\dots,7$），将 $\hat{R}_k$ 精确无损地映射为 **7 个 Poincaré 球的乘积点** $y^{(k)} = (y_1^{(k)}, \dots, y_7^{(k)}) \in \mathbb{PP}^7 = \prod_{m=1}^7 \mathbb{P}^m$（总维数 $\sum_{m=1}^7 m = 28$，零冗余对角维度）。
   - 两搏测地距离为：
     $$d_{\mathrm{PHCM}}(\hat{R}_a, \hat{R}_b) = \sqrt{\sum_{m=1}^{7} \left[\operatorname{arccosh}\!\left(1 + \frac{2\|y_m^{(a)} - y_m^{(b)}\|_2^2}{(1-\|y_m^{(a)}\|_2^2)(1-\|y_m^{(b)}\|_2^2)}\right)\right]^2}$$
   - **为何能在干净短记录上打破“黎曼与欧氏打平”**：当室早导致多导联高度反相或强相干（$|r_{ij}|\to 1$，接近 elliptope 边界 $L_{ii}\to 0 \Leftrightarrow \|y_m\|_2 \to 1$）时，欧氏距离与强收缩 `logm` 已压缩饱和，而 Poincaré 球的双曲度量在边界呈**指数级分辨拉伸**，能显著放大孤立异位室早搏相对窦性主簇的几何信噪比。
   - **导联序对称化**：Cholesky 分解依赖导联顺序；除默认 `[I, II, V1..V6]` 外，同步构造 4 组固定循环置换的均值距离 `PHCM-sym`，避免导联排序偶然性。
   - **留一中心偏离**：在每个 Poincaré 球 $\mathbb{P}^m$ 上用闭式 Einstein 中点（或 Möbius 均值）计算留一中心 $\bar{y}_{m,-k}$，取代欧氏算术均值，输出与 `within_record_11d_features` 同构的记录内偏离、集群双峰/SNR、ST-T 偏离与相对能量 40 维向量。
3. **平行内蕴商流形对照 — LSM（Log-Scaled Metric）与 OLM（Off-Log Metric）**：
   - **LSM**（Thanwerdas 2024 / Chen 等 ICML 2026 §2）：在商流形 $\mathcal{S}_{++}^8 / \mathrm{Diag}_+(8)$ 上通过唯一对角缩放双射 $\mathrm{Log}^\star: \mathrm{Cor}^+(8) \to \mathrm{Row}_0(8)$（每搏 6–8 步双精度 Newton 求解正对角矩阵 $D_k$ 使 $\log(D_k \hat{R}_k D_k)$ 行和为零），同时具备**逐导联正增益严格不变、导联置换严格不变、以及逆一致性（inverse-consistent）**，且无冗余对角自由度。
   - **OLM**：映射至 28 维零对角对称阵空间 $\mathrm{Hol}(8)$，专门剥离“去掉 `logm` 的 8 个伪对角自由度”与“PHCM 真实负曲率”各自的作用。
4. **物理不变群边界（明确声明）**：PHCM / LSM / OLM 均对任意逐导联正增益缩放 $D \in \mathrm{Diag}_+(8)$ 严格 0 误差不变（$R_k(DX) = R_k(X)$），但不对非对角线性导联混合 $W \in GL(8)$ 不变（后者由方向 2 支 B 与方向 3 承担）。

### 3. 与现有冻结缓存/代码的精确接点
- **特征提取接点**：直接基于 [riem_component_shrinkage_6seed_20261123.py](../../.scratch/riem_component_shrinkage_6seed_20261123.py#L63-L161) 的 `extract_shrinkage_cache`，完全沿用相同的 `highpass`、`detect_r`、`SELECT = [0,1,6,7,8,9,10,11]`、QRS 窗 `[-10,+15]`（25 点 @100Hz）、ST-T 窗 `[+15,+45]`（30 点 @100Hz）与 `MAX_BEATS=32` 切搏逻辑；仅将第 115–138 行的 `riemann.logm(c15)` 与 [beat_riemann_gated_dl_20261123.py](../../.scratch/beat_riemann_gated_dl_20261123.py#L54-L86) 的欧氏 `pdist` 替换为 `pdist_phcm / pdist_lsm / pdist_olm`（并在 8 导联行偏离维保留各 Poincaré 分量 / 行范数偏离以维持严格 40 维同构）。
- **冻结主干与训练接点**：零 Stage 1 重训，直接加载 LJ 上已缓存的 Inception1D（`s1_seed{101..106}_{held}.npz`）和 1D-ResNet（`s1_resnet_seed{101..106}_{held}.npz`）表征，调用 [airm_record_targeted_cov_6seed_20261124.py](../../.scratch/airm_record_targeted_cov_6seed_20261124.py#L851-L911) 的 `train_stage2_on_frozen`（同构 `SingleConcatHead` + AdamW `lr=1e-3, wd=1e-2` + 非目标 V 单温度校准）与 [sample_perturbations](../../.scratch/airm_record_targeted_cov_6seed_20261124.py#L412-L430) 的逐导联增益/仿射扰动评测。

### 4. 必须配备的欧氏/打假对照
1. **`corr40_euc_low`**：完全相同低收缩 $\alpha$ 下的 40 维欧氏相关阵对照（核心配对裁判：直接检验非平坦负曲率是否胜过欧氏）。
2. **`corr40_le_low`**：完全相同低收缩 $\alpha$ 下的旧 `logm` 相关阵对照（剥离“降低收缩 $\alpha$”与“更换 PHCM/LSM 内蕴相关几何”的贡献）。
3. **`corr40_le`（既有 $\alpha=0.15$ 最优 `0.7665 / 0.7222`）**、**`stage2_global_only`** 与 **`stage1_base`**：固定参照基线。
4. **INCART 32 人五折同步对照**：同口径对比 `RR_rel + PHCM` vs `RR_rel + corr_le` vs `RR_rel + corr_euc`（验证在搏级强信噪比任务上是否同样拉开相对欧氏的距离）。

### 5. 成功与证伪标准
- **成功**：① Smoke 断言 7,112 条 0 NaN/Inf、逐导联 0.5×–2.0× 随机增益下特征漂移 `< 1e-10`、预测 AP 衰减 `+0.00 pp`、GPU 确定性差 `0.000e+00`；② 在双主干 6 种子（101–106）`pooled_3main` 干净评估上，PHCM（或 `PHCM-sym` / LSM）超过既有 `corr40_le`（Inception1D `> 0.7665`、ResNet `> 0.7222`，正向种子 $\ge 5/6$）**且**相对同低收缩欧氏 `corr40_euc_low` 取得可复现正向优势（差值 $\ge +0.8\text{ pp}$，正向种子 $\ge 5/6$，10,000 次患者重采样 95% CI 不跨零或 $p < 0.05$），Brier 与 EqTP 不劣于 `corr40_le`。
- **证伪**：若在 $\alpha \in \{0.01, 0.03, 0.05\}$ 全扫下，PHCM、LSM、OLM 均未能相对同低收缩欧氏 `corr40_euc_low` 取得 $\ge +0.5\text{ pp}$ 增量（或均落后于既有 `corr40_le`、正向种子 $< 4/6$），则证伪“仅靠在记录级 40 维标量汇总中替换相关流形度量即可打破黎曼-欧氏打平”的假设，关闭此类记录级标量微调。

---

## 方向 2（换机制）：心脏偶极子低秩主子空间分解（$8\to r\in\{3,4\}$ 良态 SPD + Grassmann 偏转）与内蕴黎曼平行移动 QRS–ST-T 交叉协方差

### 1. 文献核验与跨领域迁移依据
- **核心文献**：Carlos Soto, Cheng Wang, Yujing Huang, Xiaoyu Chen, *Intrinsic Riemannian Cross-covariance for Manifold-valued Random Objects*, **NeurIPS 2026**（arXiv v1 `2026-06-08` / v2 `2026-06-10`，[arXiv:2606.10212](https://arxiv.org/abs/2606.10212)，NeurIPS 2026 收录页经 `neurips.cc` 核验）。论文原领域为流形统计学与非欧氏对象依赖建模（在球面、AIRM-SPD 流形模拟及 Kendall 形状空间心脏瓣膜形变上验证，非 ECG 室早检测）。
- **核心理论价值**：原文 §3.1 Definition 3.3 与 Theorem 3.6 证明，对非线性负曲率流形（特别是 AIRM 下的 SPD 流形 $\mathcal{P}_d$）上的一对随机对象 $(X, Y)$，直接在任意固定基点做切空间内积会产生严重基点偏差（§4.2 实测常规 A&P 估计标准误 `SE ≈ 0.15`），而先分别在各自 Fréchet 均值 $\mu, \nu$ 取对数映射、再沿唯一测地线做**平行移动（Parallel Transport）**至共同切空间构造交叉协方差，可做到严格**基点无关（footpoint-invariant，`SE ≈ 0.008`）**、保内积等距且渐近一致正态。
- **代码核验状态**：截至 2026-11-24，arXiv 元数据未附独立 GitHub 仓库，但 [arXiv:2606.10212 §3.1 & §4.2](https://arxiv.org/html/2606.10212) 给出了 AIRM 下平行移动交叉协方差的完整闭式公式，可直接基于本项目 [riemann.py](../../riemann-ecg/src/riemann.py#L43-L112) 的双精度矩阵运算严格实现。

### 2. 数学原理与信息流（两级物理-几何协同，支持逐项消融）

#### 第一级：切除 5 维噪声零空间——记录内心脏偶极子低秩 SPD 投影（$8 \to r\in\{3,4\}$）+ Grassmann 平面偏转
不再对条件数 27,567 的 8×8 全矩阵做暴力收缩或 8 维 AIRM 白化，而是直接顺应心脏 3D 电偶极子的低秩物理本质，提供**两条严格界定不变群的并行支路**：

- **主支 A（高信噪比偶极子核心 SPD + Grassmann 偏转，严格逐导联正增益不变）**：
  1. 对单条记录 $M$ 个有效搏的逐导联归一化信号（零增益敏感）计算每搏去均值相关阵 $R_k$ 及记录均值 $R_{\mathrm{rec}} = \frac{1}{M}\sum_k R_k$，取 $R_{\mathrm{rec}}$ 的前 $r \in \{3, 4\}$ 个主特征向量 $U_r \in \mathrm{St}(8, r)$（张成该患者此 10 秒记录的正常主偶极子子空间）及正交补 $U_\perp \in \mathrm{St}(8, 8-r)$。
  2. 将每搏投影为**良态 $r\times r$ 偶极子核心 SPD 矩阵**：
     $$P_k^{\mathrm{QRS}} = U_r^\top R_k^{\mathrm{QRS}} U_r + 10^{-3} I_r \in \mathcal{S}_{++}^r, \qquad P_k^{\mathrm{STT}} = U_r^\top R_k^{\mathrm{STT}} U_r + 10^{-3} I_r \in \mathcal{S}_{++}^r$$
     此时 $P_k \in \mathcal{S}_{++}^r$ 的条件数从 `27,567` 骤降至 $O(10^0\sim 10^1)$，**彻底消除 5 维“噪声除以噪声”放大**，使 AIRM 可以在极弱正则（$10^{-3}$）下忠实呈现心脏 3D 偶极子电轴旋转与形状扩张的真实非欧氏曲率！
  3. 同步提取 5 维正交补空间中携带的**异位搏“出平面”几何信号**（防止降维丢失逃逸出正常 3D 平面的室早信息）：
     - **偶极子逃逸能比** $\eta_k = \frac{\mathrm{tr}(U_\perp^\top R_k U_\perp)}{\mathrm{tr}(R_k)}$（正常窦性搏紧贴主平面 $\eta_k$ 低，异位室早常偏离正常 3D 偶极子平面产生尖峰）；
     - **Grassmann 主子空间测地偏转角**：对每搏 $R_k$ 取其自身前 $r$ 个特征向量 $U_r^{(k)}$，计算与记录主子空间 $U_r$ 在 Grassmann 流形 $\mathrm{Gr}(r, 8)$ 上的测地距离 $d_{\mathrm{Gr}}(U_r^{(k)}, U_r) = \|\arccos(\sigma(U_r^{(k)\top} U_r))\|_2$ 及最大主角 $\theta_{\max, k}$。
- **对照支 B（严格 $GL(8)$ 仿射不变 Tangent-PCA 低秩截断，检验仿射零衰减上限）**：
  - 保留 `airm_record_targeted_cov_6seed_20261124.py` 的记录内目标收缩真协方差 $\hat{C}_k$ 与同余等变 Karcher 均值 $M_{\mathrm{rec}}$，白化得切矩阵 $S_k = \log(M_{\mathrm{rec}}^{-1/2}\hat{C}_k M_{\mathrm{rec}}^{-1/2})$。注意在 $W\in GL(8)$ 下，$S_k \mapsto Q S_k Q^\top$（统一正交共轭），故对每搏对 $S_k$ 构造记录级总切协方差 $G_S = \frac{1}{M}\sum_k S_k^2$（严格正交协变！）并取其前 $r$ 个最大方差本征方向 $Q_r \in \mathrm{St}(8, r)$ 投影得 $\tilde{S}_k^{(r)} = Q_r^\top S_k Q_r \in \mathrm{Sym}(r)$——**数学上严格保持 $GL(8)$ 仿射不变（误差 $< 10^{-10}$），同时按方差滤除静态低噪方向**！将支 A 与支 B 同场对比，可一次性判定“3D 物理能量主子空间”与“$GL(8)$ 等变切方差主子空间”各自的净收益与不变群权衡。

#### 第二级：内蕴黎曼平行移动 QRS↔ST-T 交叉协方差（Soto et al., NeurIPS 2026）
对同一条记录内同时拥有有效 QRS 与 ST-T 窗的 $M_p$ 个配对心搏 $\{(X_k, Y_k)\}_{k=1}^{M_p} \subset \mathcal{S}_{++}^r \times \mathcal{S}_{++}^r$（$X_k = P_k^{\mathrm{QRS}}, Y_k = P_k^{\mathrm{STT}}$）：
1. 分别计算记录内 AIRM Karcher 均值 $\mu = \mathrm{Mean}_{\mathrm{AIRM}}(\{X_k\})$ 与 $\nu = \mathrm{Mean}_{\mathrm{AIRM}}(\{Y_k\})$，在各自基点处映射至切空间：$V_k = \mathrm{Log}_\mu(X_k) = \mu^{1/2}\log(\mu^{-1/2} X_k \mu^{-1/2})\mu^{1/2}$，以及 $W_k = \mathrm{Log}_\nu(Y_k)$。
2. 按 AIRM 沿测地线 $\nu \to \mu$ 的**闭式等距平行移动**（Soto et al. §3.1 & §4.2）：
   $$G = \mu^{1/2}\bigl(\mu^{-1/2}\nu\mu^{-1/2}\bigr)^{-1/2}\mu^{-1/2} \quad (\text{满足 } G\nu G^\top = \mu), \qquad \tilde{W}_k = \Gamma_{\nu\to\mu}(W_k) = G W_k G^\top \in T_\mu\mathcal{S}_{++}^r$$
   再统一白化至单位阵切坐标 $v_k = \mathrm{vec}_{\mathrm{sym}}(\mu^{-1/2} V_k \mu^{-1/2}) \in \mathbb{R}^{d_r}$、$w_k = \mathrm{vec}_{\mathrm{sym}}(\mu^{-1/2} \tilde{W}_k \mu^{-1/2}) \in \mathbb{R}^{d_r}$（$r=3 \Rightarrow d_r=6$，$r=4 \Rightarrow d_r=10$，极低维、在 10 秒 8–20 搏下完全避免高维估计方差！）。
3. 提取 12 维**基点无关、正交不变的 QRS–ST-T 内蕴黎曼耦合标志物**：
   - 记录级内蕴黎曼相关系数 $\rho_{\mathrm{Riem}} = \frac{\sum_k v_k^\top w_k}{\sqrt{(\sum_k \|v_k\|^2)(\sum_k \|w_k\|^2)}}$ 与带符号交叉迹 $\mathrm{Cov}_{\mathrm{Riem}} = \frac{1}{M_p}\sum_k v_k^\top w_k$；
   - 交叉协方差矩阵 $\hat{\Sigma}_{XY} = \frac{1}{M_p}\sum_k v_k w_k^\top \in \mathbb{R}^{d_r\times d_r}$ 的前 3 大奇异值 $(\sigma_1, \sigma_2, \sigma_3)$、核范数、以及反对称旋转分量范数 $\|\hat{\Sigma}_{XY} - \hat{\Sigma}_{XY}^\top\|_F$；
   - **最大 QRS 离群搏 $k^*$ 处的逐搏定向复极耦合**：$\cos(v_{k^*}, w_{k^*})$、$\|v_{k^*}\|\cdot\|w_{k^*}\|$、以及异常搏耦合强度相对中位搏耦合强度的信噪比（专门针对室早“QRS 畸形必伴继发性 ST-T 反向改变”而窦速假阳性无同步反向改变的电生理差异）。
4. 将“良态 $r\times r$ 偶极子 AIRM 距离与谱特征（约 24 维）+ 偶极子逃逸能与 Grassmann 主角（6 维）+ 内蕴平行移动 QRS–ST-T 交叉协方差（12 维）+ 相对能量（4 维）”汇总为紧凑 46 维特征，送入既有 `SingleConcatHead`。

### 3. 与现有冻结缓存/代码的精确接点
- **切搏与配对对齐接点**：直接接在 [airm_record_targeted_cov_6seed_20261124.py](../../.scratch/airm_record_targeted_cov_6seed_20261124.py#L317-L348) 的 `extract_single_short_record` 中；**关键细节**：当前脚本中 QRS 窗与 ST-T 窗分别过滤 `good` / `sg`，新实现须保留满足 `vp <= vl - 45` 且 QRS、ST-T 均非零的共同搏索引掩码，保证 $(X_k, Y_k)$ 逐搏严格一对一配对（配对搏数 `< 3` 时耦合块置 0 并单独记录 `fallback_pair_count`）。
- **Karcher 均值与下游训练接点**：复用 [karcher_mean_equiv](../../.scratch/airm_record_targeted_cov_6seed_20261124.py#L90-L103) 在 $r\times r$（$r\in\{3,4\}$）矩阵上双精度求解 $\mu, \nu$（3×3 / 4×4 `eigh` 比 8×8 快一个数量级）；下游零 Stage 1 重训，直接复用 Inception1D 与 1D-ResNet 两套冻结表征缓存与 `train_stage2_on_frozen`（[L851-L911](../../.scratch/airm_record_targeted_cov_6seed_20261124.py#L851-L911)），并复用 INCART 五折框架检验逐搏判别增量。

### 4. 必须配备的欧氏/打假对照（逐项拆解，不混功劳）
1. **`lowrank_euc_crosscov`（核心同维欧氏对照）**：完全相同的 $r\times r$ 投影矩阵 $(P_k^{\mathrm{QRS}}, P_k^{\mathrm{STT}})$ 与逃逸能，但将全部 AIRM 距离、Karcher 均值、对数映射与平行移动替换为欧氏 Frobenius 距离与欧氏算术中心交叉协方差 $\frac{1}{M_p}\sum_k \mathrm{vec}(X_k-\bar{X})\mathrm{vec}(Y_k-\bar{Y})^\top$。
2. **`lowrank_airm_no_pt`（无平行移动打假对照）**：相同 $r\times r$ 投影矩阵，但不做测地平行移动 $\Gamma_{\nu\to\mu}$，直接在单位阵 $I_r$ 处取 `logm` 计算 Log-Euclidean 交叉协方差（复现 Soto et al. §4.2 里的基点偏差对照）。
3. **`lowrank_airm_qrs_only`（剥离耦合）**：仅保留 $r\times r$ 偶极子 AIRM + Grassmann 偏转（去掉 12 维 QRS–ST-T 平行移动交叉协方差），拆解“低秩去噪”与“跨时段耦合”各自贡献。
4. **`lowrank_airm_stt_shuffle`（逐搏配对因果打假）**：在同条记录内部（$M_p \ge 3$）随机重排 ST-T 搏索引，破坏 QRS 与 ST-T 的逐搏同步对应但保持各自边缘分布不变，严格验证继发性耦合的物理因果。
5. **`gl8_tpca_airm`（支 B）**：严格 $GL(8)$ 仿射不变的 Tangent-PCA 低秩截断对照，同场测试干净 AP 与仿射混合衰减。

### 5. 成功与证伪标准
- **成功**：① Smoke 断言主支 A 的 $r\times r$ 偶极子矩阵条件数中位数较 8×8 真协方差下降至少 2 个数量级（`< 200`）、逐导联增益漂移 `< 1e-10`、支 B $GL(8)$ 仿射漂移 `< 1e-8` 且预测衰减 `0.00 pp`、平行移动保内积误差 `< 1e-12`；② 在双主干 6 种子 `pooled_3main` 干净评估上，主支 A 超越既有最优 `corr40_le`（Inception1D `> 0.7665`、ResNet `> 0.7222`，正向种子 $\ge 5/6$）**且**相对同低秩欧氏对照 `lowrank_euc_crosscov` 取得可复现正向胜出（差值 $\ge +0.8\text{ pp}$，正向种子 $\ge 5/6$，患者重采样 $p < 0.05$ 或 95% CI 不跨零）；③ 优于 `lowrank_airm_no_pt` 与 `lowrank_airm_stt_shuffle`，且在短板队列绍兴＋宁波上压低高心率假阳性排名或提升 AP/EqTP。
- **证伪**：若在 $r \in \{3, 4\}$ 均确认条件数已降至良态（`< 200`）的前提下，主支 A（与支 B）相对同低秩欧氏 `lowrank_euc_crosscov` 仍无正向优势（差 $\le 0$ 或正向种子 $< 4/6$），且平行移动交叉协方差相对无平行移动及 ST-T 搏错配对照均无净增益，则判定在静态无监督汇总层面，“低秩去噪 + 跨时段平行移动耦合”仍不足以让黎曼几何在干净短记录上超越欧氏。

---

## 方向 3（大胆架构尝试）：Stiefel 跨注意力子空间路由双线性 SPD 网络（SCAP-SPDNet）＋ 内蕴黎曼变换与流形间隔对比学习

### 1. 文献核验与跨领域迁移依据
- **主机制文献**：Isabella C. Maia, Salem Said, Pedro L. C. Rodrigues, Marco Congedo, *Escaping the Capacity Ceiling: Routing on the Stiefel Manifold for Bilinear SPD Layers*（arXiv v1 `2026-05-29` / v2 `2026-10-02`，[arXiv:2605.31043](https://arxiv.org/abs/2605.31043)）。论文原领域为跨被试/跨中心 EEG 运动想象解码（非 ECG 任务）。其核心理论突破在于证明：经典 SPDNet 堆叠 BiMap + ReEig 时因 ReEig 极少激活会退化为单层投影，在多中心/多源分布下存在不可逾越的“单一滤波器容量天花板（Capacity Ceiling）”；所提出的 **SCAP（Stiefel Cross-Attention Pool）** 通过自由锚点 $W_{\mathrm{base}}$ 上的 Stiefel 切空间跨注意力路由（Fix 1 去锚点偏置 + Fix 2 跨源最大方差查询防路由崩塌），将 $K$ 个正交专家连续合成为样本专属双线性投影 $W(X)\in \mathrm{St}(n, r)$。
- **配套内蕴变换层文献与代码**：Ziheng Chen, *Building Transformation Layers for Riemannian Neural Networks*, **NeurIPS 2026**（arXiv v1 `2026-09-28` / v2 `2026-09-29`，[arXiv:2609.35436](https://arxiv.org/abs/2609.35436)；官方 PyTorch 仓库已核验 HTTP 200：[GitZH-Chen/RieTrans](https://github.com/GitZH-Chen/RieTrans)）。该文给出适用于 5 种 SPD 几何与 Grassmannian 流形的统一内蕴 FC/MLR 变换层，可直接作为 SCAP 降维后良态 $r\times r$ SPD 流形的端到端读出模块。
- **代码核验状态**：`RieTrans` 仓库已核验可访问；`arXiv:2605.31043` 尚未公布独立 Python 仓库，但其 [§5 Definition 2 与 Appendix B](https://arxiv.org/html/2605.31043) 给出了 Stiefel 切空间投影 $\Pi_{W_{\mathrm{base}}}$、极/QR 回缩 $\mathcal{R}_{W_{\mathrm{base}}}$ 与 SCAP 路由的完整闭式公式，针对 $8\times 3 / 8\times 4$ 小矩阵在 PyTorch 中可直接精确实现并自动微分。

### 2. 数学原理与信息流（从“静态几何提取器”升级为“端到端可学习流形子空间路由”）
1. **输入与无监督预对齐（复用 GBWAtt 逐搏缓存）**：
   - 单条记录输入包含：冻结 Inception1D 全局表征 $h_{\mathrm{glob}} \in \mathbb{R}^{256}$、逐搏波形表征 $\{h_k\}_{k=1}^M \in \mathbb{R}^{M\times 256}$、以及经记录内预对齐的逐搏 $8\times 8$ SPD 序列 $\{P_k\}_{k=1}^M$（主臂采用逐导联正增益严格不变的弱收缩相关白化矩阵 $P_k^{\mathrm{corr}} = M_{\mathrm{rec}}^{-1/2}\hat{R}_k M_{\mathrm{rec}}^{-1/2}$，其中 $\alpha=0.05$；同步配真协方差 $GL(8)$ 白化支 $P_k^{\mathrm{cov}}$）。
2. **SCAP 动态 Stiefel 子空间路由投影（$8 \to r \in \{3, 4\}$，按 Maia et al. §5）**：
   - 参数化一个自由可学习的 Stiefel 锚点 $W_{\mathrm{base}} \in \mathrm{St}(8, r)$（独立于专家池，满足 Fix 1 无偏回缩）与 $K \in \{4, 8\}$ 个 Stiefel 专家滤波器 $\{W_j \in \mathrm{St}(8, r)\}_{j=1}^K$（对应不同电轴朝向/异位起源方向的心脏偶极子基），每步优化后通过 QR / 极分解回缩严格保持 $W^\top W = I_r$。
   - **跨源抗崩塌路由查询（Fix 2）**：在每折仅用训练源 $T$ 拟合跨源最大方差投影基，把记录的波形与几何初始特征映射为低维查询 $q_{\mathrm{rec}}$，与可学习专家键 $\mathcal{E}_j$ 计算缩放点积注意力得单纯形路由权重 $\alpha(\mathrm{rec}) \in \Delta^{K-1}$（附加轻熵正则防止单专家塌缩）。
   - 在 $W_{\mathrm{base}}$ 的 Stiefel 切空间内合成该记录专属的正交投影滤波器，并将该记录全部 $M$ 个心搏的 8×8 SPD 统一双线性映射至良态 $r\times r$ SPD 流形：
     $$W(\mathrm{rec}) = \mathcal{R}_{W_{\mathrm{base}}}\!\left(\sum_{j=1}^K \alpha_j(\mathrm{rec})\,\Pi_{W_{\mathrm{base}}}(W_j)\right), \qquad Q_k = \mathrm{ReEig}_\epsilon\!\left(W(\mathrm{rec})^\top P_k W(\mathrm{rec})\right) \in \mathcal{S}_{++}^r$$
   - **几何机制优势**：① 同一记录内全部心搏共享同一个 $W(\mathrm{rec})$，彻底剔除 5 维噪声零空间且保留搏间相对非欧氏曲率；② 跨患者、跨医院中心时，$W(\mathrm{rec})$ 在 $\mathrm{St}(8, r)$ 上连续自适应插值出贴合当前心脏电轴的子空间，直接攻克静态单滤波器 BiMap 的跨中心容量天花板。
3. **内蕴黎曼读出与跨搏流形间隔对比学习**：
   - 在良态 $r\times r$ SPD 序列 $\{Q_k\}_{k=1}^M$ 上，一方面计算每搏相对记录内 Karcher 均值（3 步可微固定点迭代，在 $3\times 3 / 4\times 4$ 上梯度极稳定）的 AIRM 测地偏离 $d_k = d_{\mathrm{AIRM}}(Q_k, \bar{Q}_{\mathrm{rec}})$ 与基于 `RieTrans`（NeurIPS 2026）的内蕴黎曼线性层读出 $u_k^{\mathrm{geo}}$，与逐搏波形 $h_k$ 融合并经掩码门控注意池化为记录级流形嵌入 $u_{\mathrm{rec}}$，最后与 $h_{\mathrm{glob}}$ 拼接经零初始化残差头输出 $z_{\mathrm{base}} + \Delta z$（第 0 轮严格等于 `stage1_base`）。
   - **显式流形监督间隔损失（让黎曼度量本身成为优化目标，仅在训练源 $T$ 上计算）**：
     $$\mathcal{L} = \mathcal{L}_{\mathrm{BCE}}(z, y) + \lambda_{\mathrm{con}} \cdot \mathcal{L}_{\mathrm{margin}}\!\left(\max_k d_k - \mathrm{median}_k d_k,\; y\right)$$
     其中对阳性（含室早）记录推动其“最异常搏相对正常中位簇的 $r\times r$ AIRM 测地距峰值”大于边际 $m_+$，对阴性（尤其是高心率窦速/房早假阳性）记录压低其内部最大测地距至 $m_-$ 以下（$\lambda_{\mathrm{con}} \in \{0.05, 0.1\}$）。梯度经 $Q_k = W(\mathrm{rec})^\top P_k W(\mathrm{rec})$ 直接反传到 Stiefel 专家池 $\{W_j\}$ 与路由器，**迫使网络学出一组能把室早搏在非欧氏流形上拉远、把窦速假阳性压紧的专属心脏偶极子投影**。

### 3. 与现有冻结缓存/代码的精确接点
- **上游缓存接点**：无缝复用已在冻结推进中的 [20261124-gbwatt-airm-beat-attention-6seed.md](20261124-gbwatt-airm-beat-attention-6seed.md) 所产出的确定性 Inception1D 逐搏缓存（`hb (7112, 24, 256)`、`h_global (7112, 256)`、`z_base`、`beat_mask` 及每搏 8×8 双精度 `P_k^corr / P_k^cov`），零 Stage 1 重训，确保与 `stage1_base`、`corr40_le` 及 `GBWAtt-AIRM` 逐位同基座公平比较。
- **训练与校准协议接点**：沿用同一套确定性种子 `101–106`、三折留一来源划分、单项记录级 BCE 早停（耐心 12、最多 80 轮，以非目标源 V 均值 AP 选步）与非目标 V 单温度校准；`Q_k` 仅为 $3\times 3$ 或 $4\times 4$ 批量对称矩阵，PyTorch GPU 批特征分解每轮耗时 `< 0.5 s`，单张 LJ 48GB GPU 即可轻松运行。

### 4. 必须配备的欧氏/打假对照
1. **`scap_euc_proj`（核心同参欧氏架构对照）**：保留完全相同的 $K$ 专家路由结构与参数量，但取消 Stiefel 正交约束（改用无约束 $8\times r$ 线性投影）、取消 $r\times r$ AIRM/RieTrans 几何与流形间隔损失（改用欧氏 Frobenius 距离与同结构欧氏间隔损失），严格剥离非欧氏 Stiefel-SPD 几何的净增量。
2. **`scap_static_bimap`（静态无路由对照，$K=1$）**：单固定 Stiefel 滤波器 BiMap-ReEig，直接检验 SCAP 动态跨中心路由是否真实突破容量天花板。
3. **`scap_no_contrastive`（去掉流形间隔损失，$\lambda_{\mathrm{con}}=0$）**：拆解“SCAP 流形架构”与“流形间隔对比目标”各自贡献。
4. **同场参照**：`stage1_base`、`stage2_global_only`、`corr40_le`（`0.7665`）及届时已完成的 `gbwatt_airm_corr` 最佳成绩。

### 5. 成功与证伪标准
- **成功**：① Smoke 严格断言所有专家及合成滤波器满足正交误差 $\|W^\top W - I_r\|_F < 10^{-6}$、$Q_k$ 严格正定无 NaN/Inf、第 0 轮输出与 `stage1_base` 差 `< 1e-6`、GPU 两次运行确定性差 `0.000e+00`、且满足 Maia et al. §6 路由诊断门槛（验证集归一化路由熵 `> 0.35`，至少 3 个专家有效激活）；② 在 6 种子 `pooled_3main` 干净评估上，`scap_spdnet` 同时超越同参欧氏路由 `scap_euc_proj`（差值 $\ge +1.0\text{ pp}$，正向种子 $\ge 5/6$，患者重采样 $p < 0.05$ 或 95% CI 不跨零）、超越静态 `scap_static_bimap`、且超越既有最佳 `corr40_le`（`0.7665`）及 `gbwatt_airm_corr`；③ 在逐导联正增益（`corr` 支）或 $GL(8)$ 仿射混合（`cov` 支）扰动下保持 `0.00 pp` 或显著低于 `corr40_le` 的衰减。
- **证伪**：若在路由未崩塌（或加熵正则仍无法避免单专家塌缩）且训练充分收敛的条件下，6 种子 `pooled_3main` 上 `scap_spdnet` 仍未能超越同参欧氏路由 `scap_euc_proj`（差 `≤ 0` 或正向种子 `< 4/6`）或落后于 `corr40_le` / `gbwatt_airm_corr`，则证伪“在冻结 Stage 1 表征上引入可学习 Stiefel 子空间路由与流形间隔目标可突破干净短记录几何瓶颈”，后续不再在冻结波形表征上堆叠更复杂的 SPD 神经网络，转而审视端到端联合训练或输入级物理表征本身。

---

## 推进顺序与共用评测协议建议

1. **并行快筛策略**：在当前 `20261124-gbwatt-airm-beat-attention-6seed` 运行期间，**方向 1（PHCM / LSM / OLM）与方向 2（$8\to r$ 偶极子低秩 SPD + 平行移动 QRS–ST-T 交叉协方差）** 均可直接复用现有冻结双主干缓存，在空闲 CPU/GPU 上快速完成 6 种子完整配对检验（总计 GPU 耗时 `< 1` 小时），第一时间给出“记录级内蕴负曲率（方向 1）”与“低秩去噪＋跨时段平行移动耦合（方向 2）”在干净短记录上能否真正击败欧氏的硬判定。
2. **无缝衔接方向 3**：一旦 `GBWAtt-AIRM` 产出确定性逐搏缓存并给出判定，即可复用其逐搏 `hb` 与 `P_k` 缓存直接启动**方向 3（SCAP-SPDNet + 流形间隔对比）**（若方向 1/2 已有显著胜出，可将方向 2 筛出的最优 $r \in \{3, 4\}$ 与 QRS–ST-T 双块输入直接继承进方向 3，形成两代协同但各自独立可证伪的验证链）。
3. **铁律不变**：全部探索严格限定在冻结开发 T/V 三折四队列（PTB-XL、绍兴＋宁波、CPSC 公开批、CPSC 补充批）与 INCART 32 人五折，统一报告四队列及 `pooled_3main` 的合并 AP、6 种子均值 AP、AUROC、F1@0.5、Brier、等报警检出（EqTP）、10,000 次患者分组重采样 95% CI 与双侧名义 p 值，以及逐导联增益和 $GL(8)$ 仿射混合下的实测特征漂移与预测衰减；内部锁定测试集 **E 与 Georgia 严格封存不读不评**。
